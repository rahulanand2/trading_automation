"""
Intelligent Exit Manager — in-trade health monitor.

Background daemon thread that checks open positions every 60 seconds.
Exits early when the trade thesis breaks, rather than waiting for SL.

Exit checks (applied after MIN_HOLD_SECONDS breathing room):
  1. Exit score ≤ -2.5 (from technical_suite composite)
  2. Regime flip (entered BULL, now BEAR or vice versa)
  3. 3+ consecutive adverse candles
  4. 5%+ drawdown from peak price

Threading: daemon thread, _running flag, stop() method.
All portfolio access is thread-safe (PaperPortfolio uses RLock).
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone

log = logging.getLogger("intelligent_exit")

# ── Thresholds ───────────────────────────────────────────────────
EXIT_SCORE_THRESHOLD = -2.5   # Technical score below this → exit
MIN_HOLD_SECONDS = 600        # 10 min breathing room before any IEM exit
ADVERSE_CANDLE_COUNT = 5      # v15: 3→5 — 3 was too aggressive, caused 9 premature exits overnight
MAX_DRAWDOWN_FROM_PEAK = 0.05 # 5% drawdown from best price → exit
CHECK_INTERVAL_S = 60         # Check every 60 seconds


class IntelligentExitManager:
    """
    Monitors open positions and exits early when thesis breaks.

    Constructor args:
        portfolio:         PaperPortfolio instance
        feed:              LiveFeed/ResilientFeed (for get_price)
        candle_mgr:        DynamicCandleManager (for candle history)
        tech_suite_module: the market.technical_suite module (has compute_all)
        regime_module:     the market.regime_classifier module (has classify_regime)
        cfg:               bot config dict
    """

    def __init__(self, portfolio, feed, candle_mgr,
                 tech_suite_module, regime_module, cfg,
                 forecast_ensemble=None):
        self._portfolio = portfolio
        self._feed = feed
        self._candle_mgr = candle_mgr
        self._tech_suite = tech_suite_module
        self._regime = regime_module
        self._cfg = cfg
        self._forecast = forecast_ensemble
        self._running = False
        self._thread = None

        # Stats
        self.exits_triggered = 0
        self.checks_performed = 0
        self._exit_reasons: dict[str, int] = {
            "exit_score": 0,
            "regime_flip": 0,
            "adverse_candles": 0,
            "drawdown_from_peak": 0,
            "forecast_exit": 0,
        }

    def start(self):
        """Start the background monitoring thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._monitor_loop,
            name="IEM-monitor",
            daemon=True,
        )
        self._thread.start()
        log.info("IntelligentExitManager started (check every %ds)", CHECK_INTERVAL_S)

    def stop(self):
        """Stop the background monitoring thread."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        log.info(
            "IntelligentExitManager stopped — exits=%d checks=%d reasons=%s",
            self.exits_triggered, self.checks_performed, self._exit_reasons,
        )

    def _monitor_loop(self):
        """Main loop: check all open positions every CHECK_INTERVAL_S."""
        while self._running:
            try:
                self._check_all_positions()
            except Exception:
                log.exception("IEM check cycle error")
            time.sleep(CHECK_INTERVAL_S)

    def _check_all_positions(self):
        """Iterate open positions and evaluate each."""
        positions = self._portfolio.open_positions  # thread-safe copy
        if not positions:
            return

        for pos in positions:
            self.checks_performed += 1
            try:
                self._evaluate_position(pos)
            except Exception:
                log.exception(f"IEM error evaluating {pos.id} {pos.pair}")

    def _evaluate_position(self, pos):
        """
        Run all exit checks on a single position.
        Exit on the FIRST failing check (fail-fast).
        """
        # Breathing room — don't exit within first MIN_HOLD_SECONDS
        try:
            opened = datetime.fromisoformat(pos.opened_at)
            age_s = (datetime.now(timezone.utc) - opened).total_seconds()
        except Exception:
            age_s = 0

        if age_s < MIN_HOLD_SECONDS:
            return

        # Get current price from feed
        price = self._feed.get_price(pos.pair)
        if price is None or price <= 0:
            return

        # Get candle history for technical analysis
        candles = self._get_candles(pos.pair)
        if not candles:
            return

        snap = self._tech_suite.compute_all(candles)
        if snap is None:
            return

        # ── Check 1: Exit score threshold ────────────────────────
        # For LONG: negative exit_score is bad
        # For SHORT: positive exit_score is bad (market going against short)
        effective_score = snap.exit_score * pos.direction
        if effective_score <= EXIT_SCORE_THRESHOLD:
            self._exit_position(
                pos, price,
                f"IEM_EXIT_SCORE (score={effective_score:.1f} <= {EXIT_SCORE_THRESHOLD})"
            )
            self._exit_reasons["exit_score"] += 1
            return

        # ── Check 2: Regime flip ─────────────────────────────────
        current_regime = self._regime.classify_regime(candles, pos.pair)
        if self._is_regime_flip(pos, current_regime):
            self._exit_position(
                pos, price,
                f"IEM_REGIME_FLIP (entered={pos.regime}, now={current_regime})"
            )
            self._exit_reasons["regime_flip"] += 1
            return

        # ── Check 3: Consecutive adverse candles ─────────────────
        adverse_count = self._count_adverse_candles(candles, pos.direction)
        if adverse_count >= ADVERSE_CANDLE_COUNT:
            self._exit_position(
                pos, price,
                f"IEM_ADVERSE_CANDLES ({adverse_count} consecutive against direction)"
            )
            self._exit_reasons["adverse_candles"] += 1
            return

        # ── Check 4: Drawdown from peak ──────────────────────────
        if pos.best_price > 0 and pos.entry_price > 0:
            if pos.direction == 1:
                # LONG: drawdown = (peak - current) / peak
                drawdown = (pos.best_price - price) / pos.best_price
            else:
                # SHORT: drawdown = (current - best) / best
                drawdown = (price - pos.best_price) / pos.best_price

            if drawdown >= MAX_DRAWDOWN_FROM_PEAK:
                self._exit_position(
                    pos, price,
                    f"IEM_PEAK_DRAWDOWN ({drawdown*100:.1f}% from peak ${pos.best_price:,.4f})"
                )
                self._exit_reasons["drawdown_from_peak"] += 1
                return

        # ── Check 5: Forecast exit (v8) ────────────────────────
        if self._forecast and candles:
            try:
                fc = self._forecast.forecast_for_exit(
                    pair=pos.pair,
                    candles=candles,
                    open_direction=pos.direction,
                )
                if fc.signal == "EXIT_EARLY" and fc.confidence > 0.6:
                    self._exit_position(
                        pos, price,
                        f"IEM_FORECAST_EXIT (conf={fc.confidence:.2f}, {fc.reason[:60]})"
                    )
                    self._exit_reasons["forecast_exit"] += 1
                    return
            except Exception:
                pass  # forecast failure is non-fatal

    def _is_regime_flip(self, pos, current_regime: str) -> bool:
        """Check if regime has flipped against the position."""
        entry_regime = pos.regime

        # LONG entered in BULL, now BEAR
        if pos.direction == 1 and entry_regime == "BULL_TREND" and current_regime == "BEAR_TREND":
            return True

        # SHORT entered in BEAR, now BULL
        if pos.direction == -1 and entry_regime == "BEAR_TREND" and current_regime == "BULL_TREND":
            return True

        return False

    def _count_adverse_candles(self, candles: list[dict], direction: int) -> int:
        """Count consecutive adverse candles from the most recent."""
        count = 0
        for candle in reversed(candles):
            close = candle.get("close", 0)
            open_ = candle.get("open", 0)
            if close == 0 or open_ == 0:
                break

            if direction == 1:
                # LONG: adverse = close < open (red candle)
                if close < open_:
                    count += 1
                else:
                    break
            else:
                # SHORT: adverse = close > open (green candle)
                if close > open_:
                    count += 1
                else:
                    break

        return count

    def _get_candles(self, pair: str) -> list[dict]:
        """Get candle history as list of dicts."""
        if self._candle_mgr.candle_count(pair) < 30:
            return []
        df = self._candle_mgr.get_history_df(pair)
        if df.empty:
            return []
        return df.to_dict("records")

    def _exit_position(self, pos, price: float, reason: str):
        """Close a position via portfolio._close()."""
        result = self._portfolio._close(pos.id, price, reason)
        if result:
            self.exits_triggered += 1
            side = "LONG" if pos.direction == 1 else "SHORT"
            pnl = result.get("pnl_gbp", 0)
            log.warning(
                f"IEM EXIT {pos.id} {side} {pos.pair} @ ${price:,.4f} "
                f"P&L=GBP{pnl:+.2f} reason={reason}"
            )
        else:
            log.debug(f"IEM exit failed for {pos.id} (already closed?)")

    def stats(self) -> dict:
        return {
            "exits_triggered": self.exits_triggered,
            "checks_performed": self.checks_performed,
            "exit_reasons": dict(self._exit_reasons),
            "running": self._running,
        }
