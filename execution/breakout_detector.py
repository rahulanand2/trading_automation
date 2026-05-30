"""
Tick-level breakout entry detector.
Registered as a LiveFeed tick callback — fires on EVERY tick.
Detects sudden price breakouts and momentum surges in real-time.
Opens positions IMMEDIATELY — no waiting for candle close.

Detection logic (all from raw ticks, no indicators needed):
  1. Range breakout: price breaks above/below the recent tick range
  2. Momentum confirmation: last N ticks show consistent directional move
  3. Tick velocity: elevated tick rate confirms real activity (not noise)
  4. Spread filter: rejects entries when orderbook is thin

ZERO real orders. ZERO Coinbase API calls. Paper simulation only.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Optional

from execution.paper_portfolio import make_tp_targets

log = logging.getLogger("breakout_detector")


class BreakoutDetector:
    """
    Wired as: feed.add_tick_callback(detector.on_tick)

    On every tick:
      1. Update rolling price/time windows
      2. Check cooldown (skip if recently entered this pair)
      3. Check portfolio limits (max positions, capital deployed)
      4. Detect range breakout + momentum confirmation
      5. If breakout detected → open position immediately
    """

    # ── Tunable parameters (relaxed for paper trading exploration) ──
    RANGE_WINDOW       = 300    # Ticks for range high/low
    BREAKOUT_THRESH    = 0.004  # 0.4% above range high (lowered from 0.7% for low-vol markets)
    MOMENTUM_WINDOW    = 25     # Last 25 ticks must confirm direction
    MOMENTUM_THRESH    = 0.002  # 0.2% directional move (lowered from 0.3%)
    COOLDOWN_TICKS     = 400    # ~3-6 min cooldown (lowered from 1000)
    MIN_WARMUP_TICKS   = 150    # Need 150 ticks before any detection
    MAX_SPREAD_BPS     = 30.0   # Reject if spread > 30 basis points
    TICK_VELOCITY_MULT = 1.3    # Tick rate must be 1.3x normal (lowered from 2.0x)

    # ── Regime-direction rules ──────────────────────────────────────
    # Only skip TRANSITIONING (0W/5L historically).
    # Allow both directions in all other regimes for paper trading data gathering.
    SKIP_REGIMES = {"TRANSITIONING", "BEAR_TREND"}
    REGIME_ALLOWED_DIRECTION = {}

    def __init__(self, portfolio, feed, watchlist_mgr, cfg, brain=None,
                 vol_estimator=None, microstructure=None,
                 protection=None, exec_quality=None):
        self._portfolio = portfolio
        self._feed = feed
        self._watchlist_mgr = watchlist_mgr
        self._cfg = cfg
        self._brain = brain
        self._vol_estimator = vol_estimator
        self._microstructure = microstructure
        self._protection = protection
        self._exec_quality = exec_quality
        self._lock = threading.Lock()

        # Per-pair rolling windows
        self._prices: dict[str, deque] = defaultdict(lambda: deque(maxlen=300))
        self._timestamps: dict[str, deque] = defaultdict(lambda: deque(maxlen=300))
        self._tick_count: dict[str, int] = defaultdict(int)

        # Cooldown counter per pair (ticks remaining)
        self._cooldown: dict[str, int] = defaultdict(int)

        # Stats
        self.breakouts_detected = 0
        self.entries_opened = 0

    # ── Main tick callback ────────────────────────────────────────────

    def on_tick(self, pair: str, price: float, bid: float,
                ask: float, volume: float, ts: datetime):
        """Called on EVERY WebSocket tick. Must be fast."""
        self._prices[pair].append(price)
        self._timestamps[pair].append(ts.timestamp())
        self._tick_count[pair] += 1

        # Cooldown management
        if self._cooldown[pair] > 0:
            self._cooldown[pair] -= 1
            return

        # Need warmup ticks before detecting
        if len(self._prices[pair]) < self.MIN_WARMUP_TICKS:
            return

        # Skip if portfolio is halted or limits reached
        if self._portfolio.halted:
            return
        if len(self._portfolio.open_positions) >= self._cfg["max_open_positions"]:
            return
        if self._portfolio.open_positions_for_pair(pair) >= 1:
            return

        # Check deployed capital
        deployed = sum(p.size_gbp for p in self._portfolio.open_positions)
        max_deployable = self._portfolio.starting * self._cfg["max_portfolio_risk"]
        if deployed >= max_deployable:
            return

        # Brain says skip this pair (blacklisted from losses)
        if self._brain and self._brain.should_skip_pair(pair):
            return

        # Spread filter — don't enter if orderbook is thin
        spread = self._feed.get_spread_bps(pair)
        if spread > self.MAX_SPREAD_BPS:
            return

        # ── REGIME FILTER: skip unprofitable regimes/directions ────
        pair_score = self._watchlist_mgr.get_score(pair)
        regime = pair_score.market_regime if pair_score else "unknown"

        if regime in self.SKIP_REGIMES:
            return

        # Brain can also veto regimes it has learned are bad
        if self._brain and self._brain.should_skip_regime(regime):
            return

        # ── DETECT BREAKOUT (with brain-adaptive threshold) ───────
        direction = self._detect(pair, price)
        if direction != 0:
            # Enforce regime-direction rules
            allowed = self.REGIME_ALLOWED_DIRECTION.get(regime, 0)
            if allowed != 0 and direction != allowed:
                return  # Wrong direction for this regime
            self._execute_entry(pair, direction, price)

    # ── Detection engine ──────────────────────────────────────────────

    def _detect(self, pair: str, current_price: float) -> int:
        """
        Returns +1 (long breakout), -1 (short breakout), or 0 (no signal).

        Logic:
          1. Compute range high/low from ticks [0:-MOMENTUM_WINDOW]
             (exclude recent ticks so the breakout itself isn't in the range)
          2. Check if current price exceeds range by BREAKOUT_THRESH
          3. Confirm momentum: last MOMENTUM_WINDOW ticks move directionally
          4. Confirm tick velocity: recent tick rate elevated vs average
        """
        ticks = self._prices[pair]
        n = len(ticks)

        # Split: range ticks (older) vs momentum ticks (recent)
        range_end = max(0, n - self.MOMENTUM_WINDOW)
        if range_end < 50:
            return 0

        range_ticks = list(ticks)[:range_end]
        range_high = max(range_ticks)
        range_low = min(range_ticks)
        range_mid = (range_high + range_low) / 2

        if range_mid <= 0:
            return 0

        # Use dynamic vol threshold > brain threshold > class constant (priority order)
        thresh = self.BREAKOUT_THRESH
        if self._brain:
            thresh = self._brain.get_adjusted_breakout_thresh(pair)
        if self._vol_estimator and self._vol_estimator.is_ready(pair):
            thresh = self._vol_estimator.get_thresholds(pair).breakout_pct

        # ── Upside breakout ───────────────────────────────────────
        if current_price > range_high:
            breakout_pct = (current_price - range_high) / range_mid
            if breakout_pct >= thresh:
                if self._confirm_momentum(pair, 1) and self._confirm_velocity(pair):
                    self.breakouts_detected += 1
                    log.info(
                        f"BREAKOUT DETECTED {pair} LONG: "
                        f"${current_price:,.4f} broke above ${range_high:,.4f} "
                        f"(+{breakout_pct*100:.2f}% above range)"
                    )
                    return 1

        # ── Downside breakout ─────────────────────────────────────
        if current_price < range_low:
            breakout_pct = (range_low - current_price) / range_mid
            if breakout_pct >= thresh:
                if self._confirm_momentum(pair, -1) and self._confirm_velocity(pair):
                    self.breakouts_detected += 1
                    log.info(
                        f"BREAKOUT DETECTED {pair} SHORT: "
                        f"${current_price:,.4f} broke below ${range_low:,.4f} "
                        f"(-{breakout_pct*100:.2f}% below range)"
                    )
                    return -1

        return 0

    def _confirm_momentum(self, pair: str, direction: int) -> bool:
        """
        Confirm the last MOMENTUM_WINDOW ticks moved consistently
        in the breakout direction. Prevents false triggers from
        single-tick spikes.
        """
        ticks = list(self._prices[pair])
        if len(ticks) < self.MOMENTUM_WINDOW:
            return False

        recent = ticks[-self.MOMENTUM_WINDOW:]
        if recent[0] == 0:
            return False

        move_pct = (recent[-1] - recent[0]) / recent[0]

        # Dynamic momentum threshold from vol estimator (fall back to constant)
        momentum_thresh = self.MOMENTUM_THRESH
        if self._vol_estimator and self._vol_estimator.is_ready(pair):
            momentum_thresh = self._vol_estimator.get_thresholds(pair).momentum_thresh_pct

        if direction == 1:
            return move_pct >= momentum_thresh
        else:
            return move_pct <= -momentum_thresh

    def _confirm_velocity(self, pair: str) -> bool:
        """
        Confirm tick frequency is elevated. More ticks = more market
        activity = more likely a real breakout vs noise.
        """
        times = list(self._timestamps[pair])
        if len(times) < 50:
            return True  # Not enough data, allow

        # Average tick rate over full window
        full_duration = times[-1] - times[0]
        if full_duration <= 0:
            return True
        avg_rate = len(times) / full_duration

        # Recent tick rate (last 30 ticks)
        recent_n = min(30, len(times))
        recent_times = times[-recent_n:]
        recent_duration = recent_times[-1] - recent_times[0]
        if recent_duration <= 0:
            return True
        recent_rate = len(recent_times) / recent_duration

        return recent_rate >= avg_rate * self.TICK_VELOCITY_MULT

    # ── Position execution ────────────────────────────────────────────

    def _execute_entry(self, pair: str, direction: int, price: float):
        """Open a position immediately at the current tick price."""
        pair_score = self._watchlist_mgr.get_score(pair)
        if not pair_score or pair_score.total_score < 40.0:
            return

        # ── Protection engine gate ─────────────────────────────────
        if self._protection:
            result = self._protection.check_new_entry(pair, self._portfolio)
            if not result.allowed:
                return

        # ── Microstructure confirmation ────────────────────────────
        if self._microstructure:
            signal = self._microstructure.get_confirmation(pair, direction)
            if not signal.all_pass:
                return

        # Breakout entries use smaller sizing (higher risk than candle signals)
        # Brain adjusts sizing based on past performance for this pair
        brain_mult = self._brain.get_sizing_multiplier(pair) if self._brain else 1.0
        max_pct = pair_score.max_position_pct * 0.6 * brain_mult
        score_mult = min(1.0, pair_score.total_score / 70.0)
        size_gbp = min(
            self._portfolio.starting * max_pct * score_mult,
            self._portfolio.cash * 0.25,
            45.0,
        )
        size_gbp = max(size_gbp, 5.0)

        # ── Spread-aware sizing via execution quality ──────────────
        spread_bps = self._feed.get_spread_bps(pair)
        if self._exec_quality:
            size_gbp = self._exec_quality.compute_position_size(
                pair, size_gbp, spread_bps
            )

        if size_gbp > self._portfolio.cash * 0.9:
            return

        slippage_pct = (spread_bps / 10000) * 0.5
        fill_price = price * (1 + slippage_pct * direction)

        # Use dynamic SL/TP from vol estimator if available
        sl_pct = self._cfg["stop_loss_pct"]
        tp_pct = self._cfg["take_profit_pct"]
        if self._vol_estimator and self._vol_estimator.is_ready(pair):
            vol_t = self._vol_estimator.get_thresholds(pair)
            sl_pct = vol_t.stop_loss_pct
            tp_pct = vol_t.take_profit_pct

        if direction == 1:
            sl_price = fill_price * (1 - sl_pct)
            tp_price = fill_price * (1 + tp_pct)
        else:
            sl_price = fill_price * (1 + sl_pct)
            tp_price = fill_price * (1 - tp_pct)

        pos = self._portfolio.open_position(
            pair=pair,
            direction=direction,
            size_gbp=size_gbp,
            entry_price=fill_price,
            stop_loss=sl_price,
            take_profit=tp_price,
            strategy="tick_breakout",
            regime=pair_score.market_regime,
            signal_strength=0.7,
            tp_targets=make_tp_targets(tp_pct),
            sl_timeout_s=10,
        )

        if pos:
            self._cooldown[pair] = self.COOLDOWN_TICKS
            self.entries_opened += 1
            side = "BUY" if direction == 1 else "SELL"

            # Record in execution quality monitor
            if self._exec_quality:
                self._exec_quality.record_entry(pair, price, fill_price, direction)

            # Record in protection engine
            if self._protection:
                self._protection.record_trade_open()

            log.info(
                f"BREAKOUT ENTRY {pos.id} {side} {pair} "
                f"GBP{size_gbp:.2f} @ ${fill_price:,.4f} "
                f"SL=${sl_price:,.4f} TP=${tp_price:,.4f} "
                f"score={pair_score.total_score:.0f} "
                f"[detected={self.breakouts_detected} entered={self.entries_opened}]"
            )

    # ── Stats ─────────────────────────────────────────────────────────

    def stats(self) -> dict:
        return {
            "breakouts_detected": self.breakouts_detected,
            "entries_opened": self.entries_opened,
            "pairs_tracking": len(self._tick_count),
            "total_ticks": sum(self._tick_count.values()),
            "cooldowns_active": sum(1 for v in self._cooldown.values() if v > 0),
        }
