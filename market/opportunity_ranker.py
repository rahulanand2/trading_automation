"""
Cross-pair opportunity ranker.

Background daemon thread that re-ranks all active pairs every 2 minutes.
After a trade exit, identifies the best reallocation opportunity across
ALL pairs — preventing same-pair re-entry and finding highest-conviction setups.

Scoring (0-100):
  Regime + direction alignment:  30 pts
  Trend strength:                20 pts
  Momentum:                      20 pts
  Volume (RVOL):                 15 pts
  Volatility (ATR/price):        10 pts
  Pair quality (watchlist score): 5 pts

Features:
  - 30-min cooldown on recently exited pairs
  - Re-ranks every 2 min in background
  - Thread-safe rankings access
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

log = logging.getLogger("opportunity_ranker")

RERANK_INTERVAL_S = 120       # Re-rank every 2 minutes
EXIT_COOLDOWN_S = 1800        # 30 min cooldown on recently exited pairs


@dataclass
class Opportunity:
    pair: str
    score: float               # 0-100
    direction: int             # +1 LONG, -1 SHORT
    regime: str = ""
    breakdown: dict = field(default_factory=dict)


class OpportunityRanker:
    """
    Ranks all active pairs by opportunity score.

    Constructor args:
        watchlist_mgr:      WatchlistManager (for pair list + scores)
        candle_mgr:         DynamicCandleManager (for candle history)
        tech_suite_module:  market.technical_suite module (compute_all)
        regime_module:      market.regime_classifier module (classify_regime)
        cfg:                bot config dict
    """

    def __init__(self, watchlist_mgr, candle_mgr,
                 tech_suite_module, regime_module, cfg):
        self._watchlist_mgr = watchlist_mgr
        self._candle_mgr = candle_mgr
        self._tech_suite = tech_suite_module
        self._regime = regime_module
        self._cfg = cfg
        self._running = False
        self._thread = None
        self._lock = threading.Lock()

        # Current rankings (thread-safe via _lock)
        self._rankings: list[Opportunity] = []

        # Cooldown tracking: pair → exit timestamp
        self._exit_times: dict[str, float] = {}

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._rank_loop,
            name="OpportunityRanker",
            daemon=True,
        )
        self._thread.start()
        log.info("OpportunityRanker started (rerank every %ds)", RERANK_INTERVAL_S)

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        log.info("OpportunityRanker stopped")

    def on_trade_closed(self, pair: str):
        """Record an exit for cooldown tracking."""
        self._exit_times[pair] = time.monotonic()
        log.debug(f"Cooldown started for {pair} (30 min)")

    def get_best_opportunity(
        self,
        excluded_pairs: list[str] | None = None,
    ) -> Opportunity | None:
        """
        Return the highest-scored opportunity not in excluded_pairs
        and not on cooldown.
        """
        now = time.monotonic()
        excluded = set(excluded_pairs or [])

        with self._lock:
            for opp in self._rankings:
                if opp.pair in excluded:
                    continue
                # Check cooldown
                exit_time = self._exit_times.get(opp.pair, 0)
                if now - exit_time < EXIT_COOLDOWN_S:
                    continue
                if opp.score > 0:
                    return opp

        return None

    def get_top_n(self, n: int = 5) -> list[Opportunity]:
        """Return top N ranked opportunities (for dashboard display)."""
        with self._lock:
            return list(self._rankings[:n])

    # ── Background loop ──────────────────────────────────────────

    def _rank_loop(self):
        while self._running:
            try:
                self._rerank()
            except Exception:
                log.exception("OpportunityRanker rerank error")
            time.sleep(RERANK_INTERVAL_S)

    def _rerank(self):
        """Score all active pairs and sort by score descending."""
        pairs = self._watchlist_mgr.get_active_pairs()
        opportunities = []

        for pair in pairs:
            try:
                opp = self._score_pair(pair)
                if opp:
                    opportunities.append(opp)
            except Exception:
                log.debug(f"Error scoring {pair}", exc_info=True)

        opportunities.sort(key=lambda o: o.score, reverse=True)

        with self._lock:
            self._rankings = opportunities

        if opportunities:
            top = opportunities[0]
            log.debug(
                f"Reranked {len(opportunities)} pairs — "
                f"top: {top.pair} score={top.score:.1f} dir={top.direction}"
            )

    def _score_pair(self, pair: str) -> Opportunity | None:
        """Compute 0-100 opportunity score for a single pair."""
        # Need sufficient candle history
        if self._candle_mgr.candle_count(pair) < 30:
            return None

        df = self._candle_mgr.get_history_df(pair)
        if df.empty:
            return None

        candles = df.to_dict("records")
        snap = self._tech_suite.compute_all(candles)
        if snap is None:
            return None

        regime = self._regime.classify_regime(candles, pair)
        direction = self._regime.get_entry_direction(candles)

        breakdown = {}
        total = 0.0

        # ── 1. Regime + direction alignment (0-30) ───────────────
        regime_score = 0.0
        if regime == "BULL_TREND" and direction == 1:
            regime_score = 30.0
        elif regime == "BEAR_TREND" and direction == -1:
            regime_score = 30.0
        elif regime == "BULL_TREND" or regime == "BEAR_TREND":
            regime_score = 15.0  # Right regime but no clear direction
        # TRANSITIONING = 0
        breakdown["regime"] = regime_score
        total += regime_score

        # ── 2. Trend strength (0-20) ────────────────────────────
        abs_trend = abs(snap.trend_score)
        trend_pts = min(20.0, abs_trend * 5.0)  # 4 max → 20 pts
        breakdown["trend"] = trend_pts
        total += trend_pts

        # ── 3. Momentum (0-20) ──────────────────────────────────
        abs_mom = abs(snap.momentum_score)
        mom_pts = min(20.0, abs_mom * 6.67)  # 3 max → 20 pts
        breakdown["momentum"] = mom_pts
        total += mom_pts

        # ── 4. Volume (0-15) ────────────────────────────────────
        # RVOL > 1.5 = strong, > 2.0 = very strong
        vol_pts = 0.0
        if snap.rvol > 2.0:
            vol_pts = 15.0
        elif snap.rvol > 1.5:
            vol_pts = 12.0
        elif snap.rvol > 1.0:
            vol_pts = 8.0
        elif snap.rvol > 0.7:
            vol_pts = 4.0
        breakdown["volume"] = vol_pts
        total += vol_pts

        # ── 5. Volatility (0-10) ────────────────────────────────
        # ATR as % of price — want 1-3% (tradeable range)
        vol_score = 0.0
        if snap.close > 0 and snap.atr > 0:
            atr_pct = snap.atr / snap.close * 100
            if 1.0 <= atr_pct <= 4.0:
                vol_score = 10.0  # Sweet spot
            elif 0.5 <= atr_pct < 1.0 or 4.0 < atr_pct <= 6.0:
                vol_score = 5.0
            # <0.5% or >6% = 0 (too low or too volatile)
        breakdown["volatility"] = vol_score
        total += vol_score

        # ── 6. Pair quality (0-5) ───────────────────────────────
        pair_score = self._watchlist_mgr.get_score(pair)
        quality_pts = 0.0
        if pair_score:
            quality_pts = min(5.0, pair_score.total_score / 20.0)
        breakdown["pair_quality"] = quality_pts
        total += quality_pts

        return Opportunity(
            pair=pair,
            score=total,
            direction=direction,
            regime=regime,
            breakdown=breakdown,
        )

    def stats(self) -> dict:
        with self._lock:
            top = self._rankings[:3] if self._rankings else []
        return {
            "ranked_pairs": len(self._rankings) if self._rankings else 0,
            "top_3": [
                {"pair": o.pair, "score": round(o.score, 1), "dir": o.direction}
                for o in top
            ],
            "cooldowns_active": sum(
                1 for t in self._exit_times.values()
                if time.monotonic() - t < EXIT_COOLDOWN_S
            ),
            "running": self._running,
        }
