"""
Manages the dynamic trading watchlist.
Runs initial pair selection, then re-scores the market every 4 hours.
Rotates out underperforming pairs. Rotates in new opportunities.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Optional

from market.pair_universe import PairUniverse
from market.pair_scorer import PairScorer, PairScore

log = logging.getLogger("watchlist_manager")


class WatchlistManager:
    """
    Dynamic watchlist: selects pairs initially, re-scores every N hours,
    rotates pairs when better opportunities appear.
    """

    DEFAULT_WATCHLIST_SIZE     = 12
    RESCORE_INTERVAL_HOURS     = 1     # Rescore every hour (was 4)
    ROTATION_THRESHOLD         = 10.0  # Lower bar for rotation (was 15)
    MIN_PAIRS                  = 5
    MAX_PAIRS                  = 500

    def __init__(self, watchlist_size: int = DEFAULT_WATCHLIST_SIZE):
        self._universe = PairUniverse()
        self._scorer   = PairScorer()
        self._lock     = threading.Lock()
        self._watchlist: dict[str, PairScore] = {}
        self._size     = min(max(watchlist_size, self.MIN_PAIRS), self.MAX_PAIRS)
        self._running  = False
        self._last_rescore: Optional[datetime] = None

        # Performance tracking
        self._pair_performance: dict[str, float] = {}

        # Callbacks
        self.on_pair_added:   Optional[Callable] = None
        self.on_pair_removed: Optional[Callable] = None

    def initialise(self, min_volume_usd: float = None,
                   include_high_risk: bool = False) -> list[str]:
        """Full initial selection: discover -> score -> select -> return symbols."""
        log.info("=" * 50)
        log.info("  MARKET SCANNER: INITIALISING WATCHLIST")
        log.info("=" * 50)
        log.info(f"Target watchlist size: {self._size} pairs")

        candidates = self._universe.get_tradeable_candidates(
            min_volume_usd=min_volume_usd,
            include_high_risk=include_high_risk,
        )
        log.info(f"Tradeable universe: {len(candidates)} pairs")

        # Score candidates — all of them when watchlist is large, top 50 otherwise
        if self._size > 50:
            top_candidates = candidates
        else:
            top_candidates = candidates[:50]
        log.info(f"Scoring {len(top_candidates)} candidates...")
        scores = self._scorer.score_and_rank(top_candidates, top_n=self._size)

        with self._lock:
            for score in scores:
                self._watchlist[score.symbol] = score

        self._last_rescore = datetime.now(timezone.utc)
        self._save_watchlist_snapshot("initial")

        symbols = list(self._watchlist.keys())
        log.info(f"Initial watchlist: {symbols}")
        return symbols

    def get_active_pairs(self) -> list[str]:
        with self._lock:
            return list(self._watchlist.keys())

    def get_score(self, symbol: str) -> Optional[PairScore]:
        with self._lock:
            return self._watchlist.get(symbol)

    def get_strategy_for(self, symbol: str) -> str:
        score = self.get_score(symbol)
        return score.recommended_strategy if score else "multi_strategy"

    def get_max_position_pct(self, symbol: str) -> float:
        score = self.get_score(symbol)
        return score.max_position_pct if score else 0.10

    def add_pair(self, symbol: str, score: PairScore):
        """Public method — add a pair to watchlist (used by OpportunityScanner)."""
        with self._lock:
            if symbol in self._watchlist:
                return  # Already watching
            # If at capacity, remove the lowest scorer
            if len(self._watchlist) >= self.MAX_PAIRS:
                lowest = min(self._watchlist, key=lambda s: self._watchlist[s].total_score)
                self._remove_pair(lowest, f"Replaced by scanner-found {symbol}")
        self._add_pair(symbol, score)

    def record_trade_pnl(self, symbol: str, pnl_gbp: float):
        with self._lock:
            self._pair_performance[symbol] = (
                self._pair_performance.get(symbol, 0.0) + pnl_gbp
            )

    def start_background_rescoring(self):
        self._running = True
        t = threading.Thread(target=self._rescore_loop, daemon=True)
        t.start()
        log.info(f"Background rescoring started (every {self.RESCORE_INTERVAL_HOURS}h)")

    def stop(self):
        self._running = False

    def _rescore_loop(self):
        while self._running:
            time.sleep(self.RESCORE_INTERVAL_HOURS * 3600)
            if not self._running:
                break
            log.info("=" * 50)
            log.info("  SCHEDULED MARKET RESCORE")
            log.info("=" * 50)
            try:
                self._run_rescore()
            except Exception as e:
                log.error(f"Rescore failed: {e}", exc_info=True)

    def _run_rescore(self):
        candidates = self._universe.get_tradeable_candidates()
        if self._size > 50:
            top_candidates = candidates
        else:
            top_candidates = candidates[:50]
        new_scores = self._scorer.score_and_rank(top_candidates, top_n=self._size * 2)

        new_scores_dict = {s.symbol: s for s in new_scores}
        current_symbols = set(self._watchlist.keys())

        additions  = []
        removals   = []
        unchanged  = []

        for new_sym, new_score in new_scores_dict.items():
            if new_sym in current_symbols:
                unchanged.append(new_sym)
                continue

            with self._lock:
                if not self._watchlist:
                    continue
                lowest_sym   = min(self._watchlist, key=lambda s: self._watchlist[s].total_score)
                lowest_score = self._watchlist[lowest_sym].total_score

            score_improvement = new_score.total_score - lowest_score
            if score_improvement >= self.ROTATION_THRESHOLD:
                lowest_perf = self._pair_performance.get(lowest_sym, 0.0)
                if score_improvement >= 20.0 or (score_improvement >= 15.0 and lowest_perf < -2.0):
                    removals.append((lowest_sym, f"Outscored by {new_sym} by {score_improvement:.0f}pts"))
                    additions.append((new_sym, new_score))
                    if len(additions) >= 3:
                        break

        for remove_sym, reason in removals:
            self._remove_pair(remove_sym, reason)
        for add_sym, score in additions:
            self._add_pair(add_sym, score)

        # Update scores for existing pairs
        with self._lock:
            for sym in unchanged:
                if sym in self._watchlist and sym in new_scores_dict:
                    self._watchlist[sym] = new_scores_dict[sym]

        self._last_rescore = datetime.now(timezone.utc)
        self._save_watchlist_snapshot("rescore")

        log.info(
            f"Rescore complete. "
            f"Added: {[s for s,_ in additions]} | "
            f"Removed: {[s for s,_ in removals]} | "
            f"Watchlist: {self.get_active_pairs()}"
        )

    def _add_pair(self, symbol: str, score: PairScore):
        with self._lock:
            self._watchlist[symbol] = score
        log.info(f"  ADDED to watchlist: {symbol} (score={score.total_score:.0f})")
        if self.on_pair_added:
            try:
                self.on_pair_added(symbol, score)
            except Exception as e:
                log.error(f"on_pair_added callback error: {e}")

    def _remove_pair(self, symbol: str, reason: str):
        with self._lock:
            self._watchlist.pop(symbol, None)
        log.info(f"  REMOVED from watchlist: {symbol} ({reason})")
        if self.on_pair_removed:
            try:
                self.on_pair_removed(symbol, reason)
            except Exception as e:
                log.error(f"on_pair_removed callback error: {e}")

    def _save_watchlist_snapshot(self, event: str):
        os.makedirs("logs/watchlist", exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = f"logs/watchlist/{event}_{ts}.json"
        with self._lock:
            data = {
                "event": event,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "pairs": [
                    {
                        "symbol": sym,
                        "quote_currency": getattr(s, "quote_currency", "USD"),
                        "score": s.total_score,
                        "regime": s.market_regime,
                        "strategy": s.recommended_strategy,
                        "reason": s.reason,
                    }
                    for sym, s in self._watchlist.items()
                ],
                "performance": self._pair_performance,
            }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def get_watchlist_report(self) -> str:
        with self._lock:
            items = sorted(self._watchlist.values(), key=lambda s: s.total_score, reverse=True)

        lines = [f"{'#':<3} {'Pair':<14} {'Score':>6} {'Regime':<18} {'Strategy':<25} {'PnL':>8} {'Risk'}"]
        lines.append("-" * 90)
        for i, s in enumerate(items, 1):
            pnl = self._pair_performance.get(s.symbol, 0.0)
            lines.append(
                f"{i:<3} {s.symbol:<14} {s.total_score:>6.1f} {s.market_regime:<18} "
                f"{s.recommended_strategy:<25} {pnl:>+8.2f} {s.risk_tier}"
            )
        if self._last_rescore:
            lines.append(f"\nLast rescored: {self._last_rescore.strftime('%H:%M UTC')}")
        return "\n".join(lines)
