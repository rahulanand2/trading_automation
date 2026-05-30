"""Per-pair, per-regime strategy selector.

Picks the best strategy for a given trading context by scoring candidates
from the StrategyLibrary on regime alignment, live P&L, backtest quality,
freshness, and evolutionary generation.

Cache results for 30 minutes to avoid repeated DB queries on every tick.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

from strategies.strategy_spec import StrategySpec

log = logging.getLogger("strategy_selector")


class StrategySelector:
    """Scores and selects the best strategy for a (pair, regime, direction) context."""

    def __init__(self, library) -> None:
        """Initialise selector with a StrategyLibrary instance.

        Args:
            library: A StrategyLibrary providing strategy retrieval and stats.
        """
        self._library = library
        self._cache: dict = {}
        self._cache_ttl: float = 1800  # 30 minutes
        self._total_selections: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select(
        self, pair: str, regime: str, direction: int = 0
    ) -> StrategySpec | None:
        """Select the highest-scoring strategy for the given context.

        Args:
            pair: Trading pair (e.g. "ETH-USD").
            regime: Market regime (e.g. "BULL_TREND").
            direction: 1 for long-only, -1 for short-only, 0 for any.

        Returns:
            The best matching StrategySpec, or None if nothing qualifies.
        """
        cache_key = (pair, regime, direction)
        now = time.time()

        # Check cache
        if cache_key in self._cache:
            cached_spec, cached_at = self._cache[cache_key]
            if now - cached_at < self._cache_ttl:
                return cached_spec

        # Score all candidates
        scored = self._score_all(regime, direction)

        if not scored:
            self._cache[cache_key] = (None, now)
            self._total_selections += 1
            log.debug(
                "No strategies matched for pair=%s regime=%s direction=%d",
                pair, regime, direction,
            )
            return None

        # Best is first after sort (descending by score)
        scored.sort(key=lambda x: x[1], reverse=True)
        best_spec, best_score = scored[0]

        self._cache[cache_key] = (best_spec, now)
        self._total_selections += 1
        log.info(
            "Selected strategy %r (score=%.1f) for pair=%s regime=%s direction=%d",
            best_spec.name, best_score, pair, regime, direction,
        )
        return best_spec

    def select_top_n(
        self, pair: str, regime: str, n: int = 3
    ) -> list[tuple[StrategySpec, float]]:
        """Return the top N strategies with their scores for a given context.

        Args:
            pair: Trading pair.
            regime: Market regime.
            n: Number of top results to return (default 3).

        Returns:
            List of (StrategySpec, score) tuples sorted descending by score.
        """
        scored = self._score_all(regime, direction=0)
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:n]

    def invalidate_cache(self) -> None:
        """Clear the selection cache."""
        size = len(self._cache)
        self._cache.clear()
        log.debug("Strategy selector cache invalidated (%d entries cleared)", size)

    def stats(self) -> dict:
        """Return selector statistics.

        Returns:
            Dict with cache_size and total_selections.
        """
        return {
            "cache_size": len(self._cache),
            "total_selections": self._total_selections,
        }

    # ------------------------------------------------------------------
    # Internal scoring
    # ------------------------------------------------------------------

    def _score_all(
        self, regime: str, direction: int
    ) -> list[tuple[StrategySpec, float]]:
        """Score all active strategies that match the regime and direction.

        Returns a list of (spec, score) tuples (unsorted).
        """
        candidates = self._library.get_for_regime(regime)
        if not candidates:
            return []

        # Filter by direction
        if direction == 1:
            candidates = [
                s for s in candidates if s.direction in ("long", "both")
            ]
        elif direction == -1:
            candidates = [
                s for s in candidates if s.direction in ("short", "both")
            ]

        if not candidates:
            return []

        # Fetch stats rows from the library DB for all candidate IDs
        stats_map = self._fetch_stats(candidates)

        scored: list[tuple[StrategySpec, float]] = []
        for spec in candidates:
            row_stats = stats_map.get(spec.id, {})
            score = self._compute_score(spec, row_stats, regime)
            scored.append((spec, score))

        return scored

    def _fetch_stats(self, specs: list[StrategySpec]) -> dict[str, dict]:
        """Fetch DB stats (backtest_sharpe, backtest_wr, live_pnl, etc.) for specs.

        Returns a dict mapping strategy ID to a stats dict.
        """
        conn = self._library._conn()
        ids = [s.id for s in specs]

        stats_map: dict[str, dict] = {}
        for sid in ids:
            row = conn.execute(
                "SELECT backtest_sharpe, backtest_wr, live_pnl, live_trades "
                "FROM strategies WHERE id = ?",
                (sid,),
            ).fetchone()
            if row:
                stats_map[sid] = {
                    "backtest_sharpe": row["backtest_sharpe"] or 0.0,
                    "backtest_wr": row["backtest_wr"] or 0.0,
                    "live_pnl": row["live_pnl"] or 0.0,
                    "live_trades": row["live_trades"] or 0,
                }
        return stats_map

    def _compute_score(
        self, spec: StrategySpec, row_stats: dict, regime: str
    ) -> float:
        """Compute a 100-point composite score for a strategy.

        Breakdown:
            - Regime alignment:  40 pts
            - Live P&L:          25 pts
            - Backtest quality:  20 pts
            - Freshness:         10 pts
            - Generation:         5 pts
        """
        score = 0.0

        # --- Regime alignment (40 pts) ---
        if regime in spec.regime_targets:
            score += 40.0

        # --- Live P&L (25 pts) ---
        live_pnl = row_stats.get("live_pnl", 0.0)
        if live_pnl > 5.0:
            score += 25.0
        elif live_pnl > 2.0:
            score += 20.0
        elif live_pnl > 0.0:
            score += 15.0
        elif live_pnl == 0.0:
            score += 10.0
        elif live_pnl > -5.0:
            score += 5.0
        # else: < -5, 0 pts

        # --- Backtest quality (20 pts) ---
        bt_sharpe = row_stats.get("backtest_sharpe", 0.0)
        bt_wr = row_stats.get("backtest_wr", 0.0)

        # Sharpe component: 0-10 pts, linear interpolation capped at 1.0
        sharpe_pts = min(max(bt_sharpe / 1.0, 0.0), 1.0) * 10.0
        score += sharpe_pts

        # Win rate component: 0-10 pts, linear interpolation capped at 0.45
        wr_pts = min(max(bt_wr / 0.45, 0.0), 1.0) * 10.0
        score += wr_pts

        # --- Freshness (10 pts) ---
        score += self._freshness_score(spec.created_at)

        # --- Generation (5 pts) ---
        if spec.generation >= 2:
            score += 5.0
        elif spec.generation == 1:
            score += 3.0
        else:
            score += 1.0

        return score

    @staticmethod
    def _freshness_score(created_at: str) -> float:
        """Score freshness based on strategy creation date (0-10 pts)."""
        if not created_at:
            return 2.0

        try:
            created_dt = datetime.fromisoformat(created_at)
            # Ensure timezone-aware comparison
            now = datetime.now(timezone.utc)
            if created_dt.tzinfo is None:
                created_dt = created_dt.replace(tzinfo=timezone.utc)
            age_days = (now - created_dt).total_seconds() / 86400.0
        except (ValueError, TypeError):
            return 2.0

        if age_days <= 7:
            return 10.0
        elif age_days <= 30:
            return 7.0
        elif age_days <= 90:
            return 4.0
        else:
            return 2.0
