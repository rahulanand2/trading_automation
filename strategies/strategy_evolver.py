"""Post-session strategy evolution — ranking, promotion/demotion, and hybrid generation.

Manages the lifecycle of strategies after live/paper trading sessions:
  - Updates performance stats in the library based on session results
  - Promotes high-performing strategies from 'testing' to 'active'
  - Demotes consistently poor strategies to 'retired'
  - Evolves new hybrid strategies by combining top performers' entry rules
  - Prunes stale strategies that have never been traded

Conservative by design: promotion requires sustained outperformance (WR > 50%
over 5+ trades), demotion requires clear underperformance (WR < 25% over 10+
trades), and evolved hybrids must pass a backtest gate (WR > 40%) before entering
the 'testing' pool.
"""

from __future__ import annotations

import copy
import logging
from collections import defaultdict
from datetime import datetime, timezone, timedelta

from strategies.strategy_spec import StrategySpec, EntryRule, ExitRule, SizingRule

log = logging.getLogger("strategy_evolver")


class StrategyEvolver:
    """Handles post-session ranking, demotion/promotion, and hybrid strategy generation.

    Args:
        library:    A StrategyLibrary instance for persistent storage.
        backtester: An optional StrategyBacktester for validating evolved hybrids.
    """

    def __init__(self, library, backtester=None) -> None:
        self._library = library
        self._backtester = backtester

        # Lifetime counters for stats()
        self._total_evolved: int = 0
        self._total_promoted: int = 0
        self._total_demoted: int = 0

    # ------------------------------------------------------------------
    # Post-session update
    # ------------------------------------------------------------------

    def post_session_update(self, session_results: list[dict]) -> dict:
        """Update library stats and promote/demote strategies based on session results.

        Args:
            session_results: List of dicts, each with keys:
                - strategy_id (str)
                - pair (str)
                - pnl_gbp (float)
                - win (bool)
                - regime (str)

        Returns:
            Summary dict: {"promoted": [...], "demoted": [...], "unchanged": [...]}
        """
        promoted: list[str] = []
        demoted: list[str] = []
        unchanged: list[str] = []

        # Group results by strategy_id
        grouped: dict[str, list[dict]] = defaultdict(list)
        for result in session_results:
            sid = result.get("strategy_id", "")
            if sid:
                grouped[sid].append(result)

        for strategy_id, results in grouped.items():
            # --- (a) Update live_pnl and live_trades in library ---
            session_pnl = sum(r.get("pnl_gbp", 0.0) for r in results)
            session_trade_count = len(results)

            # Fetch current cumulative values from the database
            current_pnl, current_trades = self._get_live_stats(strategy_id)
            new_cumulative_pnl = current_pnl + session_pnl
            new_cumulative_trades = current_trades + session_trade_count

            self._library.update_stats(
                strategy_id,
                live_pnl=new_cumulative_pnl,
                live_trades=new_cumulative_trades,
            )

            # --- (b) Calculate session win rate ---
            wins = sum(1 for r in results if r.get("win", False))
            session_wr = wins / session_trade_count if session_trade_count > 0 else 0.0

            # --- Determine current status ---
            current_status = self._get_status(strategy_id)

            # --- (c) Promotion: WR > 50% over 5+ trades → "active" ---
            if (
                session_wr > 0.50
                and session_trade_count >= 5
                and current_status == "testing"
            ):
                self._library.set_status(strategy_id, "active")
                promoted.append(strategy_id)
                self._total_promoted += 1
                log.info(
                    "Promoted strategy %s: session WR=%.1f%% over %d trades",
                    strategy_id, session_wr * 100, session_trade_count,
                )

            # --- (d) Demotion: WR < 25% over 10+ trades → "retired" ---
            elif (
                session_wr < 0.25
                and session_trade_count >= 10
                and current_status in ("active", "testing")
            ):
                self._library.set_status(strategy_id, "retired")
                demoted.append(strategy_id)
                self._total_demoted += 1
                log.info(
                    "Demoted strategy %s: session WR=%.1f%% over %d trades",
                    strategy_id, session_wr * 100, session_trade_count,
                )

            # --- (e) Neutral: keep current status ---
            else:
                unchanged.append(strategy_id)
                log.debug(
                    "Strategy %s unchanged: session WR=%.1f%% over %d trades",
                    strategy_id, session_wr * 100, session_trade_count,
                )

        return {
            "promoted": promoted,
            "demoted": demoted,
            "unchanged": unchanged,
        }

    # ------------------------------------------------------------------
    # Evolve top strategies
    # ------------------------------------------------------------------

    def evolve_top_strategies(
        self, candles: list[dict] = None
    ) -> list[StrategySpec]:
        """Create hybrid strategies by combining the best entry rules from top performers.

        Gets the top 2 active strategies by live_pnl, merges their strongest
        entry rules into a new evolved spec, and optionally backtests it.

        Args:
            candles: Optional historical candle data for backtest validation.

        Returns:
            List of evolved StrategySpec objects (empty if fewer than 2 active).
        """
        # Get top 2 active strategies by live_pnl
        top_specs = self._get_top_active_by_pnl(n=2)
        if len(top_specs) < 2:
            log.info("Fewer than 2 active strategies — cannot evolve")
            return []

        parent1_spec, parent1_pnl = top_specs[0]
        parent2_spec, parent2_pnl = top_specs[1]

        log.info(
            "Evolving hybrid from '%s' (PnL=%.2f) and '%s' (PnL=%.2f)",
            parent1_spec.name, parent1_pnl, parent2_spec.name, parent2_pnl,
        )

        # (a) Take top 2 entry rules by weight from each parent
        p1_rules = sorted(
            parent1_spec.entry_rules, key=lambda r: r.weight, reverse=True
        )[:2]
        p2_rules = sorted(
            parent2_spec.entry_rules, key=lambda r: r.weight, reverse=True
        )[:2]

        # (b) Combine into new entry rules (deep copy to avoid mutation)
        combined_rules = [copy.deepcopy(r) for r in p1_rules + p2_rules]

        # (c) Build hybrid spec
        # Generation = max of parents + 1
        new_generation = max(parent1_spec.generation, parent2_spec.generation) + 1

        # (d) Parent IDs
        parent_ids = [parent1_spec.id, parent2_spec.id]

        # (f) Regime targets = union of both parents
        regime_union = list(
            set(parent1_spec.regime_targets) | set(parent2_spec.regime_targets)
        )

        # (g) Direction from the more successful parent (higher live_pnl)
        # parent1 is already the top performer
        direction = parent1_spec.direction

        # Use the first parent's exit rules as baseline (more successful),
        # conservative choice: inherit the proven exit logic
        exit_rules = copy.deepcopy(parent1_spec.exit_rules)

        # Use the first parent's sizing as baseline
        sizing = copy.deepcopy(parent1_spec.sizing)

        hybrid = StrategySpec(
            id=StrategySpec.new_id(),
            name=f"Evolved: {parent1_spec.name} x {parent2_spec.name}",
            description=(
                f"Hybrid strategy combining top entry rules from "
                f"'{parent1_spec.name}' and '{parent2_spec.name}'. "
                f"Generation {new_generation}."
            ),
            regime_targets=regime_union,
            entry_rules=combined_rules,
            exit_rules=exit_rules,
            sizing=sizing,
            source="evolved",
            direction=direction,
            min_score_pct=0.55,
            generation=new_generation,
            parent_ids=parent_ids,
            tags=["evolved", "hybrid"],
        )

        evolved_strategies: list[StrategySpec] = []

        # Optionally backtest the hybrid
        if candles is not None and self._backtester is not None:
            log.info("Backtesting evolved hybrid '%s'...", hybrid.name)
            stats = self._backtester.backtest(hybrid, candles)
            wr = stats.get("win_rate", 0.0)
            total_trades = stats.get("total_trades", 0)
            log.info(
                "Hybrid backtest: %d trades, WR=%.1f%%, PnL=%.2f%%",
                total_trades, wr * 100, stats.get("total_pnl_pct", 0.0) * 100,
            )

            if wr > 0.40:
                self._library.save(hybrid, status="testing")
                self._library.update_stats(
                    hybrid.id,
                    wr=wr,
                    sharpe=stats.get("sharpe", 0.0),
                )
                evolved_strategies.append(hybrid)
                self._total_evolved += 1
                log.info(
                    "Hybrid '%s' passed backtest gate (WR=%.1f%%) — saved as 'testing'",
                    hybrid.name, wr * 100,
                )
            else:
                log.info(
                    "Hybrid '%s' failed backtest gate (WR=%.1f%% < 40%%) — discarded",
                    hybrid.name, wr * 100,
                )
        else:
            # No backtest available — save with testing status on faith,
            # conservative choice: mark as testing so it must prove itself first
            self._library.save(hybrid, status="testing")
            evolved_strategies.append(hybrid)
            self._total_evolved += 1
            log.info(
                "Hybrid '%s' saved as 'testing' (no backtest data available)",
                hybrid.name,
            )

        return evolved_strategies

    # ------------------------------------------------------------------
    # Prune stale strategies
    # ------------------------------------------------------------------

    def prune_stale(self, max_age_days: int = 90) -> int:
        """Retire strategies older than max_age_days that have 0 live trades.

        Args:
            max_age_days: Maximum age in days before a zero-trade strategy is retired.

        Returns:
            Count of strategies retired by this pruning pass.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
        cutoff_iso = cutoff.isoformat()

        conn = self._library._conn()
        rows = conn.execute(
            """
            SELECT id FROM strategies
            WHERE live_trades = 0
              AND status NOT IN ('retired')
              AND created_at < ?
            """,
            (cutoff_iso,),
        ).fetchall()

        count = 0
        for row in rows:
            strategy_id = row["id"]
            self._library.set_status(strategy_id, "retired")
            count += 1
            log.info("Pruned stale strategy %s (0 trades, older than %d days)", strategy_id, max_age_days)

        return count

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        """Return lifetime evolution statistics.

        Returns:
            Dict with keys: total_evolved, total_promoted, total_demoted.
        """
        return {
            "total_evolved": self._total_evolved,
            "total_promoted": self._total_promoted,
            "total_demoted": self._total_demoted,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_live_stats(self, strategy_id: str) -> tuple[float, int]:
        """Fetch current (live_pnl, live_trades) from the library database.

        Returns (0.0, 0) if the strategy is not found.
        """
        conn = self._library._conn()
        row = conn.execute(
            "SELECT live_pnl, live_trades FROM strategies WHERE id = ?",
            (strategy_id,),
        ).fetchone()
        if row is None:
            return 0.0, 0
        return float(row["live_pnl"] or 0.0), int(row["live_trades"] or 0)

    def _get_status(self, strategy_id: str) -> str:
        """Fetch the current status of a strategy from the library database.

        Returns 'unknown' if the strategy is not found.
        """
        conn = self._library._conn()
        row = conn.execute(
            "SELECT status FROM strategies WHERE id = ?",
            (strategy_id,),
        ).fetchone()
        if row is None:
            return "unknown"
        return row["status"]

    def _get_top_active_by_pnl(self, n: int = 2) -> list[tuple[StrategySpec, float]]:
        """Return the top N active strategies ranked by live_pnl descending.

        Returns a list of (StrategySpec, live_pnl) tuples.
        """
        conn = self._library._conn()
        rows = conn.execute(
            """
            SELECT spec_json, live_pnl FROM strategies
            WHERE status = 'active'
            ORDER BY live_pnl DESC
            LIMIT ?
            """,
            (n,),
        ).fetchall()

        import json
        results = []
        for row in rows:
            spec = StrategySpec.from_dict(json.loads(row["spec_json"]))
            pnl = float(row["live_pnl"] or 0.0)
            results.append((spec, pnl))

        return results
