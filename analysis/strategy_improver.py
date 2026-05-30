"""Auto-improve: applies insights from SessionAnalyzer to trading config.

Reads unapplied insights from SessionStore and generates concrete changes:
- Blacklist losing (pair, strategy, regime) combos
- Boost winning combos with larger sizing
- Flag decaying strategies for review
- Skip unprofitable hours
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from analysis.session_store import SessionStore

log = logging.getLogger("strategy_improver")


@dataclass
class ImprovementPlan:
    """Concrete changes to apply to the next session."""
    combo_blacklist: list[dict] = field(default_factory=list)
    combo_boost: list[dict] = field(default_factory=list)
    sizing_overrides: dict[str, float] = field(default_factory=dict)
    hour_skips: list[int] = field(default_factory=list)
    decaying_strategies: list[str] = field(default_factory=list)
    applied_count: int = 0


class StrategyImprover:
    """Reads insights and produces an ImprovementPlan."""

    def __init__(self, store: SessionStore) -> None:
        self._store = store

    def build_plan(self) -> ImprovementPlan:
        """Load unapplied insights and produce an improvement plan."""
        plan = ImprovementPlan()
        insights = self._store.get_unapplied_insights()

        if not insights:
            log.info("No unapplied insights to process")
            return plan

        for ins in insights:
            itype = ins.get("insight_type", "")

            if itype == "combo_blacklist":
                plan.combo_blacklist.append({
                    "pair": ins.get("pair", ""),
                    "strategy": ins.get("strategy", ""),
                    "regime": ins.get("regime", ""),
                    "wr": ins.get("metric_value", 0),
                })

            elif itype == "combo_boost":
                plan.combo_boost.append({
                    "pair": ins.get("pair", ""),
                    "strategy": ins.get("strategy", ""),
                    "regime": ins.get("regime", ""),
                    "wr": ins.get("metric_value", 0),
                })
                # Give winning pairs a sizing boost
                pair = ins.get("pair", "")
                if pair:
                    plan.sizing_overrides[pair] = max(
                        plan.sizing_overrides.get(pair, 1.0), 1.2
                    )

            elif itype == "hour_skip":
                rec = ins.get("recommendation", "")
                # Parse "Skip hour 14: WR=20%"
                try:
                    hour = int(rec.split("hour")[1].split(":")[0].strip())
                    if hour not in plan.hour_skips:
                        plan.hour_skips.append(hour)
                except (ValueError, IndexError):
                    pass

            elif itype == "strategy_decay":
                strat = ins.get("strategy", "")
                if strat and strat not in plan.decaying_strategies:
                    plan.decaying_strategies.append(strat)

        plan.applied_count = len(insights)
        log.info(
            "Improvement plan: %d blacklisted, %d boosted, "
            "%d hour_skips, %d decaying",
            len(plan.combo_blacklist), len(plan.combo_boost),
            len(plan.hour_skips), len(plan.decaying_strategies),
        )
        return plan

    def mark_applied(self, insights: list[dict] | None = None) -> int:
        """Mark all unapplied insights as applied.

        Returns:
            Number of insights marked.
        """
        if insights is None:
            insights = self._store.get_unapplied_insights()
        count = 0
        for ins in insights:
            self._store.mark_insight_applied(ins["id"])
            count += 1
        return count
