"""Cross-session learner — loads ALL historical data at startup to inform the current session.

Runs once at bot startup. Reads trades, insights, and session history
from SessionStore to build a CrossSessionInsights object that the bot
uses to configure blacklists, sizing overrides, and strategy preferences.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from analysis.session_store import SessionStore
from analysis.strategy_improver import StrategyImprover, ImprovementPlan

log = logging.getLogger("cross_session_learner")


@dataclass
class CrossSessionInsights:
    """Actionable insights derived from all historical sessions."""
    pair_blacklist: list[str] = field(default_factory=list)
    combo_blacklist: list[dict] = field(default_factory=list)
    combo_boost: list[dict] = field(default_factory=list)
    sizing_overrides: dict[str, float] = field(default_factory=dict)
    hour_skips: list[int] = field(default_factory=list)
    decaying_strategies: list[str] = field(default_factory=list)
    session_trend: str = "unknown"
    total_historical_trades: int = 0
    sessions_analyzed: int = 0


class CrossSessionLearner:
    """Loads historical insights at startup for the current session."""

    def __init__(self, store: SessionStore) -> None:
        self._store = store
        self._improver = StrategyImprover(store)

    def load_insights(self) -> CrossSessionInsights:
        """Load all available insights from historical sessions.

        Returns:
            CrossSessionInsights with blacklists, boosts, sizing overrides, etc.
        """
        insights = CrossSessionInsights()

        # Count historical trades and sessions
        insights.total_historical_trades = self._store.trade_count()
        sessions = self._store.get_session_list()
        insights.sessions_analyzed = len(sessions)

        # Build plan from unapplied insights (even if no trades yet)
        plan = self._improver.build_plan()
        insights.combo_blacklist = plan.combo_blacklist
        insights.combo_boost = plan.combo_boost
        insights.sizing_overrides = plan.sizing_overrides
        insights.hour_skips = plan.hour_skips
        insights.decaying_strategies = plan.decaying_strategies

        # Detect consistently losing pairs (all-time WR < 25% with 10+ trades)
        pair_stats = self._store.win_rate_by("pair", min_trades=10)
        for pair, stats in pair_stats.items():
            if stats["wr"] < 0.25:
                insights.pair_blacklist.append(pair)

        # Detect edge decay (recent 14-day vs all-time)
        insights.session_trend = self._compute_trend(sessions)

        log.info(
            "Cross-session loaded: %d trades, %d sessions, "
            "%d pair_blacklist, %d combo_blacklist, %d combo_boost, "
            "%d hour_skips, trend=%s",
            insights.total_historical_trades, insights.sessions_analyzed,
            len(insights.pair_blacklist), len(insights.combo_blacklist),
            len(insights.combo_boost), len(insights.hour_skips),
            insights.session_trend,
        )
        return insights

    def _compute_trend(self, sessions: list[dict]) -> str:
        """Compute performance trend from session P&L history."""
        completed = [
            s for s in sessions
            if s.get("total_pnl") is not None and s.get("ended_at")
        ]
        if len(completed) < 3:
            return "insufficient_data"

        recent = sorted(completed, key=lambda s: s["started_at"], reverse=True)[:5]
        pnls = [s["total_pnl"] for s in recent]

        pos_count = sum(1 for p in pnls if p > 0)
        if pos_count >= len(pnls) * 0.7:
            return "improving"
        if pos_count <= len(pnls) * 0.3:
            return "degrading"
        return "stable"

    def apply_to_brain(self, brain, insights: CrossSessionInsights) -> None:
        """Apply insights to the TradeBrain (quarantine losers, boost winners).

        Args:
            brain: TradeBrain instance with quarantine/sizing methods.
            insights: CrossSessionInsights from load_insights().
        """
        if not brain:
            return

        # Quarantine losing pairs in the brain
        for pair in insights.pair_blacklist:
            if hasattr(brain, "quarantine_pair"):
                brain.quarantine_pair(pair, reason="cross_session_blacklist")
                log.info("Quarantined pair: %s", pair)

        # Apply sizing overrides
        for pair, mult in insights.sizing_overrides.items():
            if hasattr(brain, "set_sizing_override"):
                brain.set_sizing_override(pair, mult)

        log.info(
            "Applied %d pair blacklists and %d sizing overrides to brain",
            len(insights.pair_blacklist), len(insights.sizing_overrides),
        )

    def mark_insights_applied(self) -> int:
        """Mark all processed insights as applied.

        Returns:
            Number of insights marked.
        """
        return self._improver.mark_applied()
