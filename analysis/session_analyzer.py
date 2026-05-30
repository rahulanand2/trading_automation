"""Post-session analysis — identifies winning/losing patterns across all history.

Runs after each session ends. Reads ALL trades from SessionStore (cross-session),
computes per-pair, per-strategy, per-regime, per-hour stats, finds losing combos,
detects strategy decay, and generates actionable insights.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from analysis.session_store import SessionStore

log = logging.getLogger("session_analyzer")


@dataclass
class AnalysisReport:
    """Results of post-session analysis."""
    total_trades: int = 0
    total_pnl: float = 0.0
    win_rate: float = 0.0
    pair_stats: dict = field(default_factory=dict)
    strategy_stats: dict = field(default_factory=dict)
    regime_stats: dict = field(default_factory=dict)
    hour_stats: dict = field(default_factory=dict)
    losing_combos: list = field(default_factory=list)
    winning_combos: list = field(default_factory=list)
    decaying_strategies: list = field(default_factory=list)
    session_trend: str = "unknown"  # improving / stable / degrading


class SessionAnalyzer:
    """Analyzes all historical trades to find patterns and generate insights."""

    def __init__(self, store: SessionStore) -> None:
        self._store = store

    def analyze(self, min_combo_trades: int = 5, decay_window: int = 50) -> AnalysisReport:
        """Run full analysis across all sessions.

        Args:
            min_combo_trades: Minimum trades to consider a combo statistically relevant.
            decay_window: Number of recent trades to compare against all-time for decay detection.

        Returns:
            AnalysisReport with all findings.
        """
        report = AnalysisReport()

        # Session trend doesn't require trades
        report.session_trend = self._session_trend()

        all_trades = self._store.get_all_trades(limit=100000)
        report.total_trades = len(all_trades)
        if not all_trades:
            return report

        report.total_pnl = sum(t["pnl_gbp"] for t in all_trades if t["pnl_gbp"])
        wins = sum(1 for t in all_trades if t.get("pnl_gbp", 0) > 0)
        report.win_rate = wins / len(all_trades) if all_trades else 0

        # Per-dimension stats
        report.pair_stats = self._store.win_rate_by("pair", min_trades=3)
        report.strategy_stats = self._store.win_rate_by("strategy", min_trades=3)
        report.regime_stats = self._store.win_rate_by("regime", min_trades=3)
        report.hour_stats = self._store.hour_performance(min_trades=3)

        # Combo analysis
        combos = self._store.combo_performance(min_trades=min_combo_trades)
        report.losing_combos = [
            c for c in combos if c["wr"] < 0.30
        ]
        report.winning_combos = [
            c for c in combos if c["wr"] > 0.60
        ]

        # Strategy decay detection
        report.decaying_strategies = self._detect_decay(all_trades, decay_window)

        return report

    def _detect_decay(self, all_trades: list[dict], window: int = 50) -> list[dict]:
        """Detect strategies whose recent performance is significantly worse than all-time."""
        by_strategy: dict[str, list] = {}
        for t in all_trades:
            s = t.get("strategy", "")
            if s:
                by_strategy.setdefault(s, []).append(t)

        decaying = []
        for strat, trades in by_strategy.items():
            if len(trades) < window + 10:
                continue
            # Sort by closed_at ascending
            sorted_trades = sorted(trades, key=lambda t: t.get("closed_at", ""))
            all_wins = sum(1 for t in sorted_trades if t.get("pnl_gbp", 0) > 0)
            all_wr = all_wins / len(sorted_trades)

            recent = sorted_trades[-window:]
            recent_wins = sum(1 for t in recent if t.get("pnl_gbp", 0) > 0)
            recent_wr = recent_wins / len(recent)

            drop = all_wr - recent_wr
            if drop > 0.10:  # >10pp drop
                decaying.append({
                    "strategy": strat,
                    "all_time_wr": round(all_wr, 3),
                    "recent_wr": round(recent_wr, 3),
                    "drop_pp": round(drop * 100, 1),
                    "total_trades": len(sorted_trades),
                })
        return decaying

    def _session_trend(self) -> str:
        """Determine if performance is improving, stable, or degrading over recent sessions."""
        sessions = self._store.get_session_list()
        completed = [s for s in sessions if s.get("total_pnl") is not None and s.get("ended_at")]
        if len(completed) < 3:
            return "insufficient_data"

        # Compare last 3 sessions
        recent = sorted(completed, key=lambda s: s["started_at"], reverse=True)[:3]
        pnls = [s["total_pnl"] for s in recent]

        if all(p > 0 for p in pnls):
            return "improving"
        if all(p < 0 for p in pnls):
            return "degrading"
        if pnls[0] > pnls[1] > pnls[2]:
            return "improving"
        if pnls[0] < pnls[1] < pnls[2]:
            return "degrading"
        return "stable"

    def generate_report_text(self, report: AnalysisReport) -> str:
        """Generate human-readable analysis report."""
        lines = [
            f"# Post-Session Analysis",
            f"",
            f"**Total trades:** {report.total_trades}",
            f"**Total P&L:** GBP{report.total_pnl:+.2f}",
            f"**Win rate:** {report.win_rate*100:.1f}%",
            f"**Session trend:** {report.session_trend}",
            f"",
        ]

        if report.losing_combos:
            lines.append("## Losing Combos (WR < 30%)")
            for c in report.losing_combos:
                lines.append(
                    f"- {c['pair']} + {c['strategy']} in {c['regime']}: "
                    f"WR={c['wr']*100:.0f}% ({c['trades']} trades, "
                    f"GBP{c['total_pnl']:+.2f})"
                )
            lines.append("")

        if report.winning_combos:
            lines.append("## Winning Combos (WR > 60%)")
            for c in report.winning_combos:
                lines.append(
                    f"- {c['pair']} + {c['strategy']} in {c['regime']}: "
                    f"WR={c['wr']*100:.0f}% ({c['trades']} trades, "
                    f"GBP{c['total_pnl']:+.2f})"
                )
            lines.append("")

        if report.decaying_strategies:
            lines.append("## Strategy Decay Detected")
            for d in report.decaying_strategies:
                lines.append(
                    f"- {d['strategy']}: all-time WR={d['all_time_wr']*100:.0f}% "
                    f"-> recent WR={d['recent_wr']*100:.0f}% "
                    f"(drop={d['drop_pp']:.1f}pp, {d['total_trades']} trades)"
                )
            lines.append("")

        if report.pair_stats:
            lines.append("## Top Pairs by P&L")
            sorted_pairs = sorted(
                report.pair_stats.items(),
                key=lambda x: x[1]["total_pnl"],
                reverse=True,
            )
            for pair, stats in sorted_pairs[:5]:
                lines.append(
                    f"- {pair}: WR={stats['wr']*100:.0f}% "
                    f"({stats['trades']} trades, GBP{stats['total_pnl']:+.2f})"
                )
            lines.append("")

        return "\n".join(lines)

    def save_insights(self, report: AnalysisReport) -> int:
        """Save actionable insights to the session store for pickup by next session.

        Returns:
            Number of insights saved.
        """
        count = 0
        for combo in report.losing_combos:
            self._store.save_insight(
                insight_type="combo_blacklist",
                recommendation=f"Skip {combo['pair']} + {combo['strategy']} in {combo['regime']}",
                pair=combo["pair"],
                strategy=combo["strategy"],
                regime=combo["regime"],
                metric_name="wr",
                metric_value=combo["wr"],
            )
            count += 1

        for combo in report.winning_combos:
            self._store.save_insight(
                insight_type="combo_boost",
                recommendation=f"Boost {combo['pair']} + {combo['strategy']} in {combo['regime']}",
                pair=combo["pair"],
                strategy=combo["strategy"],
                regime=combo["regime"],
                metric_name="wr",
                metric_value=combo["wr"],
            )
            count += 1

        for decay in report.decaying_strategies:
            self._store.save_insight(
                insight_type="strategy_decay",
                recommendation=f"{decay['strategy']} decaying: {decay['drop_pp']:.1f}pp drop",
                strategy=decay["strategy"],
                metric_name="wr_drop_pp",
                metric_value=decay["drop_pp"],
            )
            count += 1

        # Hour-based skip recommendations
        for hour, stats in report.hour_stats.items():
            if stats["wr"] < 0.30 and stats["trades"] >= 5:
                self._store.save_insight(
                    insight_type="hour_skip",
                    recommendation=f"Skip hour {hour}: WR={stats['wr']*100:.0f}%",
                    metric_name="wr",
                    metric_value=stats["wr"],
                )
                count += 1

        log.info("Saved %d insights to session store", count)
        return count
