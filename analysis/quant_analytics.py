"""Advanced quantitative analytics — sensitivity analysis, feature importance,
streak analysis, and regime-conditioned performance curves.

Runs as part of post-session analysis to identify parameter sensitivities,
the most predictive indicators, and behavioral patterns.
"""
from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field

log = logging.getLogger("quant_analytics")


@dataclass
class SensitivityResult:
    """Result of parameter sensitivity analysis."""
    parameter: str
    base_value: float
    best_value: float
    pnl_at_base: float
    pnl_at_best: float
    sensitivity: float  # % change in PnL per 1% change in parameter


@dataclass
class StreakAnalysis:
    """Win/loss streak statistics."""
    max_win_streak: int = 0
    max_loss_streak: int = 0
    avg_win_streak: float = 0.0
    avg_loss_streak: float = 0.0
    current_streak: int = 0
    current_streak_type: str = ""  # "win" or "loss"
    pnl_after_3_wins: float = 0.0   # Avg PnL of trade after 3+ wins
    pnl_after_3_losses: float = 0.0  # Avg PnL of trade after 3+ losses
    streak_distribution: dict = field(default_factory=dict)


@dataclass
class FeatureImportance:
    """Feature importance for strategy improvement."""
    feature: str
    importance: float  # 0-1 normalized importance
    correlation_with_pnl: float  # Pearson r with trade P&L
    direction: str  # "positive" or "negative"


@dataclass
class QuantReport:
    """Complete quantitative analytics report."""
    sensitivities: list[SensitivityResult] = field(default_factory=list)
    streak_analysis: StreakAnalysis = field(default_factory=StreakAnalysis)
    feature_importances: list[FeatureImportance] = field(default_factory=list)
    regime_curves: dict = field(default_factory=dict)  # regime -> cumulative P&L curve
    hourly_edge: dict = field(default_factory=dict)    # hour -> edge (WR - 0.5)
    pair_momentum: dict = field(default_factory=dict)  # pair -> recent momentum score
    risk_metrics: dict = field(default_factory=dict)    # VaR, CVaR, Sharpe, etc.


class QuantAnalytics:
    """Advanced quantitative analysis engine."""

    def __init__(self) -> None:
        pass

    def analyze_streaks(self, trades: list[dict]) -> StreakAnalysis:
        """Analyze win/loss streak patterns in trade history.

        Identifies whether the bot tends to go on winning/losing streaks
        and whether performance changes after streaks (tilt detection).
        """
        if not trades:
            return StreakAnalysis()

        result = StreakAnalysis()
        sorted_trades = sorted(trades, key=lambda t: t.get("closed_at", ""))

        streaks = []
        current_type = ""
        current_len = 0

        for t in sorted_trades:
            pnl = t.get("pnl_gbp", 0)
            trade_type = "win" if pnl > 0 else "loss"

            if trade_type == current_type:
                current_len += 1
            else:
                if current_len > 0:
                    streaks.append((current_type, current_len))
                current_type = trade_type
                current_len = 1

        if current_len > 0:
            streaks.append((current_type, current_len))
            result.current_streak = current_len
            result.current_streak_type = current_type

        # Max streaks
        win_streaks = [s[1] for s in streaks if s[0] == "win"]
        loss_streaks = [s[1] for s in streaks if s[0] == "loss"]

        result.max_win_streak = max(win_streaks) if win_streaks else 0
        result.max_loss_streak = max(loss_streaks) if loss_streaks else 0
        result.avg_win_streak = sum(win_streaks) / len(win_streaks) if win_streaks else 0
        result.avg_loss_streak = sum(loss_streaks) / len(loss_streaks) if loss_streaks else 0

        # Distribution
        for s_type, s_len in streaks:
            key = f"{s_type}_{s_len}"
            result.streak_distribution[key] = result.streak_distribution.get(key, 0) + 1

        # Performance after streaks (tilt detection)
        after_3_wins = []
        after_3_losses = []
        consecutive_wins = 0
        consecutive_losses = 0

        for t in sorted_trades:
            pnl = t.get("pnl_gbp", 0)
            if consecutive_wins >= 3:
                after_3_wins.append(pnl)
            if consecutive_losses >= 3:
                after_3_losses.append(pnl)

            if pnl > 0:
                consecutive_wins += 1
                consecutive_losses = 0
            else:
                consecutive_losses += 1
                consecutive_wins = 0

        result.pnl_after_3_wins = sum(after_3_wins) / len(after_3_wins) if after_3_wins else 0
        result.pnl_after_3_losses = sum(after_3_losses) / len(after_3_losses) if after_3_losses else 0

        return result

    def analyze_feature_importance(self, trades: list[dict]) -> list[FeatureImportance]:
        """Rank which trade attributes most predict P&L outcome.

        Examines: signal_strength, duration, size, regime, strategy, hour, etc.
        """
        if len(trades) < 10:
            return []

        features = []
        pnls = [t.get("pnl_gbp", 0) for t in trades]
        avg_pnl = sum(pnls) / len(pnls) if pnls else 0

        # Signal strength correlation
        strengths = [t.get("signal_strength", 0.5) for t in trades]
        if any(s != strengths[0] for s in strengths):
            corr = self._pearson(strengths, pnls)
            features.append(FeatureImportance(
                "signal_strength", abs(corr),
                corr, "positive" if corr > 0 else "negative"
            ))

        # Duration correlation
        durations = [t.get("duration_min", 0) for t in trades]
        if any(d != durations[0] for d in durations):
            corr = self._pearson(durations, pnls)
            features.append(FeatureImportance(
                "duration_min", abs(corr),
                corr, "positive" if corr > 0 else "negative"
            ))

        # Position size correlation
        sizes = [t.get("size_gbp", 0) for t in trades]
        if any(s != sizes[0] for s in sizes):
            corr = self._pearson(sizes, pnls)
            features.append(FeatureImportance(
                "size_gbp", abs(corr),
                corr, "positive" if corr > 0 else "negative"
            ))

        # Strategy win rate (categorical → importance by variance explained)
        strategy_pnls = defaultdict(list)
        for t in trades:
            strategy_pnls[t.get("strategy", "unknown")].append(t.get("pnl_gbp", 0))
        if len(strategy_pnls) > 1:
            between_var = sum(
                len(v) * (sum(v) / len(v) - avg_pnl) ** 2
                for v in strategy_pnls.values()
            ) / len(trades)
            total_var = sum((p - avg_pnl) ** 2 for p in pnls) / len(pnls)
            importance = between_var / total_var if total_var > 0 else 0
            features.append(FeatureImportance(
                "strategy", min(1.0, importance), importance, "categorical"
            ))

        # Regime win rate (categorical)
        regime_pnls = defaultdict(list)
        for t in trades:
            regime_pnls[t.get("regime", "unknown")].append(t.get("pnl_gbp", 0))
        if len(regime_pnls) > 1:
            between_var = sum(
                len(v) * (sum(v) / len(v) - avg_pnl) ** 2
                for v in regime_pnls.values()
            ) / len(trades)
            total_var = sum((p - avg_pnl) ** 2 for p in pnls) / len(pnls)
            importance = between_var / total_var if total_var > 0 else 0
            features.append(FeatureImportance(
                "regime", min(1.0, importance), importance, "categorical"
            ))

        # Hour of day importance
        hour_pnls = defaultdict(list)
        for t in trades:
            opened = t.get("opened_at", "")
            if len(opened) >= 13:
                try:
                    hour = int(opened[11:13])
                    hour_pnls[hour].append(t.get("pnl_gbp", 0))
                except ValueError:
                    pass
        if len(hour_pnls) > 1:
            between_var = sum(
                len(v) * (sum(v) / len(v) - avg_pnl) ** 2
                for v in hour_pnls.values()
            ) / len(trades)
            total_var = sum((p - avg_pnl) ** 2 for p in pnls) / len(pnls)
            importance = between_var / total_var if total_var > 0 else 0
            features.append(FeatureImportance(
                "hour_of_day", min(1.0, importance), importance, "categorical"
            ))

        # Sort by importance descending
        features.sort(key=lambda f: f.importance, reverse=True)
        return features

    def regime_performance_curves(self, trades: list[dict]) -> dict[str, list[float]]:
        """Build cumulative P&L curves per regime.

        Returns:
            Dict of regime -> list of cumulative P&L values.
        """
        by_regime: dict[str, list[float]] = defaultdict(list)
        for t in sorted(trades, key=lambda t: t.get("closed_at", "")):
            regime = t.get("regime", "unknown")
            pnl = t.get("pnl_gbp", 0)
            prev = by_regime[regime][-1] if by_regime[regime] else 0
            by_regime[regime].append(prev + pnl)
        return dict(by_regime)

    def hourly_edge_map(self, trades: list[dict]) -> dict[int, float]:
        """Calculate edge (WR - 50%) for each hour of the day.

        Positive edge = profitable hour. Negative = unprofitable.
        """
        hour_trades: dict[int, list[float]] = defaultdict(list)
        for t in trades:
            opened = t.get("opened_at", "")
            if len(opened) >= 13:
                try:
                    hour = int(opened[11:13])
                    hour_trades[hour].append(1.0 if t.get("pnl_gbp", 0) > 0 else 0.0)
                except ValueError:
                    pass

        edges = {}
        for hour, outcomes in hour_trades.items():
            if len(outcomes) >= 5:
                wr = sum(outcomes) / len(outcomes)
                edges[hour] = round(wr - 0.5, 3)
        return edges

    def pair_momentum_scores(self, trades: list[dict], recent_n: int = 10) -> dict[str, float]:
        """Calculate recent momentum score per pair.

        Positive momentum = pair has been profitable recently.
        Score = (recent wins - recent losses) / recent_n, weighted by recency.
        """
        by_pair: dict[str, list[dict]] = defaultdict(list)
        for t in sorted(trades, key=lambda t: t.get("closed_at", "")):
            by_pair[t.get("pair", "")].append(t)

        scores = {}
        for pair, pair_trades in by_pair.items():
            recent = pair_trades[-recent_n:]
            if len(recent) < 3:
                continue
            weighted_sum = 0
            for i, t in enumerate(recent):
                weight = (i + 1) / len(recent)  # More recent = higher weight
                pnl = t.get("pnl_gbp", 0)
                weighted_sum += weight * (1 if pnl > 0 else -1)
            scores[pair] = round(weighted_sum / len(recent), 3)
        return scores

    def compute_risk_metrics(self, trades: list[dict]) -> dict:
        """Calculate portfolio-level risk metrics from trade history."""
        if len(trades) < 5:
            return {}

        pnls = [t.get("pnl_gbp", 0) for t in trades]
        pnl_pcts = [t.get("pnl_pct", 0) for t in trades]

        avg_pnl = sum(pnls) / len(pnls)
        std_pnl = math.sqrt(sum((p - avg_pnl) ** 2 for p in pnls) / len(pnls)) if len(pnls) > 1 else 0

        # Sharpe-like ratio (per-trade, not annualized)
        sharpe = avg_pnl / std_pnl if std_pnl > 0 else 0

        # Sortino (downside deviation only)
        downside = [p for p in pnls if p < 0]
        down_std = math.sqrt(sum(p ** 2 for p in downside) / len(downside)) if downside else 0
        sortino = avg_pnl / down_std if down_std > 0 else 0

        # Profit factor
        gross_profit = sum(p for p in pnls if p > 0)
        gross_loss = abs(sum(p for p in pnls if p < 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        # Max drawdown from trade P&Ls
        cumulative = 0
        peak = 0
        max_dd = 0
        for p in pnls:
            cumulative += p
            peak = max(peak, cumulative)
            dd = peak - cumulative
            max_dd = max(max_dd, dd)

        # Expectancy
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        wr = len(wins) / len(pnls)
        avg_win = sum(wins) / len(wins) if wins else 0
        avg_loss = sum(losses) / len(losses) if losses else 0
        expectancy = wr * avg_win + (1 - wr) * avg_loss

        # Risk of ruin (simplified)
        # Using formula: R = ((1-edge)/(1+edge))^units
        edge = wr - 0.5
        risk_of_ruin = max(0, ((1 - abs(edge)) / (1 + abs(edge))) ** 20) if edge > 0 else 1.0

        return {
            "sharpe_per_trade": round(sharpe, 3),
            "sortino_per_trade": round(sortino, 3),
            "profit_factor": round(profit_factor, 2),
            "max_drawdown_gbp": round(max_dd, 2),
            "expectancy_gbp": round(expectancy, 4),
            "avg_win_gbp": round(avg_win, 4),
            "avg_loss_gbp": round(avg_loss, 4),
            "win_rate": round(wr, 3),
            "risk_of_ruin_20": round(risk_of_ruin, 4),
            "total_trades": len(pnls),
        }

    def full_report(self, trades: list[dict]) -> QuantReport:
        """Generate complete quantitative analytics report."""
        report = QuantReport()
        report.streak_analysis = self.analyze_streaks(trades)
        report.feature_importances = self.analyze_feature_importance(trades)
        report.regime_curves = self.regime_performance_curves(trades)
        report.hourly_edge = self.hourly_edge_map(trades)
        report.pair_momentum = self.pair_momentum_scores(trades)
        report.risk_metrics = self.compute_risk_metrics(trades)
        return report

    def generate_report_text(self, report: QuantReport) -> str:
        """Generate human-readable report text."""
        lines = ["# Quantitative Analytics Report", ""]

        # Risk metrics
        if report.risk_metrics:
            lines.append("## Risk Metrics")
            rm = report.risk_metrics
            lines.append(f"- Sharpe (per-trade): {rm.get('sharpe_per_trade', 0):.3f}")
            lines.append(f"- Sortino (per-trade): {rm.get('sortino_per_trade', 0):.3f}")
            lines.append(f"- Profit Factor: {rm.get('profit_factor', 0):.2f}")
            lines.append(f"- Expectancy: GBP{rm.get('expectancy_gbp', 0):+.4f}")
            lines.append(f"- Max Drawdown: GBP{rm.get('max_drawdown_gbp', 0):.2f}")
            lines.append(f"- Win Rate: {rm.get('win_rate', 0)*100:.1f}%")
            lines.append(f"- Risk of Ruin (20-unit): {rm.get('risk_of_ruin_20', 0)*100:.1f}%")
            lines.append("")

        # Streak analysis
        sa = report.streak_analysis
        if sa.max_win_streak > 0 or sa.max_loss_streak > 0:
            lines.append("## Streak Analysis")
            lines.append(f"- Max win streak: {sa.max_win_streak}")
            lines.append(f"- Max loss streak: {sa.max_loss_streak}")
            lines.append(f"- Avg win streak: {sa.avg_win_streak:.1f}")
            lines.append(f"- Avg loss streak: {sa.avg_loss_streak:.1f}")
            if sa.pnl_after_3_wins != 0:
                lines.append(f"- Avg P&L after 3+ wins: GBP{sa.pnl_after_3_wins:+.4f}")
            if sa.pnl_after_3_losses != 0:
                lines.append(f"- Avg P&L after 3+ losses: GBP{sa.pnl_after_3_losses:+.4f}")
            lines.append("")

        # Feature importance
        if report.feature_importances:
            lines.append("## Feature Importance (predictors of P&L)")
            for fi in report.feature_importances[:6]:
                lines.append(f"- {fi.feature}: importance={fi.importance:.3f} "
                             f"(corr={fi.correlation_with_pnl:+.3f}, {fi.direction})")
            lines.append("")

        # Hourly edge
        if report.hourly_edge:
            lines.append("## Hourly Edge (WR - 50%)")
            sorted_hours = sorted(report.hourly_edge.items())
            best = max(sorted_hours, key=lambda x: x[1])
            worst = min(sorted_hours, key=lambda x: x[1])
            lines.append(f"- Best hour: {best[0]:02d}:00 UTC (edge={best[1]:+.1%})")
            lines.append(f"- Worst hour: {worst[0]:02d}:00 UTC (edge={worst[1]:+.1%})")
            lines.append("")

        # Pair momentum
        if report.pair_momentum:
            lines.append("## Pair Momentum (recent performance)")
            sorted_pairs = sorted(report.pair_momentum.items(), key=lambda x: x[1], reverse=True)
            for pair, score in sorted_pairs[:5]:
                icon = "+" if score > 0 else ""
                lines.append(f"- {pair}: {icon}{score:.3f}")
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _pearson(x: list, y: list) -> float:
        """Calculate Pearson correlation coefficient."""
        n = min(len(x), len(y))
        if n < 3:
            return 0.0
        x = x[:n]
        y = y[:n]
        mx = sum(x) / n
        my = sum(y) / n
        cov = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / n
        sx = math.sqrt(sum((xi - mx) ** 2 for xi in x) / n)
        sy = math.sqrt(sum((yi - my) ** 2 for yi in y) / n)
        if sx == 0 or sy == 0:
            return 0.0
        return cov / (sx * sy)
