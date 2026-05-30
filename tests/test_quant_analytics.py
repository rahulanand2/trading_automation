"""Tests for analysis.quant_analytics — advanced quantitative analysis."""
import pytest
from datetime import datetime, timezone
from analysis.quant_analytics import QuantAnalytics


@pytest.fixture
def qa():
    return QuantAnalytics()


def _trade(pair="ETH-USD", pnl=1.0, strategy="tiered_signal",
           regime="BULL_TREND", hour=14, size=10.0, strength=0.6, duration=30.0):
    ts = f"2026-03-10T{hour:02d}:00:00+00:00"
    return {
        "pair": pair, "direction": "LONG", "size_gbp": size,
        "entry_price": 2000.0, "exit_price": 2000 + pnl * 100,
        "pnl_gbp": pnl, "pnl_pct": pnl / size,
        "reason": "TAKE_PROFIT" if pnl > 0 else "STOP_LOSS",
        "opened_at": ts, "closed_at": ts,
        "duration_min": duration, "strategy": strategy,
        "regime": regime, "signal_strength": strength,
    }


class TestStreakAnalysis:
    def test_empty(self, qa):
        sa = qa.analyze_streaks([])
        assert sa.max_win_streak == 0

    def test_win_streak(self, qa):
        trades = [_trade(pnl=1.0) for _ in range(5)]
        sa = qa.analyze_streaks(trades)
        assert sa.max_win_streak == 5
        assert sa.max_loss_streak == 0
        assert sa.current_streak == 5
        assert sa.current_streak_type == "win"

    def test_mixed_streaks(self, qa):
        trades = (
            [_trade(pnl=1.0) for _ in range(3)] +
            [_trade(pnl=-1.0) for _ in range(4)] +
            [_trade(pnl=1.0) for _ in range(2)]
        )
        sa = qa.analyze_streaks(trades)
        assert sa.max_win_streak == 3
        assert sa.max_loss_streak == 4

    def test_tilt_detection(self, qa):
        # 4 losses then 5 more trades
        trades = (
            [_trade(pnl=-1.0) for _ in range(4)] +
            [_trade(pnl=0.5) for _ in range(5)]
        )
        sa = qa.analyze_streaks(trades)
        # After 3+ losses, subsequent trades should be tracked
        assert sa.pnl_after_3_losses != 0


class TestFeatureImportance:
    def test_insufficient_data(self, qa):
        trades = [_trade() for _ in range(5)]
        fi = qa.analyze_feature_importance(trades)
        assert fi == []

    def test_strategy_importance(self, qa):
        # Strategy A always wins, Strategy B always loses
        trades = (
            [_trade(pnl=2.0, strategy="Winner") for _ in range(10)] +
            [_trade(pnl=-2.0, strategy="Loser") for _ in range(10)]
        )
        fi = qa.analyze_feature_importance(trades)
        strat_fi = [f for f in fi if f.feature == "strategy"]
        assert len(strat_fi) == 1
        assert strat_fi[0].importance > 0.5

    def test_signal_strength_correlation(self, qa):
        # Higher strength → higher pnl
        trades = [_trade(pnl=s, strength=s) for s in [0.3, 0.5, 0.7, 0.9] * 5]
        fi = qa.analyze_feature_importance(trades)
        strength_fi = [f for f in fi if f.feature == "signal_strength"]
        assert len(strength_fi) == 1
        assert strength_fi[0].correlation_with_pnl > 0


class TestRegimeCurves:
    def test_curves_by_regime(self, qa):
        trades = (
            [_trade(pnl=1.0, regime="BULL_TREND") for _ in range(3)] +
            [_trade(pnl=-0.5, regime="BEAR_TREND") for _ in range(3)]
        )
        curves = qa.regime_performance_curves(trades)
        assert "BULL_TREND" in curves
        assert "BEAR_TREND" in curves
        assert curves["BULL_TREND"][-1] == 3.0  # Cumulative 3 * £1
        assert curves["BEAR_TREND"][-1] == -1.5


class TestHourlyEdge:
    def test_edge_map(self, qa):
        trades = (
            [_trade(pnl=1.0, hour=10) for _ in range(8)] +
            [_trade(pnl=-1.0, hour=10) for _ in range(2)] +
            [_trade(pnl=-1.0, hour=3) for _ in range(8)] +
            [_trade(pnl=1.0, hour=3) for _ in range(2)]
        )
        edges = qa.hourly_edge_map(trades)
        assert edges[10] > 0   # 80% WR → positive edge
        assert edges[3] < 0    # 20% WR → negative edge


class TestPairMomentum:
    def test_momentum_scores(self, qa):
        trades = (
            [_trade(pair="BTC-USD", pnl=1.0) for _ in range(5)] +
            [_trade(pair="DOGE-USD", pnl=-1.0) for _ in range(5)]
        )
        scores = qa.pair_momentum_scores(trades)
        assert scores.get("BTC-USD", 0) > 0
        assert scores.get("DOGE-USD", 0) < 0


class TestRiskMetrics:
    def test_basic_metrics(self, qa):
        trades = (
            [_trade(pnl=2.0) for _ in range(6)] +
            [_trade(pnl=-1.0) for _ in range(4)]
        )
        rm = qa.compute_risk_metrics(trades)
        assert rm["win_rate"] == 0.6
        assert rm["profit_factor"] > 1.0
        assert rm["expectancy_gbp"] > 0
        assert rm["total_trades"] == 10

    def test_empty(self, qa):
        rm = qa.compute_risk_metrics([])
        assert rm == {}


class TestFullReport:
    def test_report_generation(self, qa):
        trades = [_trade(pnl=1.0 if i % 3 != 0 else -0.5, hour=10 + i % 6) for i in range(30)]
        report = qa.full_report(trades)
        assert report.risk_metrics["total_trades"] == 30
        assert report.streak_analysis.max_win_streak > 0
        text = qa.generate_report_text(report)
        assert "Quantitative Analytics" in text
        assert "Risk Metrics" in text
