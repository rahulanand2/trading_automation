"""Tests for execution/statistical_learner.py — Wilson score CI, time decay."""
from datetime import datetime, timedelta, timezone
import pytest
from execution.statistical_learner import StatisticalLearner, wilson_score_interval


class TestWilsonScore:
    def test_zero_total_returns_zero(self):
        lower, upper = wilson_score_interval(0, 0)
        assert lower == 0.0
        assert upper == 0.0

    def test_all_wins(self):
        lower, upper = wilson_score_interval(10, 10)
        assert lower > 0.5
        assert upper <= 1.0

    def test_all_losses(self):
        lower, upper = wilson_score_interval(0, 10)
        assert lower >= 0.0
        assert upper < 0.5

    def test_50_50(self):
        lower, upper = wilson_score_interval(50, 100)
        assert 0.35 < lower < 0.5
        assert 0.5 < upper < 0.65

    def test_small_sample_wide_ci(self):
        lower, upper = wilson_score_interval(1, 2)
        assert (upper - lower) > 0.3  # Wide CI with small sample

    def test_large_sample_narrow_ci(self):
        lower, upper = wilson_score_interval(500, 1000)
        assert (upper - lower) < 0.1  # Narrow CI with large sample


@pytest.fixture
def learner():
    return StatisticalLearner(ledger=None)


class TestStatisticalLearner:
    def test_no_data_neutral_signal(self, learner):
        signal = learner.get_learning_signal("ETH-USD", "BULL_TREND")
        assert signal.sample_count == 0
        assert signal.sizing_multiplier == 1.0
        assert not signal.sufficient_data

    def test_insufficient_samples_neutral(self, learner):
        """Below MIN_SAMPLES → neutral multiplier."""
        for i in range(5):
            learner.record_outcome({
                "pair": "ETH-USD", "regime": "BULL_TREND",
                "pnl_gbp": 1.0, "closed_at": datetime.now(timezone.utc).isoformat(),
            })
        signal = learner.get_learning_signal("ETH-USD", "BULL_TREND")
        assert signal.sample_count == 5
        assert not signal.sufficient_data
        assert signal.sizing_multiplier == 1.0

    def test_sufficient_samples_adjusts_multiplier(self, learner):
        """Above MIN_SAMPLES with wins → multiplier > 1.0."""
        now = datetime.now(timezone.utc)
        for i in range(15):
            learner.record_outcome({
                "pair": "ETH-USD", "regime": "BULL_TREND",
                "pnl_gbp": 2.0 if i % 3 != 0 else -1.0,  # 67% win rate
                "closed_at": now.isoformat(),
            })
        signal = learner.get_learning_signal("ETH-USD", "BULL_TREND")
        assert signal.sufficient_data
        assert signal.sizing_multiplier > 1.0

    def test_all_losses_low_multiplier(self, learner):
        now = datetime.now(timezone.utc)
        for _ in range(15):
            learner.record_outcome({
                "pair": "ETH-USD", "regime": "BEAR",
                "pnl_gbp": -2.0,
                "closed_at": now.isoformat(),
            })
        signal = learner.get_learning_signal("ETH-USD", "BEAR")
        assert signal.sufficient_data
        assert signal.sizing_multiplier == 0.5  # Floor

    def test_time_decay(self, learner):
        """Recent outcomes are weighted more than old ones."""
        now = datetime.now(timezone.utc)
        old = (now - timedelta(hours=200)).isoformat()  # Very old

        # 10 old wins + 5 recent losses
        for _ in range(10):
            learner.record_outcome({
                "pair": "X", "regime": "R", "pnl_gbp": 5.0, "closed_at": old,
            })
        for _ in range(5):
            learner.record_outcome({
                "pair": "X", "regime": "R", "pnl_gbp": -3.0,
                "closed_at": now.isoformat(),
            })

        signal = learner.get_learning_signal("X", "R")
        # Weighted win rate should be pulled down by recent losses
        assert signal.weighted_wins < 10  # Old wins are decayed

    def test_regime_partitioned(self, learner):
        """Learning is independent per regime."""
        now = datetime.now(timezone.utc).isoformat()
        for _ in range(12):
            learner.record_outcome({
                "pair": "ETH-USD", "regime": "BULL", "pnl_gbp": 3.0, "closed_at": now,
            })
        for _ in range(12):
            learner.record_outcome({
                "pair": "ETH-USD", "regime": "BEAR", "pnl_gbp": -2.0, "closed_at": now,
            })

        bull = learner.get_learning_signal("ETH-USD", "BULL")
        bear = learner.get_learning_signal("ETH-USD", "BEAR")
        assert bull.sizing_multiplier > bear.sizing_multiplier

    def test_convenience_method(self, learner):
        mult = learner.get_sizing_multiplier("ETH-USD", "unknown")
        assert mult == 1.0  # No data → neutral

    def test_summary(self, learner):
        now = datetime.now(timezone.utc).isoformat()
        learner.record_outcome({
            "pair": "ETH-USD", "regime": "BULL", "pnl_gbp": 1.0, "closed_at": now,
        })
        s = learner.summary()
        assert "ETH-USD/BULL" in s

    def test_multiplier_bounds(self, learner):
        """Multiplier always between MIN and MAX."""
        now = datetime.now(timezone.utc).isoformat()
        for _ in range(20):
            learner.record_outcome({
                "pair": "A", "regime": "R", "pnl_gbp": 100.0, "closed_at": now,
            })
        signal = learner.get_learning_signal("A", "R")
        assert signal.sizing_multiplier <= 1.5
        assert signal.sizing_multiplier >= 0.5
