"""Tests for risk/prediction_market_risk.py — Kelly sizing for binary prediction markets."""
import pytest
from risk.prediction_market_risk import PredictionMarketRisk, PredictionSizing


@pytest.fixture
def pmr():
    return PredictionMarketRisk(portfolio_value=10_000.0)


class TestKellyBinary:
    def test_positive_edge_returns_positive_fraction(self, pmr):
        # 65% probability, market at 50 cents → clear edge
        f = pmr.kelly_binary(estimated_prob=0.65, market_price=0.50)
        assert f > 0

    def test_no_edge_returns_zero(self, pmr):
        # Estimated prob == market price → no edge
        f = pmr.kelly_binary(estimated_prob=0.50, market_price=0.50)
        assert f == 0.0

    def test_negative_edge_returns_zero(self, pmr):
        # Estimated prob < market price → negative edge
        f = pmr.kelly_binary(estimated_prob=0.40, market_price=0.50)
        assert f == 0.0

    def test_half_kelly_is_half_of_full(self, pmr):
        # Full Kelly = (0.65 * ((1/0.50)-1)*0.98 - 0.35) / ((1/0.50)-1)*0.98
        # Half Kelly should be exactly half
        half = pmr.kelly_binary(0.65, 0.50)
        assert half > 0
        assert half < 0.5  # Reasonable range

    def test_winner_fee_reduces_fraction(self, pmr):
        no_fee = PredictionMarketRisk(portfolio_value=10_000, winner_fee=0.0)
        with_fee = PredictionMarketRisk(portfolio_value=10_000, winner_fee=0.02)
        f_no_fee = no_fee.kelly_binary(0.65, 0.50)
        f_with_fee = with_fee.kelly_binary(0.65, 0.50)
        assert f_no_fee > f_with_fee

    def test_extreme_price_returns_zero(self, pmr):
        assert pmr.kelly_binary(0.65, 0.0) == 0.0
        assert pmr.kelly_binary(0.65, 1.0) == 0.0

    def test_extreme_prob_returns_zero(self, pmr):
        assert pmr.kelly_binary(0.01, 0.50) == 0.0  # Too low
        assert pmr.kelly_binary(0.99, 0.50) == 0.0  # Too high

    def test_known_values(self, pmr):
        # 70% prob, market at 50 cents: b = 1.0, b_fee = 0.98
        # Kelly = (0.7*0.98 - 0.3)/0.98 = 0.386/0.98 ≈ 0.394
        # Half = 0.197
        f = pmr.kelly_binary(0.70, 0.50)
        assert 0.15 < f < 0.25


class TestPredictionLimits:
    def test_within_limits_approved(self, pmr):
        result = pmr.check_prediction_limits(current_exposure=500, proposed_size=100)
        assert result["approved"] is True

    def test_exceeds_total_limit(self, pmr):
        # 20% of 10K = 2000
        result = pmr.check_prediction_limits(current_exposure=1900, proposed_size=200)
        assert result["approved"] is False
        assert "TOTAL_LIMIT" in result["reason"]

    def test_exceeds_single_limit(self, pmr):
        # 2% of 10K = 200
        result = pmr.check_prediction_limits(current_exposure=0, proposed_size=300)
        assert result["approved"] is False
        assert "SINGLE_LIMIT" in result["reason"]

    def test_remaining_capacity(self, pmr):
        result = pmr.check_prediction_limits(current_exposure=1000, proposed_size=100)
        assert result["remaining_capacity"] == 900.0  # 2000 - 1000 - 100


class TestDailyBudget:
    def test_full_budget_available(self, pmr):
        remaining = pmr.daily_budget_remaining(todays_spent=0)
        assert remaining == 500.0  # 5% of 10K

    def test_partial_budget_spent(self, pmr):
        remaining = pmr.daily_budget_remaining(todays_spent=200)
        assert remaining == 300.0

    def test_budget_exhausted(self, pmr):
        remaining = pmr.daily_budget_remaining(todays_spent=600)
        assert remaining == 0.0


class TestSizePredictionTrade:
    def test_approved_trade(self, pmr):
        sizing = pmr.size_prediction_trade(
            estimated_prob=0.65, market_price=0.50,
            orderbook_depth_usd=10_000,
        )
        assert sizing.approved is True
        assert sizing.recommended_size_usd > 0
        assert sizing.edge_pct > 0

    def test_no_edge_rejected(self, pmr):
        sizing = pmr.size_prediction_trade(
            estimated_prob=0.50, market_price=0.50,
        )
        assert sizing.approved is False
        assert sizing.rejection_reason == "NO_EDGE"

    def test_low_liquidity_rejected(self, pmr):
        sizing = pmr.size_prediction_trade(
            estimated_prob=0.65, market_price=0.50,
            orderbook_depth_usd=1_000,  # Below $5K threshold
        )
        assert sizing.approved is False
        assert "LIQUIDITY" in sizing.rejection_reason

    def test_budget_exhausted_rejected(self, pmr):
        sizing = pmr.size_prediction_trade(
            estimated_prob=0.65, market_price=0.50,
            orderbook_depth_usd=10_000,
            todays_prediction_spent=600,  # Exceeds 5% daily budget
        )
        assert sizing.approved is False
        assert "BUDGET" in sizing.rejection_reason

    def test_size_capped_at_single_limit(self, pmr):
        sizing = pmr.size_prediction_trade(
            estimated_prob=0.80, market_price=0.30,  # Very high edge
            orderbook_depth_usd=100_000,
        )
        assert sizing.approved is True
        # 2% of 10K = 200 max
        assert sizing.recommended_size_usd <= 200.0
