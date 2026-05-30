"""Tests for market.correlation_matrix — dynamic pair correlation tracking."""
import pytest
import math
from market.correlation_matrix import CorrelationMatrix, CorrelationResult


@pytest.fixture
def corr():
    return CorrelationMatrix(window=50, min_observations=10)


class TestBasicCorrelation:
    def test_insufficient_data(self, corr):
        for i in range(5):
            corr.update("BTC-USD", 60000 + i * 100)
            corr.update("ETH-USD", 3000 + i * 10)
        result = corr.correlation("BTC-USD", "ETH-USD")
        assert result is None

    def test_perfect_positive_correlation(self, corr):
        for i in range(30):
            corr.update("A-USD", 100 + i)
            corr.update("B-USD", 50 + i * 0.5)
        result = corr.correlation("A-USD", "B-USD")
        assert result is not None
        assert result > 0.95

    def test_uncorrelated(self, corr):
        import random
        random.seed(42)
        for i in range(30):
            corr.update("A-USD", 100 + random.gauss(0, 5))
            corr.update("B-USD", 50 + random.gauss(0, 3))
        result = corr.correlation("A-USD", "B-USD")
        assert result is not None
        assert abs(result) < 0.5


class TestEntryCheck:
    def test_no_open_positions(self, corr):
        result = corr.check_entry("BTC-USD", [])
        assert not result.blocked

    def test_same_base_blocked(self, corr):
        result = corr.check_entry("BTC-EUR", ["BTC-USD"])
        assert result.blocked
        assert result.correlation == 1.0
        assert "Same base" in result.reason

    def test_correlated_pair_blocked(self, corr):
        # Create highly correlated pairs
        for i in range(30):
            corr.update("AAA-USD", 100 + i * 2)
            corr.update("BBB-USD", 50 + i * 1)
        result = corr.check_entry("BBB-USD", ["AAA-USD"])
        assert result.blocked
        assert result.correlation > 0.85

    def test_uncorrelated_allowed(self, corr):
        import random
        random.seed(123)
        for i in range(30):
            corr.update("X-USD", 100 + random.gauss(0, 5))
            corr.update("Y-USD", 50 + random.gauss(0, 3))
        result = corr.check_entry("Y-USD", ["X-USD"])
        assert not result.blocked


class TestConcentrationRisk:
    def test_single_position(self, corr):
        assert corr.concentration_risk(["BTC-USD"]) == 0.0

    def test_correlated_positions(self, corr):
        for i in range(30):
            corr.update("A-USD", 100 + i)
            corr.update("B-USD", 50 + i * 0.5)
        risk = corr.concentration_risk(["A-USD", "B-USD"])
        assert risk > 0.5  # Should be high


class TestMatrix:
    def test_matrix_diagonal_is_one(self, corr):
        for i in range(30):
            corr.update("A-USD", 100 + i)
            corr.update("B-USD", 50 + i)
        matrix = corr.get_matrix(["A-USD", "B-USD"])
        assert matrix["A-USD"]["A-USD"] == 1.0
        assert matrix["B-USD"]["B-USD"] == 1.0


class TestSummary:
    def test_summary_structure(self, corr):
        for i in range(15):
            corr.update("BTC-USD", 60000 + i * 100)
        s = corr.summary()
        assert "tracked_pairs" in s
        assert "total_pairs" in s
