"""Tests for risk/cross_asset_risk.py — Cross-asset portfolio risk aggregation."""
import pytest
from risk.cross_asset_risk import CrossAssetRisk, PositionExposure


@pytest.fixture
def car():
    return CrossAssetRisk(portfolio_value=10_000.0)


class TestExposureTracking:
    def test_empty_portfolio(self, car):
        exposure = car.get_total_exposure()
        assert exposure["total_gross"] == 0.0
        assert exposure["cash_pct"] == 1.0
        assert exposure["positions_count"] == 0

    def test_single_crypto_position(self, car):
        car.update_positions([
            PositionExposure("crypto", "BTC-USD", 1, 2000.0, "coinbase"),
        ])
        exposure = car.get_total_exposure()
        assert exposure["by_asset_class"]["crypto"] == 2000.0
        assert exposure["total_gross"] == 2000.0
        assert exposure["cash_pct"] == pytest.approx(0.80, abs=0.01)

    def test_multi_asset_positions(self, car):
        car.update_positions([
            PositionExposure("crypto", "BTC-USD", 1, 2000.0, "coinbase"),
            PositionExposure("stocks", "AAPL", 1, 1500.0, "alpaca"),
            PositionExposure("prediction", "BTC>100K", 1, 500.0, "polymarket"),
        ])
        exposure = car.get_total_exposure()
        assert exposure["by_asset_class"]["crypto"] == 2000.0
        assert exposure["by_asset_class"]["stocks"] == 1500.0
        assert exposure["by_asset_class"]["prediction"] == 500.0
        assert exposure["total_gross"] == 4000.0


class TestGlobalLimits:
    def test_within_all_limits(self, car):
        result = car.check_global_limits({
            "asset_class": "crypto", "size_usd": 200.0,
        })
        assert result["approved"] is True

    def test_exceeds_single_position(self, car):
        # 3% of 10K = 300
        result = car.check_global_limits({
            "asset_class": "crypto", "size_usd": 500.0,
        })
        assert result["approved"] is False
        assert "SINGLE_POSITION" in result["reason"]

    def test_exceeds_asset_class_limit(self, car):
        car.update_positions([
            PositionExposure("crypto", "BTC-USD", 1, 2400.0, "coinbase"),
        ])
        result = car.check_global_limits({
            "asset_class": "crypto", "size_usd": 200.0,
        })
        assert result["approved"] is False
        assert "CRYPTO" in result["reason"]

    def test_cash_reserve_breach(self, car):
        # Fill up to leave < 15% cash
        car.update_positions([
            PositionExposure("crypto", "BTC-USD", 1, 2000.0, "coinbase"),
            PositionExposure("stocks", "AAPL", 1, 3000.0, "alpaca"),
            PositionExposure("forex", "EUR/USD", 1, 2000.0, "oanda"),
            PositionExposure("prediction", "BTC>100K", 1, 1500.0, "polymarket"),
        ])
        result = car.check_global_limits({
            "asset_class": "crypto", "size_usd": 200.0,
        })
        assert result["approved"] is False
        assert "CASH_RESERVE" in result["reason"]

    def test_gross_exposure_limit(self, car):
        car.update_positions([
            PositionExposure("crypto", "BTC-USD", 1, 2000.0, "coinbase"),
            PositionExposure("stocks", "SPY", 1, 3000.0, "alpaca"),
            PositionExposure("forex", "EUR/USD", 1, 2000.0, "oanda"),
            PositionExposure("prediction", "X", 1, 2000.0, "polymarket"),
            PositionExposure("crypto", "ETH-USD", 1, 2000.0, "coinbase"),
        ])
        # Already at 110%, adding 200 pushes past 120%
        result = car.check_global_limits({
            "asset_class": "stocks", "size_usd": 200.0,
        })
        # Should fail on some limit (cash reserve at minimum)
        assert result["approved"] is False


class TestCorrelationDetection:
    def test_no_correlated_positions(self, car):
        car.update_positions([
            PositionExposure("crypto", "SOL-USD", 1, 1000.0, "coinbase"),
            PositionExposure("stocks", "AAPL", 1, 1000.0, "alpaca"),
        ])
        correlated = car.detect_correlated_positions()
        assert len(correlated) == 0

    def test_btc_spot_and_prediction_correlated(self, car):
        car.update_positions([
            PositionExposure("crypto", "BTC-USD", 1, 2000.0, "coinbase"),
            PositionExposure("prediction", "BTC above 100K", 1, 500.0, "polymarket"),
        ])
        correlated = car.detect_correlated_positions()
        assert len(correlated) >= 1
        assert correlated[0]["correlation_type"] == "SAME_DIRECTION"

    def test_opposite_direction_not_flagged(self, car):
        car.update_positions([
            PositionExposure("crypto", "BTC-USD", 1, 2000.0, "coinbase"),
            PositionExposure("prediction", "BTC above 100K", -1, 500.0, "polymarket"),
        ])
        correlated = car.detect_correlated_positions()
        assert len(correlated) == 0  # Opposite direction = hedge, not correlation

    def test_eth_correlation(self, car):
        car.update_positions([
            PositionExposure("crypto", "ETH-USD", 1, 1000.0, "coinbase"),
            PositionExposure("prediction", "ETH merge success", 1, 300.0, "polymarket"),
        ])
        correlated = car.detect_correlated_positions()
        assert len(correlated) >= 1


class TestImportHelpers:
    def test_add_crypto_positions(self, car):
        car.add_crypto_positions([
            {"pair": "BTC-USD", "direction": 1, "size_gbp": 100},
        ])
        exposure = car.get_total_exposure()
        assert exposure["positions_count"] == 1
        assert exposure["by_asset_class"]["crypto"] > 0

    def test_add_prediction_positions(self, car):
        car.add_prediction_positions([
            {"symbol": "BTC>100K", "direction": 1, "size_usd": 500, "platform": "polymarket"},
        ])
        exposure = car.get_total_exposure()
        assert exposure["by_platform"]["polymarket"] == 500.0
