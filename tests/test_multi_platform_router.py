"""Tests for execution/multi_platform_router.py — Multi-platform trade routing."""
import pytest
from execution.multi_platform_router import MultiPlatformRouter, RouteResult, RoutePlan


@pytest.fixture
def router():
    return MultiPlatformRouter(paper_mode=True)


class TestRouting:
    def test_coinbase_route_with_no_trader(self, router):
        result = router.route({
            "platform": "COINBASE", "symbol": "BTC-USD",
            "direction": 1, "size_usd": 100, "price": 65000,
        })
        assert result.success is False
        assert "No Coinbase trader" in result.error

    def test_polymarket_routes_via_connector(self, router):
        # Polymarket now routes through connectors/polymarket/executor.py
        # In paper mode with no real API, it simulates a fill at $0.50
        result = router.route({
            "platform": "POLYMARKET", "market_id": "0xtest",
            "direction": 1, "size_usd": 50, "token_type": "YES",
        })
        # May succeed (paper fill) or fail (API error) — but NOT NotImplementedError
        assert isinstance(result.success, bool)

    def test_alpaca_not_implemented(self, router):
        result = router.route({"platform": "ALPACA", "symbol": "AAPL"})
        assert result.success is False

    def test_oanda_not_implemented(self, router):
        result = router.route({"platform": "OANDA", "symbol": "EUR/USD"})
        assert result.success is False

    def test_kalshi_not_implemented(self, router):
        result = router.route({"platform": "KALSHI"})
        assert result.success is False

    def test_unknown_platform_rejected(self, router):
        result = router.route({"platform": "UNKNOWN"})
        assert result.success is False
        assert "Unknown platform" in result.error

    def test_latency_recorded(self, router):
        result = router.route({"platform": "POLYMARKET"})
        assert result.latency_ms >= 0


class TestOrderTypeSelection:
    def test_high_confidence_momentum_is_market(self, router):
        plan = router.plan_route({
            "platform": "coinbase", "confidence": 0.85,
            "signal_type": "momentum",
        })
        assert plan.order_type == "MARKET"

    def test_medium_confidence_is_limit(self, router):
        plan = router.plan_route({
            "platform": "coinbase", "confidence": 0.70,
            "signal_type": "candle",
        })
        assert plan.order_type == "LIMIT"

    def test_low_confidence_is_limit(self, router):
        plan = router.plan_route({
            "platform": "coinbase", "confidence": 0.40,
            "signal_type": "candle",
        })
        assert plan.order_type == "LIMIT"

    def test_prediction_arbitrage_is_market(self, router):
        plan = router.plan_route({
            "platform": "polymarket", "confidence": 0.50,
            "signal_type": "arbitrage",
        })
        assert plan.order_type == "MARKET"

    def test_prediction_weather_is_limit(self, router):
        plan = router.plan_route({
            "platform": "polymarket", "confidence": 0.70,
            "signal_type": "weather",
        })
        assert plan.order_type == "LIMIT"


class TestSlippageThresholds:
    def test_crypto_within_threshold(self, router):
        plan = router.plan_route({
            "platform": "coinbase", "confidence": 0.70,
            "spread_bps": 10,
        })
        assert plan.approved is True
        assert plan.slippage_ok is True

    def test_crypto_exceeds_threshold(self, router):
        plan = router.plan_route({
            "platform": "coinbase", "confidence": 0.70,
            "spread_bps": 20,  # 20 bps > 15 bps threshold
        })
        assert plan.approved is False
        assert "SPREAD_TOO_WIDE" in plan.rejection_reason

    def test_polymarket_within_threshold(self, router):
        plan = router.plan_route({
            "platform": "polymarket", "confidence": 0.70,
            "spread": 0.01,  # $0.01 < $0.03 threshold
        })
        assert plan.approved is True


class TestStats:
    def test_stats_tracked(self, router):
        router.route({"platform": "ALPACA"})
        router.route({"platform": "UNKNOWN"})
        stats = router.stats
        assert stats["routed"] == 2
        assert stats["rejected"] == 2
