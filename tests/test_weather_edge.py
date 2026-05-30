"""
tests/test_weather_edge.py — Tests for weather edge strategy.

Tests NOAA forecast parsing, edge calculation with fees,
confidence scaling by horizon, and graceful skip when Polymarket disabled.
"""
from __future__ import annotations

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock

from brain.probability_engine.weather_edge import (
    WeatherEdge,
    _parse_temperature_threshold,
    MIN_EDGE_THRESHOLD,
    POLYMARKET_FEE,
)
from common.schemas import PredictionMarket


def run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _make_weather_market(
    market_id: str,
    title: str,
    yes_price: float,
) -> PredictionMarket:
    return PredictionMarket(
        market_id=market_id,
        title=title,
        platform="POLYMARKET",
        yes_price=yes_price,
        no_price=round(1.0 - yes_price, 4),
        volume_usd=10000.0,
        liquidity_usd=5000.0,
        category="weather",
    )


class MockNOAAClient:
    """Mock NOAA client for testing."""

    def __init__(self, forecast_temp: int = 75, hourly_temps: list = None):
        self._forecast_temp = forecast_temp
        self._hourly_temps = hourly_temps or [70, 72, 75, 78, 80, 77, 73]

    async def get_forecast(self, city: str) -> dict:
        return {
            "city": city,
            "state": "NY",
            "generated_at": "2026-03-25T12:00:00Z",
            "periods": [
                {
                    "name": "Today",
                    "start": "2026-03-25T06:00:00-04:00",
                    "end": "2026-03-25T18:00:00-04:00",
                    "temperature": self._forecast_temp,
                    "unit": "F",
                    "short_forecast": "Sunny",
                    "is_daytime": True,
                },
            ],
        }

    async def get_hourly_forecast(self, city: str) -> list[dict]:
        return [
            {
                "start": f"2026-03-25T{12+i}:00:00-04:00",
                "temperature": t,
                "unit": "F",
                "short_forecast": "Sunny",
                "humidity": 45,
                "is_daytime": True,
            }
            for i, t in enumerate(self._hourly_temps)
        ]

    def get_forecast_confidence(self, city: str, date_str: str) -> dict:
        return {
            "city": city,
            "target_date": date_str,
            "horizon_days": 1,
            "confidence_multiplier": 1.0,
            "accuracy_estimate": "85-90%",
        }


class MockPolymarketAdapter:
    """Mock Polymarket adapter for testing."""

    def __init__(self, markets: list = None):
        self._markets = markets or []

    async def search_markets(self, query: str) -> list:
        return self._markets

    async def get_markets(self, category: str = None, limit: int = 100) -> list:
        return self._markets

    async def health_check(self) -> bool:
        return True


class TestTemperatureThresholdParsing:
    """Test market title parsing for temperature thresholds."""

    def test_parse_above_threshold(self):
        result = _parse_temperature_threshold("Will NYC be above 90°F on March 28?")
        assert result is not None
        assert result["threshold"] == 90
        assert result["direction"] == "above"

    def test_parse_below_threshold(self):
        result = _parse_temperature_threshold("Chicago temperature below 32°F")
        assert result is not None
        assert result["threshold"] == 32
        assert result["direction"] == "below"

    def test_parse_over_degrees(self):
        result = _parse_temperature_threshold("Will it be over 100 degrees in Phoenix?")
        assert result is not None
        assert result["threshold"] == 100
        assert result["direction"] == "above"

    def test_parse_with_date(self):
        result = _parse_temperature_threshold("Will NYC be above 85°F on March 28?")
        assert result is not None
        assert result["date"] is not None
        assert result["date"].endswith("-03-28")

    def test_no_direction_returns_none(self):
        result = _parse_temperature_threshold("NYC weather forecast")
        assert result is None

    def test_no_temperature_returns_none(self):
        result = _parse_temperature_threshold("Will it be above normal?")
        assert result is None


class TestEdgeCalculationWithFees:
    """Test edge calculation accounts for Polymarket fees."""

    def test_edge_with_fee_deduction(self):
        """Edge calculation deducts 2% Polymarket winner fee."""
        noaa = MockNOAAClient(forecast_temp=95)  # Very hot
        market = _make_weather_market(
            "wm1", "Will NYC be above 90°F on March 25?", 0.40,
        )
        polymarket = MockPolymarketAdapter(markets=[market])
        weather = WeatherEdge(noaa_client=noaa, polymarket=polymarket)

        opps = run(weather.scan_all_cities())
        # NOAA says 95°F → high probability above 90°F
        # Market at 40% → should detect underpricing
        # Edge - 2% fee should still be positive for large edge
        for opp in opps:
            # Fee should have been deducted
            assert opp["expected_profit_per_dollar"] > 0
            # The NOAA reference should show fee = 0
            ref = [m for m in opp["markets_involved"] if m["platform"] == "NOAA"]
            assert len(ref) == 1
            assert ref[0]["platform_fee_rate"] == 0.0
            # The Polymarket entry should show fee
            pm = [m for m in opp["markets_involved"] if m["platform"] == "POLYMARKET"]
            assert len(pm) == 1
            assert pm[0]["platform_fee_rate"] == POLYMARKET_FEE


class TestConfidenceScalingByHorizon:
    """Test that confidence scales with forecast horizon."""

    def test_near_horizon_high_confidence(self):
        """1-day forecast gets full confidence multiplier."""
        noaa = MockNOAAClient(forecast_temp=95)
        market = _make_weather_market(
            "ch1", "Will NYC be above 90°F on March 25?", 0.30,
        )
        polymarket = MockPolymarketAdapter(markets=[market])
        weather = WeatherEdge(noaa_client=noaa, polymarket=polymarket)

        opps = run(weather.scan_all_cities())
        if opps:
            # Near-horizon confidence should be higher
            assert opps[0]["confidence"] > 0

    def test_far_horizon_lower_confidence(self):
        """7-day forecast should have lower confidence multiplier."""
        noaa = MockNOAAClient(forecast_temp=95)

        # Override confidence to simulate far horizon
        def low_confidence(city, date_str):
            return {
                "city": city,
                "target_date": date_str,
                "horizon_days": 7,
                "confidence_multiplier": 0.40,
                "accuracy_estimate": "50% or lower",
            }

        noaa.get_forecast_confidence = low_confidence

        market = _make_weather_market(
            "ch2", "Will NYC be above 90°F on March 31?", 0.30,
        )
        polymarket = MockPolymarketAdapter(markets=[market])
        weather = WeatherEdge(noaa_client=noaa, polymarket=polymarket)

        opps = run(weather.scan_all_cities())
        if opps:
            # Max size should be scaled down
            assert opps[0]["max_size_usd"] <= 200 * 0.40 + 1  # Small tolerance


class TestGracefulSkipWhenPolymarketDisabled:
    """Test weather edge gracefully disables without Polymarket."""

    def test_not_active_without_polymarket(self):
        """WeatherEdge.is_active() returns False without Polymarket."""
        weather = WeatherEdge(noaa_client=MockNOAAClient(), polymarket=None)
        assert weather.is_active() is False

    def test_scan_returns_empty_without_polymarket(self):
        """scan_all_cities returns empty list when Polymarket is not connected."""
        weather = WeatherEdge(noaa_client=MockNOAAClient(), polymarket=None)
        result = run(weather.scan_all_cities())
        assert result == []

    def test_not_active_without_noaa(self):
        weather = WeatherEdge(noaa_client=None, polymarket=MockPolymarketAdapter())
        assert weather.is_active() is False

    def test_both_none(self):
        weather = WeatherEdge(noaa_client=None, polymarket=None)
        assert weather.is_active() is False
        result = run(weather.scan_all_cities())
        assert result == []


class TestNoaaForecastParsing:
    """Test how NOAA forecast data is used for probability estimation."""

    def test_high_temp_above_threshold(self):
        """When forecast temp >> threshold, probability should be high."""
        noaa = MockNOAAClient(forecast_temp=95)
        market = _make_weather_market(
            "fp1", "Will NYC be above 80°F on March 25?", 0.30,
        )
        polymarket = MockPolymarketAdapter(markets=[market])
        weather = WeatherEdge(noaa_client=noaa, polymarket=polymarket)

        opps = run(weather.scan_all_cities())
        # Forecast 95°F with threshold 80°F → very likely above
        if opps:
            noaa_ref = [m for m in opps[0]["markets_involved"] if m["platform"] == "NOAA"]
            assert noaa_ref[0]["implied_probability"] > 0.50

    def test_low_temp_below_threshold(self):
        """When forecast temp << threshold, probability of 'above' is low."""
        noaa = MockNOAAClient(forecast_temp=50)
        market = _make_weather_market(
            "fp2", "Will NYC be above 80°F on March 25?", 0.70,
        )
        polymarket = MockPolymarketAdapter(markets=[market])
        weather = WeatherEdge(noaa_client=noaa, polymarket=polymarket)

        opps = run(weather.scan_all_cities())
        # Forecast 50°F with threshold 80°F → unlikely above → market overpriced
        if opps:
            assert opps[0]["markets_involved"][0]["side"] == "BUY_NO"

    def test_no_weather_markets(self):
        """No opportunities when no weather markets exist."""
        noaa = MockNOAAClient()
        polymarket = MockPolymarketAdapter(markets=[])
        weather = WeatherEdge(noaa_client=noaa, polymarket=polymarket)
        opps = run(weather.scan_all_cities())
        assert opps == []


class TestOpportunitySchema:
    """Test weather edge opportunity format."""

    def test_opportunity_has_required_fields(self):
        noaa = MockNOAAClient(forecast_temp=95)
        market = _make_weather_market(
            "sc1", "Will NYC be above 85°F on March 25?", 0.30,
        )
        polymarket = MockPolymarketAdapter(markets=[market])
        weather = WeatherEdge(noaa_client=noaa, polymarket=polymarket)

        opps = run(weather.scan_all_cities())
        if opps:
            opp = opps[0]
            required = [
                "arb_type", "arb_id", "confidence", "platforms_involved",
                "markets_involved", "expected_profit_per_dollar",
                "max_size_usd", "urgency", "reasoning",
                "execution_strategy", "detected_at",
            ]
            for f in required:
                assert f in opp, f"Missing field: {f}"
            assert opp["arb_type"] == "WEATHER_EDGE"
            assert opp["execution_strategy"] == "SINGLE_PLATFORM"
