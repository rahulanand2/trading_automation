"""Tests for data/derived_indicators.py — Prediction market and alt data indicators."""
import pytest
from data.derived_indicators import (
    orderbook_imbalance, price_momentum, volume_spike_detector,
    implied_probability_from_price, get_fear_greed, compute_rsi,
)


class TestOrderbookImbalance:
    def test_balanced_orderbook(self):
        result = orderbook_imbalance({"bid_volume": 100, "ask_volume": 100})
        assert result == pytest.approx(0.5)

    def test_buy_pressure(self):
        result = orderbook_imbalance({"bid_volume": 80, "ask_volume": 20})
        assert result == pytest.approx(0.8)

    def test_sell_pressure(self):
        result = orderbook_imbalance({"bid_volume": 20, "ask_volume": 80})
        assert result == pytest.approx(0.2)

    def test_empty_orderbook(self):
        result = orderbook_imbalance({})
        assert result == 0.5  # Neutral default

    def test_raw_bids_asks(self):
        result = orderbook_imbalance({
            "bids": [[100, 50], [99, 30]],
            "asks": [[101, 10], [102, 10]],
        })
        # bid_vol=80, ask_vol=20, ratio=0.8
        assert result == pytest.approx(0.8)


class TestPriceMomentum:
    def test_upward_momentum(self):
        prices = [100, 101, 102, 103, 104, 105]
        m = price_momentum(prices, window=5)
        assert m > 0

    def test_downward_momentum(self):
        prices = [105, 104, 103, 102, 101, 100]
        m = price_momentum(prices, window=5)
        assert m < 0

    def test_flat_momentum(self):
        prices = [100, 100, 100, 100]
        m = price_momentum(prices, window=3)
        assert m == 0.0

    def test_single_price(self):
        m = price_momentum([100])
        assert m == 0.0

    def test_window_larger_than_data(self):
        prices = [100, 105]
        m = price_momentum(prices, window=100)
        assert m == pytest.approx(0.05)


class TestVolumeSpikeDetector:
    def test_spike_detected(self):
        volumes = [100, 100, 100, 100, 300]  # Last = 3x average
        assert volume_spike_detector(volumes, threshold=2.0) is True

    def test_no_spike(self):
        volumes = [100, 100, 100, 100, 120]  # Last = 1.2x average
        assert volume_spike_detector(volumes, threshold=2.0) is False

    def test_empty_history(self):
        assert volume_spike_detector([], threshold=2.0) is False

    def test_single_entry(self):
        assert volume_spike_detector([100], threshold=2.0) is False

    def test_custom_threshold(self):
        volumes = [100, 100, 100, 100, 180]
        assert volume_spike_detector(volumes, threshold=1.5) is True
        assert volume_spike_detector(volumes, threshold=2.0) is False


class TestImpliedProbability:
    def test_basic_conversion(self):
        assert implied_probability_from_price(0.65) == 0.65

    def test_clamped_low(self):
        assert implied_probability_from_price(-0.1) == 0.0

    def test_clamped_high(self):
        assert implied_probability_from_price(1.5) == 1.0

    def test_extreme_values(self):
        assert implied_probability_from_price(0.0) == 0.0
        assert implied_probability_from_price(1.0) == 1.0


class TestFearGreed:
    def test_returns_neutral(self):
        result = get_fear_greed()
        assert result["score"] == 50
        assert result["label"] == "NEUTRAL"
        assert "components" in result


class TestComputeRSI:
    def test_uptrend_high_rsi(self):
        prices = list(range(100, 130))
        rsi = compute_rsi(prices, period=14)
        assert rsi > 70

    def test_downtrend_low_rsi(self):
        prices = list(range(130, 100, -1))
        rsi = compute_rsi(prices, period=14)
        assert rsi < 30

    def test_insufficient_data(self):
        prices = [100, 101, 102]
        rsi = compute_rsi(prices, period=14)
        assert rsi == 50.0

    def test_flat_prices_neutral(self):
        prices = [100] * 30
        rsi = compute_rsi(prices, period=14)
        assert rsi == 50.0  # No changes = neutral
