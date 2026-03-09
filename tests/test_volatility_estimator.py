"""Tests for market/volatility_estimator.py — per-tick rolling volatility."""
import math
from datetime import datetime, timezone
import pytest
from market.volatility_estimator import (
    VolatilityEstimator, VolThresholds,
    MIN_SL_PCT, MAX_SL_PCT, MIN_BREAKOUT_PCT, MAX_BREAKOUT_PCT,
)


@pytest.fixture
def vol():
    return VolatilityEstimator(window=100)


class TestVolatilityEstimator:
    def test_not_ready_with_few_ticks(self, vol):
        now = datetime.now(timezone.utc)
        for i in range(10):
            vol.on_tick("ETH-USD", 2000.0 + i, 0, 0, 0, now)
        assert not vol.is_ready("ETH-USD")

    def test_ready_after_min_ticks(self, vol):
        now = datetime.now(timezone.utc)
        for i in range(50):
            vol.on_tick("ETH-USD", 2000.0 + i * 0.1, 0, 0, 0, now)
        assert vol.is_ready("ETH-USD")

    def test_tick_vol_positive_for_varying_prices(self, vol):
        now = datetime.now(timezone.utc)
        # Simulate price moving up and down
        prices = [2000 + (i % 10) * 2 - 10 for i in range(50)]
        for p in prices:
            vol.on_tick("ETH-USD", p, 0, 0, 0, now)
        tv = vol.get_tick_vol("ETH-USD")
        assert tv > 0

    def test_tick_vol_zero_for_flat_prices(self, vol):
        now = datetime.now(timezone.utc)
        for _ in range(50):
            vol.on_tick("ETH-USD", 2000.0, 0, 0, 0, now)
        tv = vol.get_tick_vol("ETH-USD")
        assert tv == 0.0

    def test_thresholds_have_conservative_defaults(self, vol):
        """Insufficient data → conservative defaults."""
        t = vol.get_thresholds("UNKNOWN-PAIR")
        assert t.breakout_pct == 0.007
        assert t.stop_loss_pct == 0.015
        assert t.take_profit_pct == 0.030
        assert t.realised_vol == 0.0

    def test_thresholds_clamped_to_bounds(self, vol):
        now = datetime.now(timezone.utc)
        # High volatility: large price swings
        import random
        random.seed(42)
        price = 2000.0
        for _ in range(60):
            price *= (1 + random.gauss(0, 0.05))  # 5% per-tick vol
            vol.on_tick("ETH-USD", max(price, 1), 0, 0, 0, now)

        t = vol.get_thresholds("ETH-USD")
        assert t.stop_loss_pct >= MIN_SL_PCT
        assert t.stop_loss_pct <= MAX_SL_PCT
        assert t.breakout_pct >= MIN_BREAKOUT_PCT
        assert t.breakout_pct <= MAX_BREAKOUT_PCT

    def test_thresholds_are_vol_thresholds_type(self, vol):
        t = vol.get_thresholds("X")
        assert isinstance(t, VolThresholds)

    def test_realised_vol_scales_with_tick_vol(self, vol):
        now = datetime.now(timezone.utc)
        # Known volatility sequence
        for i in range(60):
            p = 100 * math.exp(0.001 * (i % 2 * 2 - 1))  # oscillating
            vol.on_tick("TEST", p, 0, 0, 0, now)
        rv = vol.get_realised_vol("TEST")
        assert rv > 0

    def test_summary(self, vol):
        now = datetime.now(timezone.utc)
        for i in range(40):
            vol.on_tick("A", 100 + i * 0.1, 0, 0, 0, now)
        s = vol.summary()
        assert "A" in s
        assert "ticks" in s["A"]

    def test_multiple_pairs_independent(self, vol):
        now = datetime.now(timezone.utc)
        # Flat price for A
        for _ in range(50):
            vol.on_tick("A", 100.0, 0, 0, 0, now)
        # Varying price for B
        for i in range(50):
            vol.on_tick("B", 100 + i, 0, 0, 0, now)

        assert vol.get_tick_vol("A") == 0.0
        assert vol.get_tick_vol("B") > 0
