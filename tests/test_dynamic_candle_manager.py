"""Tests for data/dynamic_candle_manager.py — per-coin dynamic candle evaluation."""
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pandas as pd
import pytest

from data.dynamic_candle_manager import (
    CoinCandleTracker,
    DynamicCandleConfig,
    DynamicCandleManager,
    TriggerType,
)


def _ts(base, offset_s=0):
    """Helper to create UTC timestamps."""
    return base + timedelta(seconds=offset_s)


@pytest.fixture
def config():
    """Fast test config: 60s candles, short cooldowns."""
    return DynamicCandleConfig(
        candle_duration_s=60,
        min_candle_age_s=5,
        breakout_threshold=0.01,       # 1%
        volume_spike_mult=3.0,
        momentum_pct=0.005,            # 0.5%
        momentum_window_ticks=5,
        evaluation_cooldown_s=2,
        adaptive_thresholds=False,
        min_ticks_for_trigger=3,
    )


@pytest.fixture
def mgr(config):
    return DynamicCandleManager(config=config)


class TestDynamicCandleManager:

    def test_candle_close_fires_independently(self, config):
        """Two pairs fire CANDLE_CLOSE at different times."""
        fired = []

        def on_eval(pair, candle, trigger, history_df):
            fired.append((pair, trigger))

        mgr = DynamicCandleManager(config=config)
        mgr.on_evaluate = on_eval

        # Seed both pairs with enough history (50+ candles)
        base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        seed_candles = []
        for i in range(55):
            seed_candles.append({
                "open_time": _ts(base, -3600 * (55 - i)),
                "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                "volume": 10.0, "tick_count": 50, "source": "historical",
            })

        mgr.add_pair("COIN-A")
        mgr.add_pair("COIN-B")
        mgr._trackers["COIN-A"].seed(list(seed_candles))
        mgr._trackers["COIN-B"].seed(list(seed_candles))

        # Feed ticks to COIN-A within a 60s candle
        t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        for i in range(10):
            mgr.on_tick("COIN-A", 100.0, 99.9, 100.1, 1.0, _ts(t0, i * 5))

        # Cross candle boundary for COIN-A only
        import time
        time.sleep(0.05)  # Let daemon threads finish
        mgr.on_tick("COIN-A", 100.0, 99.9, 100.1, 1.0, _ts(t0, 61))
        time.sleep(0.1)

        a_fires = [f for f in fired if f[0] == "COIN-A"]
        b_fires = [f for f in fired if f[0] == "COIN-B"]
        assert len(a_fires) >= 1
        assert a_fires[0][1] == TriggerType.CANDLE_CLOSE
        assert len(b_fires) == 0  # COIN-B never received ticks

    def test_price_breakout_fires_mid_candle(self, config):
        """PRICE_BREAKOUT fires when price moves >1% from candle open."""
        tracker = CoinCandleTracker("ETH-USD", candle_duration_s=60)

        # Seed history
        base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        tracker.seed([{
            "open_time": _ts(base, -3600 * (55 - i)),
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
            "volume": 10.0, "tick_count": 50, "source": "historical",
        } for i in range(55)])

        t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

        # Feed flat warmup ticks (establish candle open at 100.0)
        for i in range(5):
            trigger, _ = tracker.on_tick(100.0, 1.0, _ts(t0, i + 6), config)
            # Should be None (still warming up or in cooldown)

        # Feed breakout tick at 1.5% above open
        trigger, candle = tracker.on_tick(101.5, 1.0, _ts(t0, 15), config)
        assert trigger == TriggerType.PRICE_BREAKOUT
        assert candle is not None
        assert candle["close"] == 101.5

    def test_volume_spike_fires(self, config):
        """VOLUME_SPIKE fires when tick volume >> rolling average."""
        tracker = CoinCandleTracker("BTC-USD", candle_duration_s=60)
        tracker.seed([{
            "open_time": datetime(2026, 1, 1, 11, 0, tzinfo=timezone.utc) + timedelta(hours=-i),
            "open": 50000, "high": 50100, "low": 49900, "close": 50000,
            "volume": 10.0, "tick_count": 50, "source": "historical",
        } for i in range(55)])

        t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

        # 20 normal-volume ticks to establish baseline
        for i in range(20):
            tracker.on_tick(50000.0, 1.0, _ts(t0, i + 6), config)

        # Big volume tick (4× average, threshold is 3×)
        trigger, candle = tracker.on_tick(50000.0, 4.0, _ts(t0, 30), config)
        assert trigger == TriggerType.VOLUME_SPIKE

    def test_momentum_burst_fires(self, config):
        """MOMENTUM_BURST fires on rapid directional move."""
        cfg = DynamicCandleConfig(
            candle_duration_s=60,
            min_candle_age_s=2,
            breakout_threshold=0.05,   # High threshold so breakout doesn't fire first
            volume_spike_mult=100.0,   # Disable volume spike
            momentum_pct=0.005,        # 0.5% in 5 ticks
            momentum_window_ticks=5,
            evaluation_cooldown_s=1,
            adaptive_thresholds=False,
            min_ticks_for_trigger=3,
        )
        tracker = CoinCandleTracker("SOL-USD", candle_duration_s=60)
        tracker.seed([{
            "open_time": datetime(2026, 1, 1, 11, tzinfo=timezone.utc) + timedelta(hours=-i),
            "open": 100, "high": 101, "low": 99, "close": 100,
            "volume": 10.0, "tick_count": 50, "source": "historical",
        } for i in range(55)])

        t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

        # Feed ticks with gradual directional move
        # Start at 100, move to 100.6 over 8 ticks (0.6% total in 5-tick window)
        prices = [100.0, 100.0, 100.0, 100.05, 100.10, 100.20, 100.35, 100.60]
        trigger_found = None
        for i, p in enumerate(prices):
            trigger, candle = tracker.on_tick(p, 1.0, _ts(t0, i + 3), cfg)
            if trigger == TriggerType.MOMENTUM_BURST:
                trigger_found = trigger
                break

        assert trigger_found == TriggerType.MOMENTUM_BURST

    def test_cooldown_prevents_duplicate_triggers(self, config):
        """After a trigger fires, same coin blocked for cooldown_s."""
        tracker = CoinCandleTracker("NEAR-USD", candle_duration_s=60)
        tracker.seed([{
            "open_time": datetime(2026, 1, 1, 11, tzinfo=timezone.utc) + timedelta(hours=-i),
            "open": 1.0, "high": 1.01, "low": 0.99, "close": 1.0,
            "volume": 10.0, "tick_count": 50, "source": "historical",
        } for i in range(55)])

        t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

        # Warmup ticks
        for i in range(5):
            tracker.on_tick(1.0, 1.0, _ts(t0, i + 6), config)

        # First breakout — should fire
        trigger1, _ = tracker.on_tick(1.015, 1.0, _ts(t0, 15), config)
        assert trigger1 == TriggerType.PRICE_BREAKOUT

        # Immediate re-trigger — should be blocked (within 2s cooldown)
        trigger2, _ = tracker.on_tick(1.02, 1.0, _ts(t0, 16), config)
        assert trigger2 is None

        # After cooldown expires (3s later)
        trigger3, _ = tracker.on_tick(1.025, 1.0, _ts(t0, 19), config)
        assert trigger3 == TriggerType.PRICE_BREAKOUT

    def test_add_pair_mid_session(self, mgr):
        """add_pair works mid-session."""
        mgr.add_pair("ETH-USD")
        assert "ETH-USD" in mgr._trackers

        # Add second pair mid-session
        mgr.add_pair("SOL-USD")
        assert "SOL-USD" in mgr._trackers

        # Feed ticks to both — no crash
        t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        mgr.on_tick("ETH-USD", 2000.0, 1999.0, 2001.0, 1.0, t0)
        mgr.on_tick("SOL-USD", 80.0, 79.9, 80.1, 1.0, t0)

        # Verify both have data
        assert mgr._trackers["ETH-USD"]._tick_count == 1
        assert mgr._trackers["SOL-USD"]._tick_count == 1

        # Remove pair
        mgr.remove_pair("SOL-USD")
        assert "SOL-USD" not in mgr._trackers

        # Tick for removed pair is silently ignored
        mgr.on_tick("SOL-USD", 80.0, 79.9, 80.1, 1.0, _ts(t0, 1))

    def test_adaptive_thresholds_scale(self):
        """Adaptive thresholds scale breakout_threshold with vol_estimator."""
        cfg = DynamicCandleConfig(
            candle_duration_s=60,
            min_candle_age_s=2,
            breakout_threshold=0.01,   # 1% base
            volume_spike_mult=100.0,   # disable
            momentum_pct=0.05,         # disable
            momentum_window_ticks=5,
            evaluation_cooldown_s=1,
            adaptive_thresholds=True,
            min_ticks_for_trigger=3,
        )

        # Mock vol_estimator that returns 2× default breakout
        mock_vol = MagicMock()
        mock_vol.is_ready.return_value = True
        mock_thresholds = MagicMock()
        mock_thresholds.breakout_pct = 0.014  # 2× the 0.007 default
        mock_vol.get_thresholds.return_value = mock_thresholds

        tracker = CoinCandleTracker("IRYS-USD", candle_duration_s=60)
        tracker.seed([{
            "open_time": datetime(2026, 1, 1, 11, tzinfo=timezone.utc) + timedelta(hours=-i),
            "open": 100, "high": 101, "low": 99, "close": 100,
            "volume": 10.0, "tick_count": 50, "source": "historical",
        } for i in range(55)])

        t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

        # Warmup ticks
        for i in range(5):
            tracker.on_tick(100.0, 1.0, _ts(t0, i + 3), cfg, vol_estimator=mock_vol)

        # 1.5% move — should NOT trigger (effective threshold = 0.01 × 2 = 0.02 = 2%)
        trigger, _ = tracker.on_tick(101.5, 1.0, _ts(t0, 12), cfg, vol_estimator=mock_vol)
        assert trigger is None

        # 2.5% move — SHOULD trigger (exceeds 2%)
        trigger, _ = tracker.on_tick(102.5, 1.0, _ts(t0, 15), cfg, vol_estimator=mock_vol)
        assert trigger == TriggerType.PRICE_BREAKOUT

    def test_seed_historical_candles(self, mgr):
        """seed_history loads candles from DataFrame."""
        # Create synthetic OHLCV DataFrame
        dates = pd.date_range("2026-01-01", periods=100, freq="1h", tz="UTC")
        df = pd.DataFrame({
            "open": 100.0, "high": 101.0, "low": 99.0,
            "close": 100.0, "volume": 10.0,
        }, index=dates)
        df.index.name = "open_time"

        mgr.seed_history("ETH-USD", df)

        assert mgr.candle_count("ETH-USD") == 100
        history = mgr.get_history_df("ETH-USD")
        assert len(history) == 100
        assert list(history.columns) == ["open", "high", "low", "close", "volume"]

    def test_history_dataframe_format(self, config):
        """History DataFrame has correct format: DatetimeIndex, OHLCV columns, sorted."""
        tracker = CoinCandleTracker("TEST-USD", candle_duration_s=60)

        # Seed with historical candles
        base = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
        candles = [{
            "open_time": _ts(base, i * 60),
            "open": 100.0 + i * 0.1,
            "high": 101.0 + i * 0.1,
            "low": 99.0 + i * 0.1,
            "close": 100.5 + i * 0.1,
            "volume": 10.0,
            "tick_count": 50,
            "source": "historical",
        } for i in range(55)]
        tracker.seed(candles)

        df = tracker.to_dataframe()
        assert list(df.columns) == ["open", "high", "low", "close", "volume"]
        assert isinstance(df.index, pd.DatetimeIndex)
        # Verify sorted ascending
        assert (df.index == df.index.sort_values()).all()
        # Verify no duplicates
        assert not df.index.duplicated().any()
        assert len(df) == 55

    def test_no_trigger_before_min_ticks(self, config):
        """Big move with insufficient ticks doesn't trigger."""
        cfg = DynamicCandleConfig(
            candle_duration_s=60,
            min_candle_age_s=0,         # No age requirement
            breakout_threshold=0.01,
            volume_spike_mult=100.0,    # disable
            momentum_pct=0.05,          # disable
            momentum_window_ticks=5,
            evaluation_cooldown_s=0,    # No cooldown
            adaptive_thresholds=False,
            min_ticks_for_trigger=10,   # Need 10 ticks
        )
        tracker = CoinCandleTracker("HYPE-USD", candle_duration_s=60)
        tracker.seed([{
            "open_time": datetime(2026, 1, 1, 11, tzinfo=timezone.utc) + timedelta(hours=-i),
            "open": 100, "high": 101, "low": 99, "close": 100,
            "volume": 10.0, "tick_count": 50, "source": "historical",
        } for i in range(55)])

        t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

        # Only 5 ticks — massive 5% move but should NOT trigger
        for i in range(5):
            trigger, _ = tracker.on_tick(100.0 + i * 1.2, 1.0, _ts(t0, i + 1), cfg)
            assert trigger is None, f"Triggered at tick {i+1} with only {i+1} ticks"

        # After 10 ticks total — now should be able to trigger
        for i in range(5, 10):
            tracker.on_tick(100.0, 1.0, _ts(t0, i + 1), cfg)

        # 11th tick with big move — should trigger now
        trigger, _ = tracker.on_tick(101.5, 1.0, _ts(t0, 12), cfg)
        assert trigger == TriggerType.PRICE_BREAKOUT
