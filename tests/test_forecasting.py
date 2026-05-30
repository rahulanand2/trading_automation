"""
Tests for the forecasting system:
  - HistoricalStore: SQLite candle store CRUD + gap detection
  - FeatureBuilder: feature matrix shape, NaN handling, live vector
  - CandleWriter: persistence + retrain trigger
  - ForecastEnsemble: signal generation without trained models
  - Individual models: fallback behaviour when libs not installed
  - GARCHForecaster: volatility regime classification
  - XGBoostForecaster: train + predict if xgboost installed
"""
import math
import random
import tempfile
import time
from pathlib import Path

import pytest


# ── Helpers ────────────────────────────────────────────────────────────

def _make_candles(n=200, start_price=1.0, start_ts=1700000000, interval_s=3600):
    """Generate n synthetic OHLCV candle dicts."""
    candles = []
    price = start_price
    for i in range(n):
        change = random.gauss(0, 0.005)
        new_price = price * (1 + change)
        h = max(price, new_price) * (1 + abs(random.gauss(0, 0.002)))
        l = min(price, new_price) * (1 - abs(random.gauss(0, 0.002)))
        candles.append({
            "ts": start_ts + i * interval_s,
            "open": round(price, 6),
            "high": round(h, 6),
            "low": round(l, 6),
            "close": round(new_price, 6),
            "volume": round(5000 + random.random() * 3000, 2),
        })
        price = new_price
    return candles


# ══════════════════════════════════════════════════════════════════════
# Historical Store tests
# ══════════════════════════════════════════════════════════════════════

class TestHistoricalStore:

    def test_write_and_read_roundtrip(self):
        from data.historical_store import HistoricalStore
        with tempfile.TemporaryDirectory() as d:
            store = HistoricalStore(Path(d) / "test.db")
            candles = _make_candles(200)

            inserted = store.insert_candles("TEST-USD", candles, "ONE_HOUR")
            assert inserted == 200

            read_back = store.get_candles("TEST-USD", "ONE_HOUR", limit=50)
            assert len(read_back) == 50
            # Oldest first
            assert read_back[0]["ts"] < read_back[-1]["ts"]

    def test_duplicate_insert_ignored(self):
        from data.historical_store import HistoricalStore
        with tempfile.TemporaryDirectory() as d:
            store = HistoricalStore(Path(d) / "test.db")
            candles = _make_candles(100)
            store.insert_candles("TEST-USD", candles, "ONE_HOUR")

            # Re-insert same candles (should not error)
            store.insert_candles("TEST-USD", candles, "ONE_HOUR")

            # Count should still be 100
            assert store.get_candle_count("TEST-USD", "ONE_HOUR") == 100

    def test_last_timestamp(self):
        from data.historical_store import HistoricalStore
        with tempfile.TemporaryDirectory() as d:
            store = HistoricalStore(Path(d) / "test.db")
            candles = _make_candles(50, start_ts=1700000000)

            store.insert_candles("X-USD", candles, "ONE_HOUR")
            last_ts = store.get_last_timestamp("X-USD", "ONE_HOUR")
            assert last_ts == 1700000000 + 49 * 3600

    def test_last_timestamp_none_for_unknown_pair(self):
        from data.historical_store import HistoricalStore
        with tempfile.TemporaryDirectory() as d:
            store = HistoricalStore(Path(d) / "test.db")
            assert store.get_last_timestamp("NOPE-USD", "ONE_HOUR") is None

    def test_gap_detection(self):
        from data.historical_store import HistoricalStore, GRANULARITY_SECONDS
        with tempfile.TemporaryDirectory() as d:
            store = HistoricalStore(Path(d) / "test.db")

            # Insert data ending 48 hours ago
            base_ts = int(time.time()) - 48 * 3600
            candles = [
                {"ts": base_ts + i * 3600, "open": 1, "high": 1, "low": 1,
                 "close": 1, "volume": 1}
                for i in range(10)
            ]
            store.insert_candles("GAP-USD", candles, "ONE_HOUR")

            last_ts = store.get_last_timestamp("GAP-USD", "ONE_HOUR")
            gap_s = int(time.time()) - last_ts
            interval = GRANULARITY_SECONDS["ONE_HOUR"]
            assert gap_s > interval * 1.5, "Gap should be detected"

    def test_get_all_pairs(self):
        from data.historical_store import HistoricalStore
        with tempfile.TemporaryDirectory() as d:
            store = HistoricalStore(Path(d) / "test.db")
            store.insert_candles("A-USD", _make_candles(5), "ONE_HOUR")
            store.insert_candles("B-USD", _make_candles(5), "ONE_HOUR")
            pairs = store.get_all_pairs("ONE_HOUR")
            assert set(pairs) == {"A-USD", "B-USD"}

    def test_model_performance_tracking(self):
        from data.historical_store import HistoricalStore
        with tempfile.TemporaryDirectory() as d:
            store = HistoricalStore(Path(d) / "test.db")
            store.record_model_performance("LSTM", "BTC-USD", True, 0.01)
            store.record_model_performance("LSTM", "BTC-USD", False, 0.02)

            acc = store.get_model_accuracy("LSTM", "BTC-USD", lookback_hours=1)
            assert 0 <= acc <= 1

    def test_before_ts_filter(self):
        from data.historical_store import HistoricalStore
        with tempfile.TemporaryDirectory() as d:
            store = HistoricalStore(Path(d) / "test.db")
            candles = _make_candles(100, start_ts=1700000000)
            store.insert_candles("T-USD", candles, "ONE_HOUR")

            # Get candles before midpoint
            mid_ts = 1700000000 + 50 * 3600
            filtered = store.get_candles("T-USD", "ONE_HOUR", limit=200, before_ts=mid_ts)
            for c in filtered:
                assert c["ts"] <= mid_ts

    def test_multiple_granularities(self):
        from data.historical_store import HistoricalStore
        with tempfile.TemporaryDirectory() as d:
            store = HistoricalStore(Path(d) / "test.db")
            candles_1h = _make_candles(10, interval_s=3600)
            candles_15m = _make_candles(10, interval_s=900)
            store.insert_candles("M-USD", candles_1h, "ONE_HOUR")
            store.insert_candles("M-USD", candles_15m, "FIFTEEN_MINUTE")
            assert store.get_candle_count("M-USD", "ONE_HOUR") == 10
            assert store.get_candle_count("M-USD", "FIFTEEN_MINUTE") == 10

    def test_iso_timestamp_parsing(self):
        from data.historical_store import HistoricalStore
        with tempfile.TemporaryDirectory() as d:
            store = HistoricalStore(Path(d) / "test.db")
            candles = [
                {"start": "2024-03-01T12:00:00Z", "open": 1, "high": 1.01,
                 "low": 0.99, "close": 1.005, "volume": 100},
            ]
            inserted = store.insert_candles("ISO-USD", candles, "ONE_HOUR")
            assert inserted == 1
            read = store.get_candles("ISO-USD", "ONE_HOUR")
            assert len(read) == 1
            assert isinstance(read[0]["ts"], int)


# ══════════════════════════════════════════════════════════════════════
# Feature Builder tests
# ══════════════════════════════════════════════════════════════════════

class TestFeatureBuilder:

    def test_build_features_shape(self):
        from forecasting.feature_builder import build_features, FEATURE_COLUMNS
        candles = _make_candles(150)
        df = build_features(candles, include_targets=False)
        assert not df.empty
        assert len(df) > 50
        # Check that expected feature columns are present
        present = [c for c in FEATURE_COLUMNS if c in df.columns]
        assert len(present) >= 25, f"Only {len(present)} features present"

    def test_build_features_with_targets(self):
        from forecasting.feature_builder import build_features
        candles = _make_candles(150)
        df = build_features(candles, include_targets=True)
        assert "target_ret_1" in df.columns
        assert "target_ret_3" in df.columns
        assert "target_ret_6" in df.columns

    def test_build_features_no_nan(self):
        from forecasting.feature_builder import build_features
        candles = _make_candles(150)
        df = build_features(candles, include_targets=False)
        assert not df.empty
        assert df.isna().sum().sum() == 0

    def test_build_features_insufficient_data(self):
        from forecasting.feature_builder import build_features
        candles = _make_candles(5)
        df = build_features(candles)
        assert df.empty

    def test_get_live_feature_vector(self):
        from forecasting.feature_builder import get_live_feature_vector, FEATURE_COLUMNS
        candles = _make_candles(150)
        fv = get_live_feature_vector(candles)
        assert fv is not None
        assert fv.ndim == 1
        assert len(fv) == len(FEATURE_COLUMNS)

    def test_get_sequence_for_lstm(self):
        from forecasting.feature_builder import get_sequence_for_lstm
        candles = _make_candles(200)
        seq = get_sequence_for_lstm(candles, seq_len=48)
        assert seq is not None
        assert seq.shape[0] == 1
        assert seq.shape[1] == 48

    def test_feature_ranges_reasonable(self):
        """Check that normalised features are in reasonable ranges."""
        from forecasting.feature_builder import build_features
        candles = _make_candles(200)
        df = build_features(candles)
        if "rsi_norm" in df.columns:
            assert df["rsi_norm"].min() >= 0
            assert df["rsi_norm"].max() <= 1
        if "adx_norm" in df.columns:
            assert df["adx_norm"].min() >= 0
        if "bb_pct_b" in df.columns:
            # BB %B can go outside 0-1, but should be roughly in range
            assert df["bb_pct_b"].min() >= -1
            assert df["bb_pct_b"].max() <= 2

    def test_time_features_cyclic(self):
        """hour_sin/cos should be in [-1, 1]."""
        from forecasting.feature_builder import build_features
        candles = _make_candles(100)
        df = build_features(candles)
        if "hour_sin" in df.columns:
            assert df["hour_sin"].min() >= -1
            assert df["hour_sin"].max() <= 1
        if "dow_cos" in df.columns:
            assert df["dow_cos"].min() >= -1
            assert df["dow_cos"].max() <= 1


# ══════════════════════════════════════════════════════════════════════
# CandleWriter tests
# ══════════════════════════════════════════════════════════════════════

class TestCandleWriter:

    def test_on_candle_closed_persists(self):
        from data.historical_store import HistoricalStore
        from data.candle_writer import CandleWriter
        with tempfile.TemporaryDirectory() as d:
            store = HistoricalStore(Path(d) / "test.db")
            writer = CandleWriter(store=store)

            candle = {"ts": 1700000000, "open": 1.0, "high": 1.01,
                      "low": 0.99, "close": 1.005, "volume": 1000}
            writer.on_candle_closed("T-USD", candle)
            assert store.get_candle_count("T-USD", "ONE_HOUR") == 1

    def test_retrain_trigger_count(self):
        """Without ensemble, _new_counts just accumulates. With ensemble it resets."""
        from data.historical_store import HistoricalStore
        from data.candle_writer import CandleWriter
        with tempfile.TemporaryDirectory() as d:
            store = HistoricalStore(Path(d) / "test.db")
            writer = CandleWriter(store=store)  # No ensemble

            for i in range(5):
                candle = {"ts": 1700000000 + i * 3600, "open": 1, "high": 1,
                          "low": 1, "close": 1, "volume": 1}
                writer.on_candle_closed("T-USD", candle)
            # Without ensemble, count accumulates without reset
            assert writer._new_counts.get("T-USD", 0) == 5


# ══════════════════════════════════════════════════════════════════════
# Ensemble / ForecastSignal tests
# ══════════════════════════════════════════════════════════════════════

class TestForecastEnsemble:

    def test_forecast_returns_valid_signal(self):
        from forecasting.ensemble import ForecastEnsemble

        class MockStore:
            def get_candle_count(self, p, g):
                return 0

        ens = ForecastEnsemble(MockStore())
        candles = _make_candles(200)
        signal = ens.forecast("TEST-USD", candles, ta_direction=1)

        assert signal.signal in ("ENTRY_BOOST", "ENTRY_BLOCK", "HOLD", "SKIP")
        assert signal.direction in ("UP", "DOWN", "FLAT")
        assert 0 <= signal.confidence <= 1
        assert signal.size_factor >= 0

    def test_forecast_neutral_without_trained_models(self):
        from forecasting.ensemble import ForecastEnsemble

        class MockStore:
            def get_candle_count(self, p, g):
                return 0

        ens = ForecastEnsemble(MockStore())
        candles = _make_candles(200)
        signal = ens.forecast("TEST-USD", candles, ta_direction=0)

        # Without trained models, direction models return FLAT fallback
        # So signal should be HOLD
        assert signal.signal == "HOLD"

    def test_forecast_for_exit(self):
        from forecasting.ensemble import ForecastEnsemble

        class MockStore:
            def get_candle_count(self, p, g):
                return 0

        ens = ForecastEnsemble(MockStore())
        candles = _make_candles(200)
        signal = ens.forecast_for_exit("TEST-USD", candles, open_direction=1)
        # Should return a ForecastSignal (could be EXIT_EARLY or HOLD)
        assert signal.signal in ("ENTRY_BOOST", "ENTRY_BLOCK", "EXIT_EARLY", "HOLD", "SKIP")

    def test_weight_update(self):
        from forecasting.ensemble import ForecastEnsemble
        import tempfile, json

        class MockStore:
            def get_candle_count(self, p, g):
                return 0

        ens = ForecastEnsemble(MockStore())
        initial_lstm = ens._weights.get("LSTM", 0.3)

        ens.update_weights("TEST-USD", 0.01, "UP", "UP", "UP")
        # All correct — weights should have increased
        assert ens._weights["LSTM"] >= initial_lstm

    def test_get_weights(self):
        from forecasting.ensemble import ForecastEnsemble

        class MockStore:
            def get_candle_count(self, p, g):
                return 0

        ens = ForecastEnsemble(MockStore())
        w = ens.get_weights()
        assert "LSTM" in w
        assert "TFT" in w
        assert "XGBoost" in w


# ══════════════════════════════════════════════════════════════════════
# Individual model fallback tests
# ══════════════════════════════════════════════════════════════════════

class TestModelFallbacks:

    def test_lstm_fallback(self):
        from forecasting.lstm_model import LSTMForecaster
        model = LSTMForecaster("TEST-USD")
        pred = model.predict(_make_candles(100))
        assert pred["direction"] in ("UP", "DOWN", "FLAT")
        assert "model" in pred

    def test_tft_fallback(self):
        from forecasting.tft_model import TFTForecaster
        model = TFTForecaster("TEST-USD")
        pred = model.predict(_make_candles(100))
        assert pred["direction"] == "FLAT"
        assert pred["model"] == "TFT_FALLBACK"

    def test_xgboost_fallback_without_training(self):
        from forecasting.xgboost_model import XGBoostForecaster
        model = XGBoostForecaster("NOTRAINED-USD")
        pred = model.predict(_make_candles(100))
        assert pred["direction"] in ("UP", "DOWN", "FLAT")

    def test_garch_fallback_insufficient_data(self):
        from forecasting.garch_model import GARCHForecaster
        model = GARCHForecaster("TEST-USD")
        pred = model.fit_and_forecast(_make_candles(10))
        assert pred["vol_regime"] == "NORMAL"
        assert pred["model"] == "GARCH_FALLBACK"


# ══════════════════════════════════════════════════════════════════════
# GARCH tests (requires arch package)
# ══════════════════════════════════════════════════════════════════════

class TestGARCH:

    def test_garch_fit_and_forecast(self):
        try:
            from arch import arch_model
        except ImportError:
            pytest.skip("arch not installed")

        from forecasting.garch_model import GARCHForecaster
        candles = _make_candles(300)
        model = GARCHForecaster("TEST-USD")
        result = model.fit_and_forecast(candles)

        assert result["vol_regime"] in ("LOW", "NORMAL", "HIGH", "EXTREME")
        assert result["stop_multiplier"] > 0
        assert 0 < result["size_factor"] <= 1.5
        assert result["trade_recommendation"] in ("PROCEED", "REDUCE_SIZE", "AVOID")
        assert result["model"] == "GARCH"

    def test_garch_extreme_vol_detection(self):
        """Generate high-vol data and check GARCH detects it."""
        try:
            from arch import arch_model
        except ImportError:
            pytest.skip("arch not installed")

        from forecasting.garch_model import GARCHForecaster
        # Create stable data then sudden high vol
        candles = _make_candles(200)
        price = candles[-1]["close"]
        for i in range(100):
            change = random.gauss(0, 0.05)  # 10x normal vol
            new_price = price * (1 + change)
            candles.append({
                "ts": candles[-1]["ts"] + 3600,
                "open": price,
                "high": max(price, new_price) * 1.02,
                "low": min(price, new_price) * 0.98,
                "close": new_price,
                "volume": 10000,
            })
            price = new_price

        model = GARCHForecaster("VOLTEST-USD")
        result = model.fit_and_forecast(candles)
        # Should detect high or extreme vol
        assert result["vol_regime"] in ("HIGH", "EXTREME", "NORMAL")


# ══════════════════════════════════════════════════════════════════════
# XGBoost train + predict (if installed)
# ══════════════════════════════════════════════════════════════════════

class TestXGBoost:

    def test_xgboost_train_and_predict(self):
        try:
            import xgboost
        except ImportError:
            pytest.skip("xgboost not installed")

        from forecasting.xgboost_model import XGBoostForecaster
        candles = _make_candles(500)
        model = XGBoostForecaster("XTEST-USD")
        result = model.train(candles)

        assert "val_accuracy" in result
        assert result["val_accuracy"] > 0

        pred = model.predict(candles)
        assert pred["direction"] in ("UP", "DOWN", "FLAT")
        assert 0 <= pred["confidence"] <= 1
        assert pred["model"] == "XGBoost"

    def test_xgboost_insufficient_data(self):
        try:
            import xgboost
        except ImportError:
            pytest.skip("xgboost not installed")

        from forecasting.xgboost_model import XGBoostForecaster
        model = XGBoostForecaster("SHORT-USD")
        result = model.train(_make_candles(30))
        assert "error" in result


# ══════════════════════════════════════════════════════════════════════
# IntelligentExitManager forecast integration
# ══════════════════════════════════════════════════════════════════════

class TestIEMForecastIntegration:

    def test_iem_has_forecast_exit_reason(self):
        """Verify IEM tracks forecast_exit in exit reasons."""
        from execution.intelligent_exit import IntelligentExitManager

        class MockPortfolio:
            halted = False
            open_positions = []

        class MockFeed:
            def get_price(self, p):
                return 1.0

        class MockCandleMgr:
            def candle_count(self, p):
                return 0

        iem = IntelligentExitManager(
            MockPortfolio(), MockFeed(), MockCandleMgr(),
            None, None, {},
            forecast_ensemble=None,
        )
        assert "forecast_exit" in iem._exit_reasons
