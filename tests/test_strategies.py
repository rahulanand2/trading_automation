"""
Tests for all 5 strategy implementations.

Key invariants tested:
  - Signals are in {-1, 0, 1}
  - signal_strength is in [0.0, 1.0]
  - No look-ahead bias (signals at bar N don't use bar N+1 close)
  - Strategies handle edge cases without crashing
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timezone, timedelta

from strategies.rsi_mean_reversion import RSIMeanReversion
from strategies.bollinger_breakout import BollingerBreakout
from strategies.macd_trend_follow import MACDTrendFollow
from strategies.grid_dca import GridDCA
from strategies.multi_strategy import MultiStrategy
from data.preprocessor import DataPreprocessor


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def _make_ohlcv(n: int = 800, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic OHLCV data with realistic price movement."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0002, 0.02, n)
    close = 30_000 * np.exp(np.cumsum(returns))
    noise = rng.uniform(-0.005, 0.005, n)
    high = close * (1 + abs(noise))
    low = close * (1 - abs(noise))
    open_price = close * (1 + rng.uniform(-0.003, 0.003, n))
    volume = rng.uniform(100, 10_000, n)

    index = pd.date_range(
        start=datetime(2023, 1, 1, tzinfo=timezone.utc),
        periods=n,
        freq="1h",
    )
    return pd.DataFrame(
        {"open": open_price, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


def _make_flat_ohlcv(n: int = 400) -> pd.DataFrame:
    """All bars at same price — extreme edge case."""
    index = pd.date_range(
        start=datetime(2023, 1, 1, tzinfo=timezone.utc), periods=n, freq="1h"
    )
    price = 30_000.0
    return pd.DataFrame(
        {"open": price, "high": price, "low": price, "close": price, "volume": 1000.0},
        index=index,
    )


@pytest.fixture
def processed_df():
    raw = _make_ohlcv(800)
    preprocessor = DataPreprocessor()
    return preprocessor.process(raw)


@pytest.fixture
def flat_df():
    raw = _make_flat_ohlcv(500)
    preprocessor = DataPreprocessor()
    return preprocessor.process(raw)


STRATEGIES = [RSIMeanReversion, BollingerBreakout, MACDTrendFollow, GridDCA, MultiStrategy]


# ─────────────────────────────────────────────────────────────────────────────
# Signal validity
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("StratClass", STRATEGIES)
def test_signals_in_valid_range(processed_df, StratClass):
    """Signals must be exactly -1, 0, or 1."""
    strategy = StratClass()
    result = strategy.generate_signals(processed_df)
    assert "signal" in result.columns, "generate_signals() must add 'signal' column"
    assert "signal_strength" in result.columns, "generate_signals() must add 'signal_strength' column"
    assert set(result["signal"].unique()).issubset({-1, 0, 1}), (
        f"{StratClass.__name__}: signal contains values outside {{-1, 0, 1}}"
    )


@pytest.mark.parametrize("StratClass", STRATEGIES)
def test_signal_strength_in_range(processed_df, StratClass):
    """signal_strength must be in [0.0, 1.0]."""
    strategy = StratClass()
    result = strategy.generate_signals(processed_df)
    strengths = result["signal_strength"]
    assert (strengths >= 0.0).all(), f"{StratClass.__name__}: signal_strength has negative values"
    assert (strengths <= 1.0).all(), f"{StratClass.__name__}: signal_strength exceeds 1.0"


@pytest.mark.parametrize("StratClass", STRATEGIES)
def test_no_nans_in_signals(processed_df, StratClass):
    """Signal columns must not contain NaN after preprocessing."""
    strategy = StratClass()
    result = strategy.generate_signals(processed_df)
    assert not result["signal"].isna().any(), f"{StratClass.__name__}: NaN in signal column"
    assert not result["signal_strength"].isna().any(), f"{StratClass.__name__}: NaN in signal_strength"


# ─────────────────────────────────────────────────────────────────────────────
# No look-ahead bias
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("StratClass", STRATEGIES)
def test_no_lookahead_bias(processed_df, StratClass):
    """
    Signals at bar N must not correlate with bar N+1's close price
    more than they do with bar N's close price.

    Test method: generate signals on full dataset, then regenerate on a truncated
    dataset (remove last 10 bars) and check that the signal on the last common bar
    is identical. If the strategy is leaking, the signal would differ.
    """
    strategy = StratClass()
    full_result = strategy.generate_signals(processed_df)

    # Truncate by 10 bars and regenerate
    truncated = processed_df.iloc[:-10].copy()
    strategy2 = StratClass()
    trunc_result = strategy2.generate_signals(truncated)

    # Last signal in truncated result should match the same bar in full result
    last_common_idx = trunc_result.index[-1]
    full_signal_at_common = full_result.loc[last_common_idx, "signal"]
    trunc_signal_at_last = trunc_result.iloc[-1]["signal"]

    assert full_signal_at_common == trunc_signal_at_last, (
        f"{StratClass.__name__}: Look-ahead bias detected! "
        f"Signal at bar changes when future data is removed. "
        f"Full: {full_signal_at_common}, Truncated: {trunc_signal_at_last}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Edge cases
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("StratClass", STRATEGIES)
def test_flat_price_no_crash(flat_df, StratClass):
    """Strategies must not crash on flat (zero-volatility) price data."""
    if flat_df.empty:
        pytest.skip("Not enough flat data after preprocessing")
    strategy = StratClass()
    result = strategy.generate_signals(flat_df)
    assert "signal" in result.columns


@pytest.mark.parametrize("StratClass", STRATEGIES)
def test_empty_dataframe_no_crash(StratClass):
    """Strategies must handle empty DataFrames gracefully."""
    strategy = StratClass()
    empty_df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    result = strategy.generate_signals(empty_df)
    # Should return DataFrame with signal column (even if empty)
    assert isinstance(result, pd.DataFrame)


@pytest.mark.parametrize("StratClass", STRATEGIES)
def test_get_parameters_returns_dict(StratClass):
    strategy = StratClass()
    params = strategy.get_parameters()
    assert isinstance(params, dict)
    assert len(params) > 0


@pytest.mark.parametrize("StratClass", STRATEGIES)
def test_get_parameter_ranges_returns_dict_of_lists(StratClass):
    strategy = StratClass()
    ranges = strategy.get_parameter_ranges()
    assert isinstance(ranges, dict)
    for key, values in ranges.items():
        assert isinstance(values, list), f"Range for '{key}' must be a list"
        assert len(values) >= 2, f"Range for '{key}' must have at least 2 options"


@pytest.mark.parametrize("StratClass", STRATEGIES)
def test_set_parameters_applies_changes(StratClass):
    strategy = StratClass()
    original_params = strategy.get_parameters()
    # Set first param to a different value from ranges
    first_key = list(strategy.get_parameter_ranges().keys())[0]
    first_values = strategy.get_parameter_ranges()[first_key]
    new_value = first_values[-1]  # Use last value in range
    strategy.set_parameters({first_key: new_value})
    assert getattr(strategy, first_key) == new_value
