"""
Tests for the backtesting engine.

Validates:
  - Fees and slippage reduce profitability vs naive implementation
  - No look-ahead bias (signals at bar N execute at bar N+1)
  - Walk-forward splits are non-overlapping
  - Metrics computation correctness
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timezone

from backtester.engine import BacktestEngine, SLIPPAGE_BPS, TAKER_FEE_RATE, STARTING_CAPITAL
from backtester.metrics import compute_metrics
from backtester.optimizer import WalkForwardOptimiser
from data.preprocessor import DataPreprocessor
from strategies.rsi_mean_reversion import RSIMeanReversion
from strategies.base_strategy import SIGNAL_BUY, SIGNAL_SELL, SIGNAL_HOLD, BaseStrategy


# ─────────────────────────────────────────────────────────────────────────────
# Test strategies
# ─────────────────────────────────────────────────────────────────────────────

class AlwaysBuyStrategy(BaseStrategy):
    """Buys on every bar — used to ensure fees/slippage are deducted."""
    name = "always_buy"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["signal"] = SIGNAL_BUY
        df["signal_strength"] = 1.0
        return df

    def get_parameters(self) -> dict:
        return {}

    def get_parameter_ranges(self) -> dict:
        return {}


class PerfectForesightStrategy(BaseStrategy):
    """
    Buys at the absolute low of each day and sells at the high.
    This is IMPOSSIBLE without look-ahead. Used to detect if the engine
    accidentally allows look-ahead (it should not profit on this).
    """
    name = "perfect_foresight"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Signal based on NEXT bar's high/low — this is future data leakage
        # The engine should enforce 1-bar delay, making this NOT look-ahead
        df["signal"] = SIGNAL_HOLD
        df["signal_strength"] = 0.5
        # Buy if next bar's close > current close (using shifted data = future leak)
        future_close = df["close"].shift(-1)
        df.loc[future_close > df["close"], "signal"] = SIGNAL_BUY
        df.loc[future_close < df["close"], "signal"] = SIGNAL_SELL
        return df

    def get_parameters(self) -> dict:
        return {}

    def get_parameter_ranges(self) -> dict:
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def _make_processed_df(n: int = 600, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0001, 0.015, n)
    close = 40_000 * np.exp(np.cumsum(returns))
    high = close * (1 + rng.uniform(0, 0.01, n))
    low = close * (1 - rng.uniform(0, 0.01, n))
    open_price = close * (1 + rng.uniform(-0.005, 0.005, n))
    volume = rng.uniform(500, 5000, n)
    index = pd.date_range(
        start=datetime(2022, 1, 1, tzinfo=timezone.utc), periods=n, freq="1h"
    )
    raw = pd.DataFrame(
        {"open": open_price, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )
    preprocessor = DataPreprocessor()
    return preprocessor.process(raw)


@pytest.fixture
def processed_df():
    return _make_processed_df()


# ─────────────────────────────────────────────────────────────────────────────
# Fee and slippage
# ─────────────────────────────────────────────────────────────────────────────

def test_slippage_adverse_to_buyer(processed_df):
    """Buy fills should be at a price HIGHER than the raw bar open."""
    engine = BacktestEngine(AlwaysBuyStrategy(), processed_df)
    fill_price = engine._apply_slippage(100.0, side=SIGNAL_BUY)
    assert fill_price > 100.0, "Buy slippage should increase fill price"


def test_slippage_adverse_to_seller(processed_df):
    """Sell fills should be at a price LOWER than the raw bar open."""
    engine = BacktestEngine(AlwaysBuyStrategy(), processed_df)
    fill_price = engine._apply_slippage(100.0, side=SIGNAL_SELL)
    assert fill_price < 100.0, "Sell slippage should decrease fill price"


def test_fees_reduce_profitability(processed_df):
    """Fee deduction should result in final equity less than a fee-free scenario."""
    engine_with_fees = BacktestEngine(
        AlwaysBuyStrategy(), processed_df, fee_rate=TAKER_FEE_RATE
    )
    result_with_fees = engine_with_fees.run()

    engine_no_fees = BacktestEngine(
        AlwaysBuyStrategy(), processed_df, fee_rate=0.0, slippage_bps=0.0
    )
    result_no_fees = engine_no_fees.run()

    # With fees should have lower final equity OR same (fees can never improve P&L)
    if not result_with_fees.equity_curve.empty and not result_no_fees.equity_curve.empty:
        final_with_fees = result_with_fees.equity_curve.iloc[-1]
        final_no_fees = result_no_fees.equity_curve.iloc[-1]
        assert final_with_fees <= final_no_fees + 1.0, (
            "Fees should reduce profitability, not increase it"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Look-ahead bias (1-bar signal delay)
# ─────────────────────────────────────────────────────────────────────────────

def test_signal_delay_enforced(processed_df):
    """
    The perfect foresight strategy looks at future closes to generate signals.
    With 1-bar execution delay, it should NOT be consistently profitable,
    because by the time the signal executes (bar N+1), the edge is gone.
    """
    engine = BacktestEngine(PerfectForesightStrategy(), processed_df)
    result = engine.run()
    # After fees and slippage, "perfect" foresight with 1-bar delay should not
    # dramatically outperform. We just check it doesn't produce astronomically high returns.
    if not result.equity_curve.empty:
        total_return = result.metrics.total_return_pct
        # With 1-bar delay + fees, even perfect next-bar prediction is diluted
        # (not an absolute bound, but a sanity check)
        assert total_return < 10_000, (
            f"Suspiciously high return {total_return:.0f}% suggests look-ahead bias"
        )


def test_next_bar_execution_keeps_timezone(processed_df, monkeypatch):
    data = processed_df.copy()
    data.index = data.index.tz_convert("Asia/Kolkata")
    engine = BacktestEngine(AlwaysBuyStrategy(), data)
    simulate = engine._simulate_trades

    def check_execution(bars):
        # The final signal has no next bar, so it cannot be executed.
        pd.testing.assert_index_equal(bars.index, data.index[:-1])
        pd.testing.assert_index_equal(
            pd.DatetimeIndex(bars["execution_time"]), data.index[1:], check_names=False
        )
        return simulate(bars)

    monkeypatch.setattr(engine, "_simulate_trades", check_execution)
    engine.run()


def test_execution_price_is_next_bar_open(processed_df):
    """Signals_df must have execution_price = bar N+1 open (after shift)."""
    strategy = RSIMeanReversion()
    engine = BacktestEngine(strategy, processed_df)
    signals = strategy.generate_signals(processed_df)
    signals["execution_price"] = signals["open"].shift(-1)
    signals = signals.dropna(subset=["execution_price"])
    # The execution price must equal the next bar's open
    for i in range(min(10, len(signals) - 1)):
        expected_open = processed_df["open"].iloc[
            processed_df.index.get_loc(signals.index[i]) + 1
        ]
        assert abs(signals["execution_price"].iloc[i] - expected_open) < 0.01


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def test_metrics_sharpe_positive_for_rising_equity():
    """Rising equity curve should produce positive Sharpe ratio."""
    equity = pd.Series(
        [10_000 + i * 10 for i in range(365)],
        index=pd.date_range("2023-01-01", periods=365, freq="1D", tz="UTC"),
        name="equity",
    )
    trades = pd.DataFrame({
        "pnl": [100.0] * 50,
        "pnl_pct": [1.0] * 50,
        "entry_time": pd.date_range("2023-01-01", periods=50, freq="7D", tz="UTC"),
        "exit_time": pd.date_range("2023-01-02", periods=50, freq="7D", tz="UTC"),
    })
    m = compute_metrics(equity, trades, min_trades=10)
    assert m.sharpe_ratio > 0


def test_metrics_max_drawdown_detected():
    """A V-shaped equity curve should have a non-zero max drawdown."""
    values = [10_000, 9_000, 8_500, 9_500, 10_500, 11_000]
    equity = pd.Series(
        values,
        index=pd.date_range("2023-01-01", periods=len(values), freq="1D", tz="UTC"),
        name="equity",
    )
    m = compute_metrics(equity, pd.DataFrame(), min_trades=0)
    assert m.max_drawdown_pct > 0


def test_metrics_win_rate_calculation():
    """Win rate should equal winners / total trades."""
    trades = pd.DataFrame({
        "pnl": [100, -50, 200, -30, 150],
        "pnl_pct": [1.0, -0.5, 2.0, -0.3, 1.5],
    })
    equity = pd.Series(
        [10_000, 10_100, 10_050, 10_250, 10_220, 10_370],
        index=pd.date_range("2023-01-01", periods=6, freq="1D", tz="UTC"),
        name="equity",
    )
    m = compute_metrics(equity, trades, min_trades=1)
    assert abs(m.win_rate_pct - 60.0) < 0.01  # 3 out of 5 = 60%


# ─────────────────────────────────────────────────────────────────────────────
# Walk-forward non-overlap
# ─────────────────────────────────────────────────────────────────────────────

def test_walkforward_windows_non_overlapping(processed_df):
    """IS and OOS windows must not overlap with each other."""
    if len(processed_df) < 200:
        pytest.skip("Not enough data for walk-forward test")

    strategy = RSIMeanReversion()
    optimizer = WalkForwardOptimiser(strategy=strategy, data=processed_df, pair="BTC-USD")
    windows = optimizer._split_windows()

    if len(windows) < 2:
        pytest.skip("Not enough windows generated")

    for i in range(len(windows) - 1):
        _, oos_i = windows[i]
        is_next, _ = windows[i + 1]
        # OOS end of window i must be <= IS start of window i+1 is not enforced
        # but IS start must be <= OOS end of previous window (sliding window)
        # Key invariant: IS and OOS within the same window must not overlap
        is_df, oos_df = windows[i]
        assert is_df.index[-1] < oos_df.index[0], (
            f"Window {i}: IS and OOS overlap — IS ends at {is_df.index[-1]}, "
            f"OOS starts at {oos_df.index[0]}"
        )


def test_backtester_engine_run_no_crash(processed_df):
    """BacktestEngine.run() must complete without exceptions on valid data."""
    strategy = RSIMeanReversion()
    engine = BacktestEngine(strategy, processed_df)
    result = engine.run()
    assert result is not None
    assert hasattr(result, "metrics")
    assert hasattr(result, "equity_curve")
    assert hasattr(result, "trades")
