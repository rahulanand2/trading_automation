"""
BacktestEngine — vectorised backtesting with fee/slippage simulation and no look-ahead bias.

Key design decisions:
  - Signals at bar N execute at bar N+1 OPEN (1-bar signal delay, prevents look-ahead)
  - Slippage: 5 basis points adverse price movement applied to every fill
  - Fees: Coinbase taker rate (0.6%) applied to each trade's notional value
  - Position limits enforced from config
  - Starting capital: £10,000 simulated portfolio
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from backtester.metrics import BacktestMetrics, compute_metrics
from config.settings import Settings, settings
from strategies.base_strategy import SIGNAL_BUY, SIGNAL_HOLD, SIGNAL_SELL, BaseStrategy

logger = logging.getLogger(__name__)

SLIPPAGE_BPS = 5          # 5 basis points = 0.05%
TAKER_FEE_RATE = 0.006    # 0.6% Coinbase basic tier
MAKER_FEE_RATE = 0.004    # 0.4%
STARTING_CAPITAL = 10_000.0


@dataclass
class BacktestResult:
    strategy_name: str
    pair: str
    metrics: BacktestMetrics
    equity_curve: pd.Series
    trades: pd.DataFrame
    signals_df: pd.DataFrame


class BacktestEngine:
    """
    Vectorised backtester. Applies signals to historical data and simulates
    a realistic equity curve accounting for fees, slippage, and position limits.
    """

    def __init__(
        self,
        strategy: BaseStrategy,
        data: pd.DataFrame,
        pair: str = "BTC-USD",
        starting_capital: float = STARTING_CAPITAL,
        slippage_bps: float = SLIPPAGE_BPS,
        fee_rate: float = TAKER_FEE_RATE,
        cfg: Settings = settings,
    ) -> None:
        self.strategy = strategy
        self.data = data.copy()
        self.pair = pair
        self.starting_capital = starting_capital
        self.slippage_bps = slippage_bps
        self.fee_rate = fee_rate
        self.cfg = cfg

    def run(self) -> BacktestResult:
        logger.info(f"Running backtest: {self.strategy.name} on {self.pair} ({len(self.data)} bars)")

        # Generate signals — NO look-ahead: signals computed from df up to bar N
        signals_df = self.strategy.generate_signals(self.data)

        # Shift signals by 1 bar: signal at bar N executes at bar N+1 open
        signals_df["execution_price"] = signals_df["open"].shift(-1)
        signals_df["execution_time"] = signals_df.index.to_series().shift(-1).values
        signals_df = signals_df.dropna(subset=["execution_price"])

        trades_df = self._simulate_trades(signals_df)
        equity_curve = self._calculate_equity_curve(trades_df)

        metrics = compute_metrics(
            equity_curve=equity_curve,
            trades_df=trades_df,
            min_sharpe=self.cfg.min_sharpe_ratio,
            min_win_rate=self.cfg.min_win_rate,
            max_drawdown=self.cfg.max_acceptable_drawdown,
            min_trades=self.cfg.min_trades_required,
        )

        logger.info(
            f"Backtest complete: {metrics.total_trades} trades, "
            f"Sharpe={metrics.sharpe_ratio:.2f}, "
            f"WinRate={metrics.win_rate_pct:.1f}%, "
            f"Passed={metrics.passed_thresholds}"
        )

        return BacktestResult(
            strategy_name=self.strategy.name,
            pair=self.pair,
            metrics=metrics,
            equity_curve=equity_curve,
            trades=trades_df,
            signals_df=signals_df,
        )

    def _simulate_trades(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step through signals sequentially to respect position limits.
        Returns DataFrame of completed trades.
        """
        trades = []
        portfolio_value = self.starting_capital
        open_position: Optional[dict] = None  # Simplified: single-position model per pair

        for i, (idx, row) in enumerate(df.iterrows()):
            signal = int(row.get("signal", SIGNAL_HOLD))
            strength = float(row.get("signal_strength", 0.5))
            exec_price = float(row["execution_price"])

            # Check stop-loss / take-profit on open position
            if open_position is not None:
                sl_hit, tp_hit = self._check_sl_tp(open_position, row)
                if sl_hit or tp_hit:
                    close_price = exec_price
                    trade = self._close_position(open_position, close_price, idx, "sl_tp")
                    portfolio_value += trade["pnl"]
                    trades.append(trade)
                    open_position = None

            # Open new position on signal (only if not currently in a position)
            if open_position is None and signal != SIGNAL_HOLD:
                size = self._calculate_position_size(portfolio_value, row, strength)
                if size > 0:
                    fill_price = self._apply_slippage(exec_price, signal)
                    fee = self._apply_fees(size * fill_price)
                    portfolio_value -= fee
                    open_position = {
                        "side": signal,
                        "entry_price": fill_price,
                        "size": size,
                        "entry_time": idx,
                        "entry_fee": fee,
                        "stop_loss": fill_price * (1 - self.cfg.stop_loss_percent * signal),
                        "take_profit": fill_price * (1 + self.cfg.take_profit_percent * signal),
                    }

            # Close position on opposing signal
            elif open_position is not None and signal == -open_position["side"]:
                trade = self._close_position(open_position, exec_price, idx, "signal")
                portfolio_value += trade["pnl"]
                trades.append(trade)
                open_position = None

        # Close any open position at end of data
        if open_position is not None:
            last_price = float(df["execution_price"].iloc[-1])
            trade = self._close_position(open_position, last_price, df.index[-1], "end_of_data")
            portfolio_value += trade["pnl"]
            trades.append(trade)

        if not trades:
            return pd.DataFrame(columns=["entry_time", "exit_time", "side", "entry_price",
                                          "exit_price", "size", "pnl", "pnl_pct", "exit_reason"])
        return pd.DataFrame(trades)

    def _close_position(self, position: dict, close_price: float, exit_time, reason: str) -> dict:
        fill_price = self._apply_slippage(close_price, -position["side"])
        fee = self._apply_fees(position["size"] * fill_price)
        gross_pnl = position["side"] * (fill_price - position["entry_price"]) * position["size"]
        net_pnl = gross_pnl - fee - position["entry_fee"]
        pnl_pct = net_pnl / (position["entry_price"] * position["size"]) * 100
        return {
            "entry_time": position["entry_time"],
            "exit_time": exit_time,
            "side": position["side"],
            "entry_price": position["entry_price"],
            "exit_price": fill_price,
            "size": position["size"],
            "pnl": net_pnl,
            "pnl_pct": pnl_pct,
            "exit_reason": reason,
        }

    def _calculate_position_size(self, portfolio_value: float, row: pd.Series, strength: float) -> float:
        """ATR-based position sizing, capped at max position size."""
        atr = row.get("atr_14", 0)
        if atr <= 0:
            return 0.0
        risk_amount = portfolio_value * self.cfg.max_portfolio_risk_per_trade
        atr_multiplier = 1.5
        raw_size = risk_amount / (atr * atr_multiplier)
        # Scale by signal strength (0.5–1.0 range to avoid tiny positions)
        strength_scaled = max(0.5, strength)
        size = raw_size * strength_scaled
        # Cap at max position size
        max_size = (portfolio_value * self.cfg.max_position_size_percent) / row.get("close", 1.0)
        return min(size, max_size)

    def _check_sl_tp(self, position: dict, row: pd.Series) -> tuple[bool, bool]:
        """Check if stop-loss or take-profit was hit on this bar's low/high."""
        side = position["side"]
        if side == SIGNAL_BUY:
            sl_hit = row["low"] <= position["stop_loss"]
            tp_hit = row["high"] >= position["take_profit"]
        else:
            sl_hit = row["high"] >= position["stop_loss"]
            tp_hit = row["low"] <= position["take_profit"]
        return sl_hit, tp_hit

    def _apply_slippage(self, price: float, side: int) -> float:
        """Apply adverse slippage: buys fill higher, sells fill lower."""
        slippage_factor = 1 + (side * self.slippage_bps / 10_000)
        return price * slippage_factor

    def _apply_fees(self, notional: float) -> float:
        return notional * self.fee_rate

    def _calculate_equity_curve(self, trades_df: pd.DataFrame) -> pd.Series:
        """Reconstruct portfolio value over time from trade P&L."""
        if trades_df.empty:
            return pd.Series([self.starting_capital], name="equity")

        equity = self.starting_capital
        equity_points = [(trades_df["entry_time"].min(), equity)]
        for _, trade in trades_df.sort_values("exit_time").iterrows():
            equity += trade["pnl"]
            equity_points.append((trade["exit_time"], equity))

        idx, vals = zip(*equity_points)
        return pd.Series(vals, index=pd.DatetimeIndex(idx), name="equity")
