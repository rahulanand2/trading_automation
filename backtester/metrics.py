"""
BacktestMetrics — computes comprehensive performance statistics from an equity curve
and trade log. All ratios annualised assuming 365-day crypto markets.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

RISK_FREE_RATE_ANNUAL = 0.045  # 4.5% UK gilt rate
TRADING_DAYS_PER_YEAR = 365    # Crypto trades 24/7


@dataclass
class BacktestMetrics:
    total_return_pct: float = 0.0
    annualised_return_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    max_drawdown_pct: float = 0.0
    max_drawdown_duration_days: float = 0.0
    win_rate_pct: float = 0.0
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    avg_win_loss_ratio: float = 0.0
    profit_factor: float = 0.0
    total_trades: int = 0
    avg_trade_duration_hours: float = 0.0
    best_month_pct: float = 0.0
    worst_month_pct: float = 0.0
    passed_thresholds: bool = False
    failed_metrics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def compute_metrics(
    equity_curve: pd.Series,
    trades_df: pd.DataFrame,
    min_sharpe: float = 1.0,
    min_win_rate: float = 0.45,
    max_drawdown: float = 0.20,
    min_trades: int = 200,
) -> BacktestMetrics:
    """
    Compute all performance metrics from equity curve and trade records.

    Args:
        equity_curve: Series of portfolio values indexed by datetime.
        trades_df:    DataFrame with columns [entry_time, exit_time, pnl, pnl_pct, side].
        min_sharpe:   Minimum Sharpe for live trading gate.
        min_win_rate: Minimum win rate for live trading gate.
        max_drawdown: Maximum allowed drawdown for live trading gate.
        min_trades:   Minimum trade count for statistical validity.
    """
    m = BacktestMetrics()

    if equity_curve.empty or len(equity_curve) < 2:
        return m

    returns = equity_curve.pct_change().dropna()
    m.total_return_pct = (equity_curve.iloc[-1] / equity_curve.iloc[0] - 1) * 100

    # Annualised return
    n_years = len(returns) / TRADING_DAYS_PER_YEAR
    if n_years > 0:
        m.annualised_return_pct = ((1 + m.total_return_pct / 100) ** (1 / n_years) - 1) * 100

    # Sharpe ratio
    rf_daily = (1 + RISK_FREE_RATE_ANNUAL) ** (1 / TRADING_DAYS_PER_YEAR) - 1
    excess_returns = returns - rf_daily
    if returns.std() > 0:
        m.sharpe_ratio = (excess_returns.mean() / returns.std()) * math.sqrt(TRADING_DAYS_PER_YEAR)

    # Sortino ratio (downside deviation only)
    downside = returns[returns < 0]
    if len(downside) > 0 and downside.std() > 0:
        m.sortino_ratio = (excess_returns.mean() / downside.std()) * math.sqrt(TRADING_DAYS_PER_YEAR)

    # Max drawdown
    rolling_max = equity_curve.cummax()
    drawdown = (equity_curve - rolling_max) / rolling_max
    m.max_drawdown_pct = abs(drawdown.min()) * 100

    # Drawdown duration
    in_drawdown = drawdown < 0
    if in_drawdown.any():
        # Find longest consecutive streak in drawdown
        streaks = (in_drawdown != in_drawdown.shift()).cumsum()
        dd_groups = in_drawdown.groupby(streaks)
        longest_dd = max(
            (len(g) for flag, g in dd_groups if flag), default=0
        )
        # Convert bars to days (assume hourly data as default)
        m.max_drawdown_duration_days = longest_dd / 24

    # Calmar ratio
    if m.max_drawdown_pct > 0:
        m.calmar_ratio = m.annualised_return_pct / m.max_drawdown_pct

    # Trade-level stats
    if not trades_df.empty and "pnl" in trades_df.columns:
        m.total_trades = len(trades_df)
        winners = trades_df[trades_df["pnl"] > 0]
        losers = trades_df[trades_df["pnl"] < 0]
        m.win_rate_pct = len(winners) / len(trades_df) * 100 if len(trades_df) > 0 else 0.0

        if "pnl_pct" in trades_df.columns:
            m.avg_win_pct = winners["pnl_pct"].mean() if not winners.empty else 0.0
            m.avg_loss_pct = losers["pnl_pct"].mean() if not losers.empty else 0.0

        if m.avg_loss_pct != 0:
            m.avg_win_loss_ratio = abs(m.avg_win_pct / m.avg_loss_pct)

        gross_profit = winners["pnl"].sum() if not winners.empty else 0.0
        gross_loss = abs(losers["pnl"].sum()) if not losers.empty else 0.0
        m.profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        if "entry_time" in trades_df.columns and "exit_time" in trades_df.columns:
            durations = (trades_df["exit_time"] - trades_df["entry_time"]).dt.total_seconds() / 3600
            m.avg_trade_duration_hours = durations.mean()

    # Monthly return stats
    if len(equity_curve) > 0:
        monthly = equity_curve.resample("ME").last().pct_change().dropna() * 100
        if not monthly.empty:
            m.best_month_pct = monthly.max()
            m.worst_month_pct = monthly.min()

    # Threshold checks
    failed = []
    if m.sharpe_ratio < min_sharpe:
        failed.append(f"sharpe={m.sharpe_ratio:.2f} < {min_sharpe}")
    if m.win_rate_pct / 100 < min_win_rate:
        failed.append(f"win_rate={m.win_rate_pct:.1f}% < {min_win_rate*100:.0f}%")
    if m.max_drawdown_pct / 100 > max_drawdown:
        failed.append(f"drawdown={m.max_drawdown_pct:.1f}% > {max_drawdown*100:.0f}%")
    if m.total_trades < min_trades:
        failed.append(f"trades={m.total_trades} < {min_trades} (insufficient sample)")

    m.failed_metrics = failed
    m.passed_thresholds = len(failed) == 0
    return m


def print_metrics(m: BacktestMetrics) -> None:
    """Render a formatted metrics summary table using rich."""
    console = Console()
    table = Table(title="Backtest Performance Summary", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="dim", width=30)
    table.add_column("Value", justify="right")

    rows = [
        ("Total Return", f"{m.total_return_pct:.2f}%"),
        ("Annualised Return", f"{m.annualised_return_pct:.2f}%"),
        ("Sharpe Ratio", f"{m.sharpe_ratio:.3f}"),
        ("Sortino Ratio", f"{m.sortino_ratio:.3f}"),
        ("Calmar Ratio", f"{m.calmar_ratio:.3f}"),
        ("Max Drawdown", f"{m.max_drawdown_pct:.2f}%"),
        ("Max Drawdown Duration", f"{m.max_drawdown_duration_days:.1f} days"),
        ("Win Rate", f"{m.win_rate_pct:.1f}%"),
        ("Avg Win", f"{m.avg_win_pct:.2f}%"),
        ("Avg Loss", f"{m.avg_loss_pct:.2f}%"),
        ("Win/Loss Ratio", f"{m.avg_win_loss_ratio:.2f}"),
        ("Profit Factor", f"{m.profit_factor:.2f}"),
        ("Total Trades", str(m.total_trades)),
        ("Avg Trade Duration", f"{m.avg_trade_duration_hours:.1f}h"),
        ("Best Month", f"{m.best_month_pct:.2f}%"),
        ("Worst Month", f"{m.worst_month_pct:.2f}%"),
    ]

    for name, value in rows:
        table.add_row(name, value)

    console.print(table)

    status = "[bold green]✅ PASSED[/bold green]" if m.passed_thresholds else "[bold red]⛔ FAILED[/bold red]"
    console.print(f"\nThreshold Check: {status}")
    if m.failed_metrics:
        for f in m.failed_metrics:
            console.print(f"  [red]✗ {f}[/red]")
