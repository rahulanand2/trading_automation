"""
Extended metrics for v2 self-improving system.

Adds: bootstrap confidence intervals, information ratio, EV per trade,
edge decay analysis, regime-level breakdown, and composite scoring.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

RISK_FREE_RATE_ANNUAL = 0.045
TRADING_HOURS_PER_YEAR = 8760  # 365 * 24


@dataclass
class ExtendedMetrics:
    # Core metrics
    total_return_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    max_drawdown_pct: float = 0.0
    win_rate_pct: float = 0.0
    profit_factor: float = 0.0
    total_trades: int = 0
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    avg_trade_duration_hours: float = 0.0

    # v2 additions
    ev_per_trade: float = 0.0
    information_ratio: float = 0.0
    benchmark_return_pct: float = 0.0

    # Bootstrap 95% CI
    sharpe_ci_low: float = 0.0
    sharpe_ci_high: float = 0.0
    wr_ci_low: float = 0.0
    wr_ci_high: float = 0.0

    # Edge decay
    edge_decay_slope_per_month: float = 0.0
    recent_3m_sharpe: float = 0.0
    older_sharpe: float = 0.0

    # OOS consistency (from walk-forward)
    oos_consistency_pct: float = 0.0
    oos_sharpe_mean: float = 0.0

    # Regime breakdown
    regime_sharpes: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "regime_sharpes"}
        d["regime_sharpes"] = dict(self.regime_sharpes)
        return d


def compute_extended_metrics(
    equity_curve: pd.Series,
    trades_df: pd.DataFrame,
    benchmark_prices: pd.Series | None = None,
    regime_series: pd.Series | None = None,
    n_bootstrap: int = 2000,
) -> ExtendedMetrics:
    m = ExtendedMetrics()

    if equity_curve.empty or len(equity_curve) < 2:
        return m

    returns = equity_curve.pct_change().dropna()
    m.total_return_pct = (equity_curve.iloc[-1] / equity_curve.iloc[0] - 1) * 100

    # Sharpe
    rf_per_bar = (1 + RISK_FREE_RATE_ANNUAL) ** (1 / TRADING_HOURS_PER_YEAR) - 1
    excess = returns - rf_per_bar
    if returns.std() > 0:
        m.sharpe_ratio = excess.mean() / returns.std() * math.sqrt(TRADING_HOURS_PER_YEAR)

    # Sortino
    downside = returns[returns < 0]
    if len(downside) > 0 and downside.std() > 0:
        m.sortino_ratio = excess.mean() / downside.std() * math.sqrt(TRADING_HOURS_PER_YEAR)

    # Max drawdown
    rolling_max = equity_curve.cummax()
    dd = (equity_curve - rolling_max) / rolling_max
    m.max_drawdown_pct = abs(dd.min()) * 100

    # Calmar
    n_years = len(returns) / TRADING_HOURS_PER_YEAR
    ann_ret = ((1 + m.total_return_pct / 100) ** (1 / max(n_years, 0.01)) - 1) * 100
    if m.max_drawdown_pct > 0:
        m.calmar_ratio = ann_ret / m.max_drawdown_pct

    # Trade-level
    if not trades_df.empty and "pnl" in trades_df.columns:
        m.total_trades = len(trades_df)
        winners = trades_df[trades_df["pnl"] > 0]
        losers = trades_df[trades_df["pnl"] < 0]
        m.win_rate_pct = len(winners) / len(trades_df) * 100

        if "pnl_pct" in trades_df.columns:
            m.avg_win_pct = winners["pnl_pct"].mean() if not winners.empty else 0.0
            m.avg_loss_pct = losers["pnl_pct"].mean() if not losers.empty else 0.0

        gross_profit = winners["pnl"].sum() if not winners.empty else 0.0
        gross_loss = abs(losers["pnl"].sum()) if not losers.empty else 0.0
        m.profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        # EV per trade
        m.ev_per_trade = trades_df["pnl"].mean()

        if "entry_time" in trades_df.columns and "exit_time" in trades_df.columns:
            durations = (trades_df["exit_time"] - trades_df["entry_time"]).dt.total_seconds() / 3600
            m.avg_trade_duration_hours = durations.mean()

        # Bootstrap CI for Sharpe and win rate
        if m.total_trades >= 10:
            pnls = trades_df["pnl"].values
            rng = np.random.default_rng(42)
            boot_sharpes = []
            boot_wrs = []
            for _ in range(n_bootstrap):
                sample = rng.choice(pnls, size=len(pnls), replace=True)
                wr = (sample > 0).mean() * 100
                boot_wrs.append(wr)
                if sample.std() > 0:
                    boot_sharpes.append(sample.mean() / sample.std() * math.sqrt(365))
            if boot_sharpes:
                m.sharpe_ci_low = float(np.percentile(boot_sharpes, 2.5))
                m.sharpe_ci_high = float(np.percentile(boot_sharpes, 97.5))
            if boot_wrs:
                m.wr_ci_low = float(np.percentile(boot_wrs, 2.5))
                m.wr_ci_high = float(np.percentile(boot_wrs, 97.5))

    # Information Ratio vs benchmark
    if benchmark_prices is not None and len(benchmark_prices) > 1:
        bench_aligned = benchmark_prices.reindex(equity_curve.index, method="ffill")
        bench_ret = bench_aligned.pct_change().dropna()
        strat_ret = returns.reindex(bench_ret.index).dropna()
        bench_ret = bench_ret.reindex(strat_ret.index)
        m.benchmark_return_pct = (bench_aligned.iloc[-1] / bench_aligned.iloc[0] - 1) * 100

        active = strat_ret - bench_ret
        if active.std() > 0 and len(active) > 10:
            m.information_ratio = active.mean() / active.std() * math.sqrt(TRADING_HOURS_PER_YEAR)

    # Edge decay: rolling 3-month Sharpe trend
    if len(returns) > 720 * 3:  # need at least 3 quarters
        window = 720  # ~30 days of hourly bars
        step = 720
        rolling_sharpes = []
        for start in range(0, len(returns) - window, step):
            chunk = returns.iloc[start : start + window]
            if chunk.std() > 0:
                s = (chunk.mean() - rf_per_bar) / chunk.std() * math.sqrt(TRADING_HOURS_PER_YEAR)
                rolling_sharpes.append(s)

        if len(rolling_sharpes) >= 3:
            x = np.arange(len(rolling_sharpes))
            coeffs = np.polyfit(x, rolling_sharpes, 1)
            m.edge_decay_slope_per_month = float(coeffs[0])
            m.recent_3m_sharpe = float(np.mean(rolling_sharpes[-3:]))
            m.older_sharpe = float(np.mean(rolling_sharpes[:-3])) if len(rolling_sharpes) > 3 else 0.0

    # Regime breakdown
    if regime_series is not None and not trades_df.empty:
        if "entry_time" in trades_df.columns:
            for regime_name in regime_series.unique():
                regime_mask = regime_series == regime_name
                regime_times = regime_series[regime_mask].index
                regime_trades = trades_df[
                    trades_df["entry_time"].isin(regime_times)
                    | trades_df["entry_time"].apply(
                        lambda t: regime_series.asof(t) == regime_name
                        if t in regime_series.index or len(regime_series) > 0
                        else False
                    )
                ]
                if len(regime_trades) > 0:
                    wr = (regime_trades["pnl"] > 0).mean() * 100
                    ev = regime_trades["pnl"].mean()
                    m.regime_sharpes[regime_name] = {
                        "trades": len(regime_trades),
                        "win_rate": round(wr, 1),
                        "ev_per_trade": round(ev, 2),
                    }

    return m
