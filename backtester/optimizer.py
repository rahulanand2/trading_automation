"""
Walk-Forward Optimiser — anti-overfitting parameter search.

Process per window:
  1. In-Sample (IS) 70%: grid search across strategy.get_parameter_ranges()
  2. Out-of-Sample (OOS) 30%: test top-3 IS params, pick best OOS Sharpe
  3. Slide window forward 3 months, repeat
  4. Report OOS consistency and warn if OOS Sharpe < 0.5 × IS Sharpe (overfitting signal)
  5. Monte Carlo simulation: resample trades 1000× to get 95th-pct drawdown estimate
"""
from __future__ import annotations

import copy
import itertools
import logging
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from backtester.engine import BacktestEngine
from backtester.metrics import BacktestMetrics, compute_metrics
from config.settings import settings
from strategies.base_strategy import BaseStrategy

logger = logging.getLogger(__name__)

IS_RATIO = 0.70       # 70% in-sample
WINDOW_SLIDE_MONTHS = 3
MIN_WINDOW_BARS = 500  # Minimum bars needed for a meaningful IS window
MONTE_CARLO_RUNS = 1000
OVERFITTING_RATIO_THRESHOLD = 0.5  # OOS Sharpe must be >= 50% of IS Sharpe


@dataclass
class WalkForwardResult:
    strategy_name: str
    pair: str
    windows: list[dict] = field(default_factory=list)
    best_params: dict = field(default_factory=dict)
    oos_sharpe_mean: float = 0.0
    oos_profitable_pct: float = 0.0
    overfitting_detected: bool = False
    monte_carlo_95th_drawdown: float = 0.0
    passed: bool = False


class WalkForwardOptimiser:
    """
    Implements walk-forward optimisation to select robust strategy parameters.
    Avoids overfitting by always selecting on OOS performance, not IS performance.
    """

    def __init__(self, strategy: BaseStrategy, data: pd.DataFrame, pair: str = "BTC-USD") -> None:
        self.strategy = strategy
        self.data = data
        self.pair = pair

    def run(self) -> WalkForwardResult:
        result = WalkForwardResult(strategy_name=self.strategy.name, pair=self.pair)
        param_grid = self._build_param_grid()
        logger.info(
            f"Walk-forward optimisation: {self.strategy.name} | "
            f"{len(param_grid)} param combinations | {len(self.data)} bars"
        )

        windows = self._split_windows()
        if not windows:
            logger.warning("Not enough data for walk-forward windows.")
            return result

        all_oos_sharpes: list[float] = []
        all_oos_profitable: list[bool] = []
        all_is_sharpes: list[float] = []
        window_results: list[dict] = []

        for win_idx, (is_df, oos_df) in enumerate(windows):
            logger.info(f"  Window {win_idx+1}/{len(windows)}: IS={len(is_df)} bars, OOS={len(oos_df)} bars")

            # Grid search on IS data
            top_params = self._grid_search_is(param_grid, is_df, top_n=3)
            if not top_params:
                continue

            best_is_sharpe = top_params[0]["sharpe"]
            all_is_sharpes.append(best_is_sharpe)

            # Evaluate top IS params on OOS data
            best_oos_params, best_oos_sharpe = self._evaluate_oos(top_params, oos_df)
            all_oos_sharpes.append(best_oos_sharpe)
            all_oos_profitable.append(best_oos_sharpe > 0)

            overfitting = best_oos_sharpe < OVERFITTING_RATIO_THRESHOLD * best_is_sharpe
            window_results.append({
                "window": win_idx + 1,
                "is_bars": len(is_df),
                "oos_bars": len(oos_df),
                "best_is_sharpe": best_is_sharpe,
                "best_oos_sharpe": best_oos_sharpe,
                "best_params": best_oos_params,
                "overfitting_detected": overfitting,
            })

        result.windows = window_results

        if not window_results:
            return result

        # Select overall best params: window with highest OOS Sharpe
        best_window = max(window_results, key=lambda w: w["best_oos_sharpe"])
        result.best_params = best_window["best_params"]
        result.oos_sharpe_mean = float(np.mean(all_oos_sharpes))
        result.oos_profitable_pct = sum(all_oos_profitable) / len(all_oos_profitable) * 100

        # Overall overfitting check
        mean_is = float(np.mean(all_is_sharpes)) if all_is_sharpes else 0.0
        result.overfitting_detected = result.oos_sharpe_mean < OVERFITTING_RATIO_THRESHOLD * mean_is
        if result.overfitting_detected:
            logger.warning(
                f"⚠️  Overfitting detected: OOS Sharpe ({result.oos_sharpe_mean:.2f}) < "
                f"50% of IS Sharpe ({mean_is:.2f})"
            )

        # Monte Carlo simulation on full dataset with best params
        result.monte_carlo_95th_drawdown = self._monte_carlo(result.best_params)

        result.passed = (
            result.oos_sharpe_mean >= settings.min_sharpe_ratio
            and not result.overfitting_detected
            and result.oos_profitable_pct >= 50
        )
        return result

    def _split_windows(self) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
        """Split data into IS/OOS windows, sliding by WINDOW_SLIDE_MONTHS."""
        windows = []
        n = len(self.data)
        # Estimate bars per month
        if hasattr(self.data.index, "freq") and self.data.index.freq:
            bars_per_month = int(30 * 24 / max(1, pd.tseries.frequencies.to_offset(self.data.index.freq).nanos / 1e9 / 3600))
        else:
            # Fallback: estimate from index spacing
            diffs = self.data.index.to_series().diff().dropna()
            median_seconds = diffs.median().total_seconds()
            bars_per_month = int(30 * 24 * 3600 / max(1, median_seconds))

        slide = bars_per_month * WINDOW_SLIDE_MONTHS
        min_window = max(MIN_WINDOW_BARS, bars_per_month * 6)  # At least 6 months
        start = 0

        while start + min_window <= n:
            end = min(start + min_window, n)
            split = start + int((end - start) * IS_RATIO)
            is_df = self.data.iloc[start:split]
            oos_df = self.data.iloc[split:end]
            if len(is_df) > 100 and len(oos_df) > 50:
                windows.append((is_df, oos_df))
            start += slide
            if end == n:
                break

        return windows

    def _build_param_grid(self) -> list[dict]:
        """Create all combinations from strategy.get_parameter_ranges()."""
        ranges = self.strategy.get_parameter_ranges()
        keys = list(ranges.keys())
        values = list(ranges.values())
        return [dict(zip(keys, combo)) for combo in itertools.product(*values)]

    def _grid_search_is(self, param_grid: list[dict], is_df: pd.DataFrame, top_n: int = 3) -> list[dict]:
        """Evaluate all param combos on IS data, return top N by Sharpe."""
        results = []
        for params in param_grid:
            strategy_copy = copy.deepcopy(self.strategy)
            strategy_copy.set_parameters(params)
            try:
                engine = BacktestEngine(strategy_copy, is_df, pair=self.pair)
                bt_result = engine.run()
                results.append({"params": params, "sharpe": bt_result.metrics.sharpe_ratio})
            except Exception as e:
                logger.debug(f"Grid search param failed: {params} — {e}")
        results.sort(key=lambda x: x["sharpe"], reverse=True)
        return results[:top_n]

    def _evaluate_oos(self, top_params: list[dict], oos_df: pd.DataFrame) -> tuple[dict, float]:
        """Test top IS params on OOS data, return (best_params, best_oos_sharpe)."""
        best_sharpe = float("-inf")
        best_params: dict = top_params[0]["params"] if top_params else {}
        for entry in top_params:
            strategy_copy = copy.deepcopy(self.strategy)
            strategy_copy.set_parameters(entry["params"])
            try:
                engine = BacktestEngine(strategy_copy, oos_df, pair=self.pair)
                result = engine.run()
                if result.metrics.sharpe_ratio > best_sharpe:
                    best_sharpe = result.metrics.sharpe_ratio
                    best_params = entry["params"]
            except Exception as e:
                logger.debug(f"OOS eval failed: {e}")
        return best_params, best_sharpe

    def _monte_carlo(self, best_params: dict) -> float:
        """
        Resample 10% of trade outcomes randomly 1000 times.
        Returns 95th percentile max drawdown across simulations.
        """
        strategy_copy = copy.deepcopy(self.strategy)
        strategy_copy.set_parameters(best_params)
        engine = BacktestEngine(strategy_copy, self.data, pair=self.pair)
        result = engine.run()
        trades = result.trades

        if trades.empty:
            return 0.0

        pnls = trades["pnl"].tolist()
        n_shuffle = max(1, int(len(pnls) * 0.10))
        drawdowns = []

        for _ in range(MONTE_CARLO_RUNS):
            shuffled = pnls.copy()
            indices = random.sample(range(len(shuffled)), n_shuffle)
            random.shuffle(indices)
            for i, new_val in zip(indices, [shuffled[j] for j in sorted(indices, reverse=True)]):
                shuffled[i] = new_val
            equity = np.array([10_000.0] + list(np.cumsum(shuffled) + 10_000.0))
            rolling_max = np.maximum.accumulate(equity)
            dd = (equity - rolling_max) / rolling_max
            drawdowns.append(abs(dd.min()))

        return float(np.percentile(drawdowns, 95)) * 100
