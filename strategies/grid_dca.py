"""
Strategy 4: Grid DCA (Dollar-Cost Averaging Grid)

Generates buy signals at each lower grid level and sell signals at each upper level
around an anchor price. The grid is re-anchored when price exits the defined range.

Trend filter: strategy is disabled when EMA(20) slope exceeds threshold
(grid only works in ranging/sideways markets).

Signal columns mark grid level crossings, not individual bars.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from strategies.base_strategy import SIGNAL_BUY, SIGNAL_HOLD, SIGNAL_SELL, BaseStrategy

logger = logging.getLogger(__name__)


class GridDCA(BaseStrategy):
    name = "grid_dca"

    def __init__(
        self,
        grid_levels: int = 5,
        grid_spacing_percent: float = 0.01,  # 1% between grid levels
        reanchor_threshold: float = 0.05,    # Re-anchor when price moves 5% from anchor
        trend_slope_threshold: float = 0.002, # Disable if EMA slope > 0.2%
    ) -> None:
        self.grid_levels = grid_levels
        self.grid_spacing_percent = grid_spacing_percent
        self.reanchor_threshold = reanchor_threshold
        self.trend_slope_threshold = trend_slope_threshold

    def get_parameters(self) -> dict:
        return {
            "grid_levels": self.grid_levels,
            "grid_spacing_percent": self.grid_spacing_percent,
            "reanchor_threshold": self.reanchor_threshold,
            "trend_slope_threshold": self.trend_slope_threshold,
        }

    def get_parameter_ranges(self) -> dict[str, list]:
        return {
            "grid_levels": [3, 5, 7],
            "grid_spacing_percent": [0.005, 0.01, 0.02],
            "reanchor_threshold": [0.03, 0.05, 0.08],
            "trend_slope_threshold": [0.001, 0.002, 0.004],
        }

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        if df.empty or "close" not in df.columns:
            df["signal"] = pd.Series(dtype=int)
            df["signal_strength"] = pd.Series(dtype=float)
            return df

        ema_slope = df.get("ema_20_slope", pd.Series(0.0, index=df.index))

        # Trend filter: disable in trending markets
        ranging_market = ema_slope.abs() <= self.trend_slope_threshold

        signals = []
        anchor_price = df["close"].iloc[0]

        for i, (idx, row) in enumerate(df.iterrows()):
            price = row["close"]

            # Re-anchor if price has moved beyond threshold from current anchor
            if abs(price - anchor_price) / anchor_price > self.reanchor_threshold:
                anchor_price = price
                logger.debug(f"Grid re-anchored at {anchor_price:.2f} on bar {idx}")

            # Build grid levels around anchor
            lower_levels = [
                anchor_price * (1 - (k + 1) * self.grid_spacing_percent)
                for k in range(self.grid_levels)
            ]
            upper_levels = [
                anchor_price * (1 + (k + 1) * self.grid_spacing_percent)
                for k in range(self.grid_levels)
            ]

            # Check if price crossed any grid level this bar
            if i == 0:
                signals.append((idx, SIGNAL_HOLD, 0.0))
                continue

            prev_price = df["close"].iloc[i - 1]
            is_ranging = ranging_market.iloc[i]

            if not is_ranging:
                signals.append((idx, SIGNAL_HOLD, 0.0))
                continue

            sig = SIGNAL_HOLD
            strength = 0.0

            # Price crossed down through a buy level
            for k, level in enumerate(lower_levels):
                if prev_price > level >= price:
                    sig = SIGNAL_BUY
                    # Deeper grid levels = stronger signal (more discounted)
                    strength = (k + 1) / self.grid_levels
                    break

            # Price crossed up through a sell level
            for k, level in enumerate(upper_levels):
                if prev_price < level <= price:
                    sig = SIGNAL_SELL
                    strength = (k + 1) / self.grid_levels
                    break

            signals.append((idx, sig, strength))

        idx_list, sig_list, strength_list = zip(*signals) if signals else ([], [], [])
        df["signal"] = pd.Series(sig_list, index=idx_list, dtype=int)
        df["signal_strength"] = pd.Series(strength_list, index=idx_list, dtype=float)
        return df
