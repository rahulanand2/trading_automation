"""
Strategy 3: MACD Trend Following

Entry:
  Long  — MACD crosses above signal AND price > EMA(ema_fast) AND EMA(ema_fast) > EMA(ema_slow)
  Short — MACD crosses below signal AND price < EMA(ema_fast) AND EMA(ema_fast) < EMA(ema_slow)

Sizing: signal_strength scales with MACD distance from zero / ATR (momentum magnitude).
Trailing stop: once in profit by 1.5 × ATR, move stop to break-even (handled by execution layer).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies.base_strategy import SIGNAL_BUY, SIGNAL_HOLD, SIGNAL_SELL, BaseStrategy


class MACDTrendFollow(BaseStrategy):
    name = "macd_trend_follow"

    def __init__(
        self,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        ema_fast: int = 50,
        ema_slow: int = 200,
    ) -> None:
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow

    def get_parameters(self) -> dict:
        return {
            "macd_fast": self.macd_fast,
            "macd_slow": self.macd_slow,
            "macd_signal": self.macd_signal,
            "ema_fast": self.ema_fast,
            "ema_slow": self.ema_slow,
        }

    def get_parameter_ranges(self) -> dict[str, list]:
        return {
            "macd_fast": [8, 12, 16],
            "macd_slow": [21, 26, 30],
            "macd_signal": [7, 9, 11],
            "ema_fast": [20, 50, 100],
            "ema_slow": [100, 200],
        }

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        required = ["macd", "macd_signal", "atr_14", "ema_50", "ema_200"]
        if not all(col in df.columns for col in required):
            df["signal"] = SIGNAL_HOLD
            df["signal_strength"] = 0.0
            return df

        macd_line = df["macd"]
        sig_line = df["macd_signal"]
        ema_fast = df.get(f"ema_{self.ema_fast}", df["ema_50"])
        ema_slow = df.get(f"ema_{self.ema_slow}", df["ema_200"])
        atr = df["atr_14"]

        # Trend filter: EMA alignment (both must agree with trade direction)
        bullish_trend = (df["close"] > ema_fast) & (ema_fast > ema_slow)
        bearish_trend = (df["close"] < ema_fast) & (ema_fast < ema_slow)

        # MACD crossovers
        macd_cross_up = self._crossover(macd_line, sig_line)
        macd_cross_down = self._crossunder(macd_line, sig_line)

        long_entry = macd_cross_up & bullish_trend
        short_entry = macd_cross_down & bearish_trend

        signal = pd.Series(SIGNAL_HOLD, index=df.index, dtype=int)
        signal[long_entry] = SIGNAL_BUY
        signal[short_entry] = SIGNAL_SELL

        # Signal strength: |MACD| / ATR — normalised momentum magnitude
        macd_abs = macd_line.abs()
        atr_safe = atr.replace(0, float("nan"))
        raw_strength = (macd_abs / atr_safe).fillna(0.0)
        # Clip to [0, 1] using rolling 95th percentile as ceiling
        ceiling = raw_strength.rolling(200, min_periods=50).quantile(0.95).replace(0, 1.0)
        signal_strength = (raw_strength / ceiling).clip(0.0, 1.0).fillna(0.0)

        df["signal"] = signal
        df["signal_strength"] = signal_strength
        return df
