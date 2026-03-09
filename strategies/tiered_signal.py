"""
Tiered Signal Strategy — industry-standard multi-indicator entry system.

Instead of requiring ALL indicators to confirm simultaneously (which produces
0 signals across 77 candle evaluations), this strategy scores individual
indicator conditions and fires at different conviction tiers:

  STRONG  (2.0+ points): Full size entry — multiple confirmations
  MODERATE (1.0+ points): Half size entry — single confirmation sufficient
  HOLD    (<1.0 points): No entry

Indicator scoring (each contributes 0.5-1.0 points):
  1. MACD: bullish/bearish crossover or histogram direction
  2. RSI: momentum zones (oversold bounce, rising, overbought reversal)
  3. EMA trend: price position relative to moving averages
  4. Bollinger Band position: price in upper/lower half of bands

Based on 3Commas DCA bot entry logic where a single indicator crossing
is sufficient to open a position. Confirmation layers scale position size,
not block entry.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from strategies.base_strategy import SIGNAL_BUY, SIGNAL_HOLD, SIGNAL_SELL, BaseStrategy

logger = logging.getLogger(__name__)


class TieredSignalStrategy(BaseStrategy):
    name = "tiered_signal"

    def __init__(
        self,
        min_tier: float = 1.0,       # Minimum score to fire (1.0 = MODERATE)
        rsi_oversold: float = 35.0,
        rsi_overbought: float = 65.0,
        rsi_extreme_low: float = 30.0,
        rsi_extreme_high: float = 70.0,
    ) -> None:
        self.min_tier = min_tier
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.rsi_extreme_low = rsi_extreme_low
        self.rsi_extreme_high = rsi_extreme_high

    def get_parameters(self) -> dict:
        return {
            "min_tier": self.min_tier,
            "rsi_oversold": self.rsi_oversold,
            "rsi_overbought": self.rsi_overbought,
        }

    def get_parameter_ranges(self) -> dict[str, list]:
        return {
            "min_tier": [0.5, 1.0, 1.5, 2.0],
            "rsi_oversold": [30.0, 35.0, 40.0],
            "rsi_overbought": [60.0, 65.0, 70.0],
        }

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        n = len(df)

        bull_score = pd.Series(0.0, index=df.index)
        bear_score = pd.Series(0.0, index=df.index)

        # ── 1. MACD confirmation (1.0 point) ─────────────────────────
        if "macd" in df.columns and "macd_signal" in df.columns:
            macd = df["macd"]
            macd_sig = df["macd_signal"]
            macd_hist = df.get("macd_hist", macd - macd_sig)

            # Bullish: MACD above signal line AND histogram positive
            macd_bull = (macd > macd_sig) & (macd_hist > 0)
            bull_score[macd_bull] += 1.0

            # Bearish: MACD below signal AND histogram negative
            macd_bear = (macd < macd_sig) & (macd_hist < 0)
            bear_score[macd_bear] += 1.0

        # ── 2. RSI momentum (0.5 - 1.0 points) ──────────────────────
        if "rsi_14" in df.columns:
            rsi = df["rsi_14"]

            # Extreme oversold → strong bullish (bounce potential)
            bull_score[rsi < self.rsi_extreme_low] += 1.0
            # Rising momentum zone → moderate bullish
            rising = (rsi >= self.rsi_oversold) & (rsi <= self.rsi_overbought)
            # Only count if RSI is rising (higher than previous)
            rsi_rising = rising & (rsi > rsi.shift(1))
            bull_score[rsi_rising] += 0.5

            # Extreme overbought → strong bearish
            bear_score[rsi > self.rsi_extreme_high] += 1.0
            # Falling RSI in upper zone → moderate bearish
            rsi_falling = (rsi >= self.rsi_overbought) & (rsi < rsi.shift(1))
            bear_score[rsi_falling] += 0.5

        # ── 3. EMA trend filter (1.0 point) ──────────────────────────
        if "ema_20" in df.columns and "ema_50" in df.columns:
            ema20 = df["ema_20"]
            ema50 = df["ema_50"]
            close = df["close"]

            # Bullish: EMA20 > EMA50 AND price above EMA20
            ema_bull = (ema20 > ema50) & (close > ema20)
            bull_score[ema_bull] += 1.0

            # Bearish: EMA20 < EMA50 AND price below EMA20
            ema_bear = (ema20 < ema50) & (close < ema20)
            bear_score[ema_bear] += 1.0

        # ── 4. Bollinger Band position (0.5 points) ──────────────────
        bb_upper = bb_lower = bb_mid = None
        for col in df.columns:
            if col.startswith("bb_upper") or col.startswith("BBU_"):
                bb_upper = df[col]
            elif col.startswith("bb_lower") or col.startswith("BBL_"):
                bb_lower = df[col]
            elif col.startswith("bb_mid") or col.startswith("BBM_"):
                bb_mid = df[col]

        if bb_upper is not None and bb_lower is not None and bb_mid is not None:
            close = df["close"]
            bb_range = (bb_upper - bb_mid).replace(0, np.nan)

            # Price in upper half of BB → bullish momentum
            bb_pct = (close - bb_mid) / bb_range
            bull_score[bb_pct > 0.5] += 0.5

            # Price in lower half of BB → bearish momentum
            bb_pct_lower = (bb_mid - close) / (bb_mid - bb_lower).replace(0, np.nan)
            bear_score[bb_pct_lower > 0.5] += 0.5

        # ── Determine signal and tier ─────────────────────────────────
        signal = pd.Series(SIGNAL_HOLD, index=df.index, dtype=int)
        signal_strength = pd.Series(0.0, index=df.index)

        # Buy if bull_score >= min_tier AND bull_score > bear_score
        buy_mask = (bull_score >= self.min_tier) & (bull_score > bear_score)
        signal[buy_mask] = SIGNAL_BUY

        # Sell if bear_score >= min_tier AND bear_score > bull_score
        sell_mask = (bear_score >= self.min_tier) & (bear_score > bull_score)
        signal[sell_mask] = SIGNAL_SELL

        # Signal strength: map score to 0.0-1.0 range
        # MODERATE (1.0-1.5) → 0.4-0.6, STRONG (2.0+) → 0.7-1.0
        max_score = pd.concat([bull_score, bear_score], axis=1).max(axis=1)
        signal_strength = (max_score / 3.5).clip(0.0, 1.0)
        # Ensure HOLD has 0 strength
        signal_strength[signal == SIGNAL_HOLD] = 0.0

        df["signal"] = signal
        df["signal_strength"] = signal_strength
        df["bull_score"] = bull_score
        df["bear_score"] = bear_score

        return df
