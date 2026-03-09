"""
Strategy 1: RSI Mean Reversion

Entry:
  Long  — RSI crosses below oversold_level AND price > EMA(ema_filter_period) AND volume > multiplier × avg
  Short — RSI crosses above overbought_level AND price < EMA(ema_filter_period) AND volume > multiplier × avg

Exit:
  Long  — RSI crosses above exit_level_long OR stop/take-profit
  Short — RSI crosses below exit_level_short OR stop/take-profit

No-trade zone: ATR below its 20th percentile (market too quiet, signals unreliable).

Filters (added from backtest cluster analysis):
  1. Strong-trend rejection: suppresses mean-reversion entries when EMA cascade signals
     a strong directional trend (prevents shorting into parabolic rallies / buying crashes).
  2. Volume spike cap: rejects entries when volume_ratio exceeds a cap, since extreme
     volume spikes coincide with breakouts — the wrong time for mean reversion.
  3. EMA slope agreement: requires the short-term EMA slope to agree with the trade
     direction, preventing entries against the immediate momentum.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies.base_strategy import SIGNAL_BUY, SIGNAL_HOLD, SIGNAL_SELL, BaseStrategy


class RSIMeanReversion(BaseStrategy):
    name = "rsi_mean_reversion"

    def __init__(
        self,
        rsi_period: int = 14,
        oversold_level: float = 30.0,
        overbought_level: float = 70.0,
        exit_level_long: float = 60.0,
        exit_level_short: float = 40.0,
        ema_filter_period: int = 200,
        volume_multiplier: float = 1.2,
        atr_quiet_percentile: float = 20.0,
        # New filter parameters from backtest cluster analysis
        volume_spike_cap: float = 3.0,
        ema_slope_lookback: int = 5,
        ema_slope_threshold: float = 0.010,
        strong_trend_pct: float = 5.0,
    ) -> None:
        self.rsi_period = rsi_period
        self.oversold_level = oversold_level
        self.overbought_level = overbought_level
        self.exit_level_long = exit_level_long
        self.exit_level_short = exit_level_short
        self.ema_filter_period = ema_filter_period
        self.volume_multiplier = volume_multiplier
        self.atr_quiet_percentile = atr_quiet_percentile
        self.volume_spike_cap = volume_spike_cap
        self.ema_slope_lookback = ema_slope_lookback
        self.ema_slope_threshold = ema_slope_threshold
        self.strong_trend_pct = strong_trend_pct

    def get_parameters(self) -> dict:
        return {
            "rsi_period": self.rsi_period,
            "oversold_level": self.oversold_level,
            "overbought_level": self.overbought_level,
            "exit_level_long": self.exit_level_long,
            "exit_level_short": self.exit_level_short,
            "ema_filter_period": self.ema_filter_period,
            "volume_multiplier": self.volume_multiplier,
            "atr_quiet_percentile": self.atr_quiet_percentile,
            "volume_spike_cap": self.volume_spike_cap,
            "ema_slope_lookback": self.ema_slope_lookback,
            "ema_slope_threshold": self.ema_slope_threshold,
            "strong_trend_pct": self.strong_trend_pct,
        }

    def get_parameter_ranges(self) -> dict[str, list]:
        return {
            "rsi_period": [10, 14, 21],
            "oversold_level": [25.0, 30.0, 35.0],
            "overbought_level": [65.0, 70.0, 75.0],
            "ema_filter_period": [50, 100, 200],
            "volume_multiplier": [1.0, 1.2, 1.5],
        }

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        rsi_col = f"rsi_{self.rsi_period}" if f"rsi_{self.rsi_period}" in df.columns else "rsi_14"
        ema_col = f"ema_{self.ema_filter_period}"

        # Fall back gracefully if preprocessed columns aren't present
        if rsi_col not in df.columns or "atr_14" not in df.columns:
            df["signal"] = SIGNAL_HOLD
            df["signal_strength"] = 0.0
            return df

        rsi = df[rsi_col]
        atr = df["atr_14"]
        volume_ratio = df.get("volume_ratio", pd.Series(1.0, index=df.index))
        ema_filter = df.get(ema_col, df["close"])

        # ATR quiet-market filter — percentile computed on rolling 100-bar window
        atr_threshold = atr.rolling(100, min_periods=20).quantile(self.atr_quiet_percentile / 100)
        market_active = atr > atr_threshold

        # Volume filter: require minimum volume but reject extreme spikes.
        # Backtest analysis showed losers had avg volume_ratio 1.83 vs winners 1.29.
        # Extreme volume (>3x) coincides with breakouts/capitulation — wrong time
        # for mean reversion. (Cluster 1 & 2 both had volume spikes up to 20x.)
        # When volume data is unreliable (>30% zeros), skip the minimum volume
        # requirement but still reject extreme spikes.
        volume_data_reliable = (volume_ratio == 0).mean() < 0.3
        if volume_data_reliable:
            high_volume = (volume_ratio >= self.volume_multiplier) & (volume_ratio <= self.volume_spike_cap)
        else:
            high_volume = (volume_ratio <= self.volume_spike_cap) | (volume_ratio == 0)

        # Trend filter
        above_ema = df["close"] > ema_filter
        below_ema = df["close"] < ema_filter

        # ── FILTER 1: Strong-trend rejection ─────────────────────────────────
        # Cluster 1 lost $645 shorting into a +45.8% rally where EMA-20 > EMA-50
        # > EMA-200 (bullish cascade). Mean reversion should not fight strong
        # directional trends — RSI overbought during a breakout is continuation,
        # not reversal.
        ema_20 = df.get("ema_20", df["close"])
        ema_50 = df.get("ema_50", df["close"])
        price_above_ema_pct = ((df["close"] - ema_filter) / ema_filter * 100).abs()
        bullish_cascade = (ema_20 > ema_50) & (ema_50 > ema_filter) & (price_above_ema_pct > self.strong_trend_pct)
        bearish_cascade = (ema_20 < ema_50) & (ema_50 < ema_filter) & (price_above_ema_pct > self.strong_trend_pct)
        # Block shorts when EMAs are aligned bullish; block longs when bearish
        no_short_trend = ~bullish_cascade
        no_long_trend = ~bearish_cascade

        # ── FILTER 2: EMA slope agreement ────────────────────────────────────
        # Cluster 2 lost $637 buying dips while EMA-20 slope was negative (-0.035%).
        # Cross-cluster: winners had +0.016% slope, losers had -0.024%.
        # Require the short-term trend direction to not oppose the trade.
        ema_slope = ema_20.diff(self.ema_slope_lookback) / ema_20.shift(self.ema_slope_lookback)
        slope_ok_for_long = ema_slope >= -self.ema_slope_threshold
        slope_ok_for_short = ema_slope <= self.ema_slope_threshold

        # RSI crossovers (signal fires on the crossing bar only)
        rsi_cross_below_oversold = self._crossunder(rsi, pd.Series(self.oversold_level, index=df.index))
        rsi_cross_above_overbought = self._crossover(rsi, pd.Series(self.overbought_level, index=df.index))

        # Entry signals with all filters applied
        long_entry = (
            rsi_cross_below_oversold
            & above_ema
            & high_volume
            & market_active
            & no_long_trend
            & slope_ok_for_long
        )
        short_entry = (
            rsi_cross_above_overbought
            & below_ema
            & high_volume
            & market_active
            & no_short_trend
            & slope_ok_for_short
        )

        # Exit conditions (RSI returning toward neutral)
        long_exit_cond = self._crossover(rsi, pd.Series(self.exit_level_long, index=df.index))
        short_exit_cond = self._crossunder(rsi, pd.Series(self.exit_level_short, index=df.index))

        # Build signals with stateful tracking so exit signals only fire when a
        # position is actually open. Without this, every RSI crossover at 60/40
        # becomes an unfiltered entry — this was causing ~95% of trades to bypass
        # all entry filters.
        signal = pd.Series(SIGNAL_HOLD, index=df.index, dtype=int)
        position = 0  # +1 = long, -1 = short, 0 = flat
        for i in range(len(df)):
            if position == 0:
                if long_entry.iloc[i]:
                    signal.iloc[i] = SIGNAL_BUY
                    position = 1
                elif short_entry.iloc[i]:
                    signal.iloc[i] = SIGNAL_SELL
                    position = -1
            elif position == 1:
                if long_exit_cond.iloc[i] or short_entry.iloc[i]:
                    signal.iloc[i] = SIGNAL_SELL
                    position = -1 if short_entry.iloc[i] else 0
            elif position == -1:
                if short_exit_cond.iloc[i] or long_entry.iloc[i]:
                    signal.iloc[i] = SIGNAL_BUY
                    position = 1 if long_entry.iloc[i] else 0

        # Signal strength: distance of RSI from mid-point, normalised
        distance_from_50 = (50 - rsi).abs() / 50
        signal_strength = distance_from_50.clip(0.0, 1.0)

        df["signal"] = signal
        df["signal_strength"] = signal_strength
        return df
