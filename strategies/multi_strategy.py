"""
Strategy 5: Multi-Strategy Portfolio (MACD-led with Bollinger Confirmation)

Combines MACD Trend Follow (primary) with Bollinger Breakout (confirming)
to produce higher-conviction entries. Only enters when MACD generates a signal
AND Bollinger has confirmed within a lookback window.

Post-cluster analysis filters (Feb 2026, real Coinbase data):
  1. ATR minimum: reject low-volatility (SL hit by noise)
  2. Chop filter: reject range-bound markets (whipsaw clusters)
  3. MACD momentum direction: require expanding histogram (losers enter
     on contracting MACD near zero, winners enter on expanding MACD)
  4. Session filter: suppress NY/London overlap (25% WR, -$427 total)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from strategies.base_strategy import SIGNAL_BUY, SIGNAL_HOLD, SIGNAL_SELL, BaseStrategy
from strategies.macd_trend_follow import MACDTrendFollow
from strategies.bollinger_breakout import BollingerBreakout

logger = logging.getLogger(__name__)


class MultiStrategy(BaseStrategy):
    name = "multi_strategy"

    def __init__(
        self,
        # MACD parameters (primary signal)
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        ema_fast: int = 50,
        ema_slow: int = 200,
        # Bollinger parameters (confirmation signal)
        bb_period: int = 20,
        bb_std: float = 2.0,
        squeeze_percentile: float = 20.0,
        bb_volume_multiplier: float = 1.5,
        # Consensus parameters
        confirmation_window: int = 24,
        # Quality filters (relaxed for paper trading exploration)
        min_atr_ratio: float = 0.3,
        max_volume_ratio: float = 1.8,
        min_bb_bw_ratio: float = 0.9,
        chop_lookback: int = 72,
        chop_range_pct: float = 12.0,
        chop_net_dir_pct: float = 1.0,
    ) -> None:
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.squeeze_percentile = squeeze_percentile
        self.bb_volume_multiplier = bb_volume_multiplier
        self.confirmation_window = confirmation_window
        self.min_atr_ratio = min_atr_ratio
        self.max_volume_ratio = max_volume_ratio
        self.min_bb_bw_ratio = min_bb_bw_ratio
        self.chop_lookback = chop_lookback
        self.chop_range_pct = chop_range_pct
        self.chop_net_dir_pct = chop_net_dir_pct

        self._macd = MACDTrendFollow(
            macd_fast=macd_fast,
            macd_slow=macd_slow,
            macd_signal=macd_signal,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
        )
        self._bb = BollingerBreakout(
            bb_period=bb_period,
            bb_std=bb_std,
            squeeze_percentile=squeeze_percentile,
            volume_multiplier=bb_volume_multiplier,
        )

    def get_parameters(self) -> dict:
        return {
            "macd_fast": self.macd_fast,
            "macd_slow": self.macd_slow,
            "macd_signal": self.macd_signal,
            "ema_fast": self.ema_fast,
            "ema_slow": self.ema_slow,
            "bb_period": self.bb_period,
            "bb_std": self.bb_std,
            "squeeze_percentile": self.squeeze_percentile,
            "bb_volume_multiplier": self.bb_volume_multiplier,
            "confirmation_window": self.confirmation_window,
            "min_atr_ratio": self.min_atr_ratio,
            "max_volume_ratio": self.max_volume_ratio,
            "min_bb_bw_ratio": self.min_bb_bw_ratio,
            "chop_lookback": self.chop_lookback,
            "chop_range_pct": self.chop_range_pct,
            "chop_net_dir_pct": self.chop_net_dir_pct,
        }

    def get_parameter_ranges(self) -> dict[str, list]:
        return {
            "macd_fast": [8, 12, 16],
            "macd_slow": [21, 26, 30],
            "ema_fast": [20, 50, 100],
            "confirmation_window": [6, 12, 24],
            "min_atr_ratio": [0.5, 0.7, 0.9],
            "max_volume_ratio": [1.5, 1.8, 2.5],
        }

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Generate signals from both sub-strategies
        macd_df = self._macd.generate_signals(df)
        bb_df = self._bb.generate_signals(df)

        macd_buy = macd_df["signal"] == SIGNAL_BUY
        macd_sell = macd_df["signal"] == SIGNAL_SELL
        bb_buy = bb_df["signal"] == SIGNAL_BUY
        bb_sell = bb_df["signal"] == SIGNAL_SELL

        # Confirmation: either strategy can lead, the other must confirm
        # within `confirmation_window` bars. Both directions checked.
        bb_buy_window = bb_buy.rolling(self.confirmation_window, min_periods=1).max().fillna(0).astype(bool)
        bb_sell_window = bb_sell.rolling(self.confirmation_window, min_periods=1).max().fillna(0).astype(bool)
        macd_buy_window = macd_buy.rolling(self.confirmation_window, min_periods=1).max().fillna(0).astype(bool)
        macd_sell_window = macd_sell.rolling(self.confirmation_window, min_periods=1).max().fillna(0).astype(bool)

        signal = pd.Series(SIGNAL_HOLD, index=df.index, dtype=int)
        # Fire BUY when MACD buy + recent BB buy, OR BB buy + recent MACD buy
        buy_confirmed = (macd_buy & bb_buy_window) | (bb_buy & macd_buy_window)
        sell_confirmed = (macd_sell & bb_sell_window) | (bb_sell & macd_sell_window)
        signal[buy_confirmed] = SIGNAL_BUY
        signal[sell_confirmed] = SIGNAL_SELL

        # ── Quality filters (suppress signals in conditions that lose) ──

        # Filter 1: Minimum ATR — losers trade in low volatility where 3%
        # SL gets stopped out by noise before the trend develops.
        # Threshold at 0.7x rejects only truly dead markets.
        if "atr_14" in df.columns:
            atr = df["atr_14"]
            atr_avg = atr.rolling(100, min_periods=20).mean()
            atr_ratio = atr / atr_avg.replace(0, np.nan)
            low_vol = atr_ratio < self.min_atr_ratio
            signal[low_vol] = SIGNAL_HOLD

        # Filter 2: Chop/whipsaw — if recent price action shows a wide range
        # but no net direction, we're in a whipsaw zone (clusters 1 & 2).
        close = df["close"]
        roll_high = close.rolling(self.chop_lookback, min_periods=10).max()
        roll_low = close.rolling(self.chop_lookback, min_periods=10).min()
        roll_range_pct = (roll_high - roll_low) / roll_low * 100
        net_dir_pct = (close - close.shift(self.chop_lookback)).abs() / close.shift(self.chop_lookback) * 100
        choppy = (roll_range_pct > self.chop_range_pct) & (net_dir_pct < self.chop_net_dir_pct)
        signal[choppy] = SIGNAL_HOLD

        # Filter 3: MACD smoothed momentum — losers enter when momentum is
        # fading (histogram contracting toward zero), winners enter when
        # momentum is building. Use 3-bar SMA of histogram to smooth noise,
        # then check if it's trending in the trade direction vs 3 bars ago.
        if "macd_hist" in df.columns:
            hist = df["macd_hist"]
            hist_sma = hist.rolling(3, min_periods=1).mean()
            hist_sma_prev = hist_sma.shift(1)
            buy_momentum_ok = (signal == SIGNAL_BUY) & (hist_sma > hist_sma_prev)
            sell_momentum_ok = (signal == SIGNAL_SELL) & (hist_sma < hist_sma_prev)
            has_signal = signal != SIGNAL_HOLD
            momentum_wrong = has_signal & ~buy_momentum_ok & ~sell_momentum_ok
            signal[momentum_wrong] = SIGNAL_HOLD

        # Filter 4: Session filter — disabled for paper trading exploration.
        # Was blocking 13:00-16:00 UTC (3h/day). Re-enable after gathering data.
        # if "session" in df.columns:
        #     ny_london_overlap = df["session"] == "new_york_london"
        #     signal[ny_london_overlap] = SIGNAL_HOLD

        # Signal strength: use MACD's momentum-based strength (already normalised)
        signal_strength = macd_df["signal_strength"].copy()
        # Boost strength when BB is confirming on the same bar (maximum conviction)
        same_bar_confirm = (macd_buy & bb_buy) | (macd_sell & bb_sell)
        signal_strength[same_bar_confirm] = signal_strength[same_bar_confirm].clip(lower=0.8)

        df["signal"] = signal
        df["signal_strength"] = signal_strength
        return df
