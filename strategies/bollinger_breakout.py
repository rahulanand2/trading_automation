"""
Strategy 2: Bollinger Band Squeeze Breakout

Entry:
  1. Detect BB squeeze: bandwidth in bottom squeeze_percentile of its 50-bar range
  2. Long  — price breaks above upper band, volume > volume_multiplier × avg, London/NY session
  3. Short — price breaks below lower band, volume > volume_multiplier × avg, London/NY session

Exit: Price returns to middle band OR stop/take-profit.
Only trades during London and New York sessions for higher liquidity.
"""
from __future__ import annotations

import pandas as pd

from strategies.base_strategy import SIGNAL_BUY, SIGNAL_HOLD, SIGNAL_SELL, BaseStrategy

LIQUID_SESSIONS = {"london", "new_york", "new_york_london"}


class BollingerBreakout(BaseStrategy):
    name = "bollinger_breakout"

    def __init__(
        self,
        bb_period: int = 20,
        bb_std: float = 2.0,
        squeeze_percentile: float = 20.0,
        volume_multiplier: float = 1.5,
    ) -> None:
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.squeeze_percentile = squeeze_percentile
        self.volume_multiplier = volume_multiplier

    def get_parameters(self) -> dict:
        return {
            "bb_period": self.bb_period,
            "bb_std": self.bb_std,
            "squeeze_percentile": self.squeeze_percentile,
            "volume_multiplier": self.volume_multiplier,
        }

    def get_parameter_ranges(self) -> dict[str, list]:
        return {
            "bb_period": [15, 20, 25],
            "bb_std": [1.5, 2.0, 2.5],
            "squeeze_percentile": [10.0, 20.0, 30.0],
            "volume_multiplier": [1.2, 1.5, 2.0],
        }

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        required = ["bb_upper", "bb_lower", "bb_middle", "bb_bandwidth", "volume_ratio"]
        if not all(col in df.columns for col in required):
            df["signal"] = SIGNAL_HOLD
            df["signal_strength"] = 0.0
            return df

        bw = df["bb_bandwidth"]
        # Squeeze: bandwidth in bottom N-th percentile over rolling 50-bar window
        bw_percentile = bw.rolling(50, min_periods=20).quantile(self.squeeze_percentile / 100)
        in_squeeze = bw <= bw_percentile

        # We want bars immediately AFTER a squeeze (squeeze resolved on prior bar)
        post_squeeze = in_squeeze.shift(1).fillna(False)

        volume_ok = df["volume_ratio"] >= self.volume_multiplier

        # Session filter — only trade during liquid hours
        session_ok = df.get("session", pd.Series("new_york", index=df.index)).isin(LIQUID_SESSIONS)

        # Price breaks
        price_above_upper = df["close"] > df["bb_upper"]
        price_below_lower = df["close"] < df["bb_lower"]
        price_at_middle = (
            (df["close"] >= df["bb_middle"].shift(1)) & (df["close"].shift(1) < df["bb_middle"].shift(1))
        ) | (
            (df["close"] <= df["bb_middle"].shift(1)) & (df["close"].shift(1) > df["bb_middle"].shift(1))
        )

        long_entry = post_squeeze & price_above_upper & volume_ok & session_ok
        short_entry = post_squeeze & price_below_lower & volume_ok & session_ok
        exit_signal = price_at_middle

        signal = pd.Series(SIGNAL_HOLD, index=df.index, dtype=int)
        signal[long_entry] = SIGNAL_BUY
        signal[short_entry] = SIGNAL_SELL
        signal[exit_signal & ~long_entry & ~short_entry] = SIGNAL_HOLD  # Explicit exit marker

        # Signal strength: normalised distance of price from the broken band
        band_range = (df["bb_upper"] - df["bb_lower"]).replace(0, float("nan"))
        long_strength = (df["close"] - df["bb_upper"]).clip(lower=0) / band_range
        short_strength = (df["bb_lower"] - df["close"]).clip(lower=0) / band_range
        signal_strength = long_strength.fillna(0) + short_strength.fillna(0)
        signal_strength = signal_strength.clip(0.0, 1.0).fillna(0.0)

        df["signal"] = signal
        df["signal_strength"] = signal_strength
        return df
