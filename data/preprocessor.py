"""
DataPreprocessor — transforms raw OHLCV DataFrames into feature-rich DataFrames
with technical indicators ready for strategy consumption.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pandas_ta as ta

logger = logging.getLogger(__name__)

WARMUP_BARS = 200  # Drop first N bars to ensure indicators are fully initialised


class DataPreprocessor:
    """
    Computes technical indicators from raw OHLCV data.

    All indicator columns use snake_case naming. The first WARMUP_BARS rows are
    dropped to avoid NaN-contaminated indicator values at series start.
    """

    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Full preprocessing pipeline. Returns enriched DataFrame with indicators.

        Args:
            df: Raw OHLCV DataFrame with columns [open, high, low, close, volume]
                and a DatetimeIndex.

        Returns:
            DataFrame with all indicators added, warmup rows removed.
        """
        if df.empty:
            logger.warning("DataPreprocessor received empty DataFrame.")
            return df

        df = df.copy()
        df = self._compute_indicators(df)
        df = self._add_session_column(df)
        df = self._drop_warmup(df)
        df = df.dropna()  # Remove any residual NaNs after warmup drop
        logger.info(f"Preprocessing complete: {len(df)} usable bars after warmup removal.")
        return df

    def _compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        # ── RSI ────────────────────────────────────────────────────────────────
        df["rsi_14"] = ta.rsi(df["close"], length=14)
        df["rsi_21"] = ta.rsi(df["close"], length=21)

        # ── MACD ───────────────────────────────────────────────────────────────
        macd = ta.macd(df["close"], fast=12, slow=26, signal=9)
        if macd is not None:
            df["macd"] = macd["MACD_12_26_9"]
            df["macd_signal"] = macd["MACDs_12_26_9"]
            df["macd_hist"] = macd["MACDh_12_26_9"]

        # ── Bollinger Bands ────────────────────────────────────────────────────
        bb = ta.bbands(df["close"], length=20, std=2.0)
        if bb is not None:
            # pandas_ta column naming varies by version; find columns by prefix
            cols = bb.columns.tolist()
            bb_upper_col = next((c for c in cols if c.startswith("BBU_")), None)
            bb_middle_col = next((c for c in cols if c.startswith("BBM_")), None)
            bb_lower_col = next((c for c in cols if c.startswith("BBL_")), None)
            bb_bw_col = next((c for c in cols if c.startswith("BBB_")), None)
            bb_pct_col = next((c for c in cols if c.startswith("BBP_")), None)
            if bb_upper_col:
                df["bb_upper"] = bb[bb_upper_col]
            if bb_middle_col:
                df["bb_middle"] = bb[bb_middle_col]
            if bb_lower_col:
                df["bb_lower"] = bb[bb_lower_col]
            if bb_bw_col:
                df["bb_bandwidth"] = bb[bb_bw_col]
            if bb_pct_col:
                df["bb_pct"] = bb[bb_pct_col]

        # ── EMA ────────────────────────────────────────────────────────────────
        df["ema_20"] = ta.ema(df["close"], length=20)
        df["ema_50"] = ta.ema(df["close"], length=50)
        df["ema_200"] = ta.ema(df["close"], length=200)

        # ── ATR (volatility for position sizing) ───────────────────────────────
        df["atr_14"] = ta.atr(df["high"], df["low"], df["close"], length=14)

        # ── Volume indicators ──────────────────────────────────────────────────
        df["volume_ma_20"] = df["volume"].rolling(20).mean()
        df["volume_ratio"] = df["volume"] / df["volume_ma_20"]

        # ── Derived: BB squeeze detection ──────────────────────────────────────
        if "bb_bandwidth" in df.columns:
            df["bb_bandwidth_pct_rank"] = (
                df["bb_bandwidth"]
                .rolling(50)
                .apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
            )

        # ── Derived: EMA slope (trend direction) ───────────────────────────────
        df["ema_20_slope"] = df["ema_20"].diff(3) / df["ema_20"].shift(3)

        return df

    def _add_session_column(self, df: pd.DataFrame) -> pd.DataFrame:
        """Tag each bar with its trading session based on UTC hour."""
        if not hasattr(df.index, "hour"):
            return df

        hour = df.index.hour
        conditions = [
            (hour >= 7) & (hour < 16),    # London: 07:00–16:00 UTC
            (hour >= 13) & (hour < 22),   # New York: 13:00–22:00 UTC (overlaps London)
        ]
        # Overlapping hours (13:00–16:00) classified as "new_york" (higher priority)
        session = pd.Series("asia", index=df.index)
        session.loc[(hour >= 7) & (hour < 13)] = "london"
        session.loc[(hour >= 13) & (hour < 16)] = "new_york_london"
        session.loc[(hour >= 16) & (hour < 22)] = "new_york"
        df["session"] = session
        return df

    def _drop_warmup(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df) <= WARMUP_BARS:
            logger.warning(
                f"DataFrame has only {len(df)} rows — less than warmup period ({WARMUP_BARS}). "
                "Indicators may be unreliable."
            )
            return df
        return df.iloc[WARMUP_BARS:].copy()
