"""
Shared feature engineering for all forecasting models.

Input: list of OHLCV candle dicts (oldest first)
Output: numpy/pandas feature matrix

Features built (34 total):
  Returns (6): 1/3/6/12/24/48-period log returns
  Volume (2): log_volume, rvol
  Trend (7): ema_spread, price_vs_ema20/50, supertrend_dir, adx_norm, di_spread, vwap_pos
  Momentum (6): macd_hist_norm, rsi_norm, stoch_k_norm, stoch_kd_diff, cci_norm, momentum_score
  Volume indicator (1): obv_trend
  Volatility (4): atr_pct, bb_width, bb_pct_b, bb_squeeze
  Candle structure (3): body_pct, upper_wick_pct, lower_wick_pct
  Time features (4): hour_sin, hour_cos, dow_sin, dow_cos
  Composite (3): trend_score, exit_score, signal_count
  Target (3): next 1/3/6 candle return (for supervised training)

All features derived from market.technical_suite.IndicatorSnapshot.
"""

import math
import numpy as np
import pandas as pd
from typing import Optional

from market.technical_suite import compute_all, IndicatorSnapshot


FEATURE_COLUMNS = [
    # Returns (log)
    "ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "ret_48",
    # Volume
    "log_volume", "rvol",
    # Trend indicators
    "ema_spread",
    "price_vs_ema20",
    "price_vs_ema50",
    "supertrend_dir",
    "adx_norm",
    "di_spread",
    "vwap_pos",
    # Momentum
    "macd_hist_norm",
    "rsi_norm",
    "stoch_k_norm",
    "stoch_kd_diff",
    "cci_norm",
    "momentum_score",
    # Volume
    "obv_trend",
    # Volatility
    "atr_pct",
    "bb_width",
    "bb_pct_b",
    "bb_squeeze",
    # Candle structure
    "body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    # Time features
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    # Composite
    "trend_score",
    "exit_score",
    "signal_count",
]

TARGET_COLUMNS = ["target_ret_1", "target_ret_3", "target_ret_6"]


def build_features(candles: list, include_targets: bool = False) -> pd.DataFrame:
    """
    Convert raw OHLCV candles to feature matrix.

    Args:
        candles: list of {'ts', 'open', 'high', 'low', 'close', 'volume'}
                 sorted OLDEST first. Minimum 60 candles recommended.
        include_targets: if True, compute next-candle return columns.
                         Use True for training, False for live inference.

    Returns:
        DataFrame with shape (N, 34+) where N = len(candles) - warmup.
        Last row = current state (use this for live inference).
    """
    if len(candles) < 10:
        return pd.DataFrame()

    closes = [float(c["close"]) for c in candles]
    highs = [float(c["high"]) for c in candles]
    lows = [float(c["low"]) for c in candles]
    volumes = [max(0.001, float(c.get("volume", 1.0))) for c in candles]
    opens = [float(c["open"]) for c in candles]
    tss = [int(c.get("ts", 0)) for c in candles]

    rows = []
    for i in range(50, len(candles)):  # Need 50 candles warm-up
        price = closes[i]
        if price <= 0:
            continue

        # Build candle window for technical_suite
        window = candles[max(0, i - 49):i + 1]
        snap = compute_all(window)
        if snap is None:
            continue

        # Log returns
        def safe_ret(j):
            if i - j < 0:
                return 0.0
            prev = closes[i - j]
            return math.log(price / prev) if prev > 0 else 0.0

        # Candle structure
        hl = highs[i] - lows[i] + 1e-10
        body = abs(closes[i] - opens[i])

        # Time
        ts = tss[i]
        dt = pd.Timestamp(ts, unit="s", tz="UTC") if ts > 0 else pd.Timestamp.now(tz="UTC")
        hour = dt.hour
        dow = dt.day_of_week

        # Derived BB metrics (IndicatorSnapshot has bb_upper/bb_mid/bb_lower)
        bb_range = snap.bb_upper - snap.bb_lower
        bb_width = bb_range / snap.bb_mid if snap.bb_mid > 0 else 0.0
        bb_pct_b = (price - snap.bb_lower) / bb_range if bb_range > 0 else 0.5
        bb_squeeze = 1.0 if (snap.bb_upper < snap.kc_upper and snap.bb_lower > snap.kc_lower) else 0.0

        # ATR as percentage of price
        atr_pct = snap.atr / price if price > 0 else 0.0

        # Signal count from regime_vote
        regime_vote = snap.regime_vote or {}
        signal_count = regime_vote.get("bullish", 0)

        row = {
            "ts": ts,
            "close": price,
            # Returns
            "ret_1": safe_ret(1),
            "ret_3": safe_ret(3),
            "ret_6": safe_ret(6),
            "ret_12": safe_ret(12),
            "ret_24": safe_ret(24),
            "ret_48": safe_ret(48),
            # Volume
            "log_volume": math.log(volumes[i] + 1),
            "rvol": snap.rvol,
            # Trend
            "ema_spread": (snap.ema20 - snap.ema50) / price if snap.ema50 > 0 else 0,
            "price_vs_ema20": (price - snap.ema20) / price if snap.ema20 > 0 else 0,
            "price_vs_ema50": (price - snap.ema50) / price if snap.ema50 > 0 else 0,
            "supertrend_dir": float(snap.supertrend_direction),
            "adx_norm": snap.adx / 100.0,
            "di_spread": (snap.di_plus - snap.di_minus) / 100.0,
            "vwap_pos": (price - snap.vwap) / snap.vwap if snap.vwap > 0 else 0,
            # Momentum
            "macd_hist_norm": snap.macd_hist / price if price > 0 else 0,
            "rsi_norm": snap.rsi / 100.0,
            "stoch_k_norm": snap.stoch_rsi_k / 100.0,
            "stoch_kd_diff": (snap.stoch_rsi_k - snap.stoch_rsi_d) / 100.0,
            "cci_norm": max(-1, min(1, snap.cci / 200.0)),
            "momentum_score": snap.momentum_score / 3.0,  # normalise -3..+3 to -1..+1
            # Volume
            "obv_trend": (snap.obv - snap.obv_ema) / (abs(snap.obv_ema) + 1e-6)
                         if snap.obv_ema != 0 else 0.0,
            # Volatility
            "atr_pct": atr_pct * 100,
            "bb_width": bb_width,
            "bb_pct_b": bb_pct_b,
            "bb_squeeze": bb_squeeze,
            # Candle structure
            "body_pct": body / hl,
            "upper_wick_pct": (highs[i] - max(opens[i], closes[i])) / hl,
            "lower_wick_pct": (min(opens[i], closes[i]) - lows[i]) / hl,
            # Time
            "hour_sin": math.sin(2 * math.pi * hour / 24),
            "hour_cos": math.cos(2 * math.pi * hour / 24),
            "dow_sin": math.sin(2 * math.pi * dow / 7),
            "dow_cos": math.cos(2 * math.pi * dow / 7),
            # Composite scores
            "trend_score": snap.trend_score / 4.0,   # normalise -4..+4 to -1..+1
            "exit_score": snap.exit_score / 5.0,      # normalise -5..+5 to -1..+1
            "signal_count": signal_count / 8.0,        # normalise 0..8 to 0..1
        }

        if include_targets and i + 6 < len(candles):
            row["target_ret_1"] = math.log(closes[i + 1] / price) if closes[i + 1] > 0 else 0
            row["target_ret_3"] = math.log(closes[i + 3] / price) if closes[i + 3] > 0 else 0
            row["target_ret_6"] = math.log(closes[i + 6] / price) if closes[i + 6] > 0 else 0

        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.fillna(0)
    return df


def get_live_feature_vector(candles: list) -> Optional[np.ndarray]:
    """
    Get the single most recent feature vector for live inference.
    Returns 1D numpy array (last row of feature matrix).
    """
    df = build_features(candles, include_targets=False)
    if df.empty:
        return None
    feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    return df[feature_cols].iloc[-1].values.astype(np.float32)


def get_sequence_for_lstm(candles: list, seq_len: int = 48) -> Optional[np.ndarray]:
    """
    Get last seq_len timesteps as 3D input for LSTM: (1, seq_len, n_features).
    """
    df = build_features(candles, include_targets=False)
    if df.empty or len(df) < seq_len:
        return None
    feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    seq = df[feature_cols].iloc[-seq_len:].values.astype(np.float32)
    return seq[np.newaxis, :, :]  # (1, seq_len, n_features)
