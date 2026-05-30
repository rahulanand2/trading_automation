"""
13-indicator Technical Analysis Suite.

Computes all indicators in one pass from raw candle data.
Returns an IndicatorSnapshot dataclass with pre-computed scores
for regime classification, entry validation, and exit monitoring.

Indicators (4 categories):
  Trend:      EMA(9/20/50/200), SuperTrend, ADX/DI+/DI-
  Momentum:   MACD, RSI, StochRSI, CCI
  Volume:     OBV, RVOL (relative volume)
  Volatility: ATR, Bollinger Bands, Keltner Channels

Composite scores:
  trend_score    (-4 to +4): net bullish/bearish trend strength
  momentum_score (-3 to +3): net momentum direction
  exit_score     (-5 to +5): health of current position
  regime_vote    (dict):     8-signal bull/bear vote for regime classification
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pandas_ta as ta

log = logging.getLogger("technical_suite")


@dataclass
class IndicatorSnapshot:
    """All indicators + composite scores at a single point in time."""
    # ── Trend ────────────────────────────────────────────────────
    ema9: float = 0.0
    ema20: float = 0.0
    ema50: float = 0.0
    ema200: float = 0.0
    supertrend: float = 0.0
    supertrend_direction: int = 0   # +1 bullish, -1 bearish
    adx: float = 0.0
    di_plus: float = 0.0
    di_minus: float = 0.0

    # ── Momentum ─────────────────────────────────────────────────
    macd_line: float = 0.0
    macd_signal: float = 0.0
    macd_hist: float = 0.0
    rsi: float = 50.0
    stoch_rsi_k: float = 50.0
    stoch_rsi_d: float = 50.0
    cci: float = 0.0

    # ── Volume ───────────────────────────────────────────────────
    obv: float = 0.0
    obv_ema: float = 0.0
    rvol: float = 1.0              # relative volume vs 20-period avg

    # ── Volatility ───────────────────────────────────────────────
    atr: float = 0.0
    bb_upper: float = 0.0
    bb_mid: float = 0.0
    bb_lower: float = 0.0
    kc_upper: float = 0.0
    kc_mid: float = 0.0
    kc_lower: float = 0.0

    # ── Price context ────────────────────────────────────────────
    close: float = 0.0
    vwap: float = 0.0

    # ── Composite scores ─────────────────────────────────────────
    trend_score: float = 0.0       # -4 to +4
    momentum_score: float = 0.0    # -3 to +3
    exit_score: float = 0.0        # -5 to +5
    regime_vote: dict = field(default_factory=dict)
    # regime_vote = {"bullish": N, "bearish": M, "signals": {...}}


def compute_all(candles: list[dict]) -> IndicatorSnapshot | None:
    """
    Compute all 13 indicators from a list of OHLCV candle dicts.

    Args:
        candles: list of dicts with keys: open, high, low, close, volume
                 (minimum ~50 candles for meaningful results, 200 ideal)

    Returns:
        IndicatorSnapshot or None if insufficient data
    """
    if len(candles) < 30:
        return None

    df = pd.DataFrame(candles)

    # Ensure numeric types
    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if df["close"].isna().all():
        return None

    snap = IndicatorSnapshot()
    snap.close = float(df["close"].iloc[-1])

    # ── Trend indicators ─────────────────────────────────────────
    _compute_emas(df, snap)
    _compute_supertrend(df, snap)
    _compute_adx(df, snap)

    # ── Momentum indicators ──────────────────────────────────────
    _compute_macd(df, snap)
    _compute_rsi(df, snap)
    _compute_stoch_rsi(df, snap)
    _compute_cci(df, snap)

    # ── Volume indicators ────────────────────────────────────────
    _compute_obv(df, snap)
    _compute_rvol(df, snap)

    # ── Volatility indicators ────────────────────────────────────
    _compute_atr(df, snap)
    _compute_bbands(df, snap)
    _compute_keltner(df, snap)

    # ── VWAP ─────────────────────────────────────────────────────
    _compute_vwap(df, snap)

    # ── Composite scores ─────────────────────────────────────────
    _compute_composite(snap)

    return snap


# ── Individual indicator computations ────────────────────────────

def _compute_emas(df: pd.DataFrame, snap: IndicatorSnapshot):
    for period, attr in [(9, "ema9"), (20, "ema20"), (50, "ema50"), (200, "ema200")]:
        if len(df) >= period:
            ema = ta.ema(df["close"], length=period)
            if ema is not None and not ema.empty:
                val = ema.iloc[-1]
                if not np.isnan(val):
                    setattr(snap, attr, float(val))


def _compute_supertrend(df: pd.DataFrame, snap: IndicatorSnapshot):
    if len(df) < 14:
        return
    try:
        st = ta.supertrend(df["high"], df["low"], df["close"], length=10, multiplier=3.0)
        if st is not None and not st.empty:
            # pandas_ta supertrend columns: SUPERT_10_3.0, SUPERTd_10_3.0, etc.
            st_cols = [c for c in st.columns if c.startswith("SUPERT_")]
            std_cols = [c for c in st.columns if c.startswith("SUPERTd_")]
            if st_cols:
                val = st[st_cols[0]].iloc[-1]
                if not np.isnan(val):
                    snap.supertrend = float(val)
            if std_cols:
                val = st[std_cols[0]].iloc[-1]
                if not np.isnan(val):
                    snap.supertrend_direction = int(val)
    except Exception:
        pass


def _compute_adx(df: pd.DataFrame, snap: IndicatorSnapshot):
    if len(df) < 20:
        return
    try:
        adx_df = ta.adx(df["high"], df["low"], df["close"], length=14)
        if adx_df is not None and not adx_df.empty:
            adx_col = next((c for c in adx_df.columns if c.startswith("ADX_")), None)
            dip_col = next((c for c in adx_df.columns if c.startswith("DMP_")), None)
            din_col = next((c for c in adx_df.columns if c.startswith("DMN_")), None)
            if adx_col:
                val = adx_df[adx_col].iloc[-1]
                if not np.isnan(val):
                    snap.adx = float(val)
            if dip_col:
                val = adx_df[dip_col].iloc[-1]
                if not np.isnan(val):
                    snap.di_plus = float(val)
            if din_col:
                val = adx_df[din_col].iloc[-1]
                if not np.isnan(val):
                    snap.di_minus = float(val)
    except Exception:
        pass


def _compute_macd(df: pd.DataFrame, snap: IndicatorSnapshot):
    if len(df) < 30:
        return
    try:
        macd_df = ta.macd(df["close"], fast=12, slow=26, signal=9)
        if macd_df is not None and not macd_df.empty:
            macd_col = next((c for c in macd_df.columns if c.startswith("MACD_")), None)
            sig_col = next((c for c in macd_df.columns if c.startswith("MACDs_")), None)
            hist_col = next((c for c in macd_df.columns if c.startswith("MACDh_")), None)
            if macd_col:
                val = macd_df[macd_col].iloc[-1]
                if not np.isnan(val):
                    snap.macd_line = float(val)
            if sig_col:
                val = macd_df[sig_col].iloc[-1]
                if not np.isnan(val):
                    snap.macd_signal = float(val)
            if hist_col:
                val = macd_df[hist_col].iloc[-1]
                if not np.isnan(val):
                    snap.macd_hist = float(val)
    except Exception:
        pass


def _compute_rsi(df: pd.DataFrame, snap: IndicatorSnapshot):
    if len(df) < 16:
        return
    try:
        rsi = ta.rsi(df["close"], length=14)
        if rsi is not None and not rsi.empty:
            val = rsi.iloc[-1]
            if not np.isnan(val):
                snap.rsi = float(val)
    except Exception:
        pass


def _compute_stoch_rsi(df: pd.DataFrame, snap: IndicatorSnapshot):
    if len(df) < 20:
        return
    try:
        srsi = ta.stochrsi(df["close"], length=14, rsi_length=14, k=3, d=3)
        if srsi is not None and not srsi.empty:
            k_col = next((c for c in srsi.columns if c.startswith("STOCHRSIk_")), None)
            d_col = next((c for c in srsi.columns if c.startswith("STOCHRSId_")), None)
            if k_col:
                val = srsi[k_col].iloc[-1]
                if not np.isnan(val):
                    snap.stoch_rsi_k = float(val)
            if d_col:
                val = srsi[d_col].iloc[-1]
                if not np.isnan(val):
                    snap.stoch_rsi_d = float(val)
    except Exception:
        pass


def _compute_cci(df: pd.DataFrame, snap: IndicatorSnapshot):
    if len(df) < 22:
        return
    try:
        cci = ta.cci(df["high"], df["low"], df["close"], length=20)
        if cci is not None and not cci.empty:
            val = cci.iloc[-1]
            if not np.isnan(val):
                snap.cci = float(val)
    except Exception:
        pass


def _compute_obv(df: pd.DataFrame, snap: IndicatorSnapshot):
    if "volume" not in df.columns:
        return
    try:
        obv = ta.obv(df["close"], df["volume"])
        if obv is not None and not obv.empty:
            val = obv.iloc[-1]
            if not np.isnan(val):
                snap.obv = float(val)
            # OBV EMA (20-period) for trend detection
            if len(obv) >= 20:
                obv_ema = ta.ema(obv, length=20)
                if obv_ema is not None and not obv_ema.empty:
                    val = obv_ema.iloc[-1]
                    if not np.isnan(val):
                        snap.obv_ema = float(val)
    except Exception:
        pass


def _compute_rvol(df: pd.DataFrame, snap: IndicatorSnapshot):
    if "volume" not in df.columns or len(df) < 21:
        return
    try:
        vol = df["volume"]
        avg_vol = vol.rolling(20).mean().iloc[-1]
        if not np.isnan(avg_vol) and avg_vol > 0:
            snap.rvol = float(vol.iloc[-1] / avg_vol)
    except Exception:
        pass


def _compute_atr(df: pd.DataFrame, snap: IndicatorSnapshot):
    if len(df) < 16:
        return
    try:
        atr = ta.atr(df["high"], df["low"], df["close"], length=14)
        if atr is not None and not atr.empty:
            val = atr.iloc[-1]
            if not np.isnan(val):
                snap.atr = float(val)
    except Exception:
        pass


def _compute_bbands(df: pd.DataFrame, snap: IndicatorSnapshot):
    if len(df) < 22:
        return
    try:
        bb = ta.bbands(df["close"], length=20, std=2.0)
        if bb is not None and not bb.empty:
            cols = bb.columns.tolist()
            bbu = next((c for c in cols if c.startswith("BBU_")), None)
            bbm = next((c for c in cols if c.startswith("BBM_")), None)
            bbl = next((c for c in cols if c.startswith("BBL_")), None)
            if bbu:
                val = bb[bbu].iloc[-1]
                if not np.isnan(val):
                    snap.bb_upper = float(val)
            if bbm:
                val = bb[bbm].iloc[-1]
                if not np.isnan(val):
                    snap.bb_mid = float(val)
            if bbl:
                val = bb[bbl].iloc[-1]
                if not np.isnan(val):
                    snap.bb_lower = float(val)
    except Exception:
        pass


def _compute_keltner(df: pd.DataFrame, snap: IndicatorSnapshot):
    if len(df) < 22:
        return
    try:
        kc = ta.kc(df["high"], df["low"], df["close"], length=20, scalar=1.5)
        if kc is not None and not kc.empty:
            cols = kc.columns.tolist()
            kcu = next((c for c in cols if c.startswith("KCU")), None)
            kcm = next((c for c in cols if c.startswith("KCB") or c.startswith("KCM")), None)
            kcl = next((c for c in cols if c.startswith("KCL")), None)
            if kcu:
                val = kc[kcu].iloc[-1]
                if not np.isnan(val):
                    snap.kc_upper = float(val)
            if kcm:
                val = kc[kcm].iloc[-1]
                if not np.isnan(val):
                    snap.kc_mid = float(val)
            if kcl:
                val = kc[kcl].iloc[-1]
                if not np.isnan(val):
                    snap.kc_lower = float(val)
    except Exception:
        pass


def _compute_vwap(df: pd.DataFrame, snap: IndicatorSnapshot):
    """Simple VWAP approximation from available OHLCV data."""
    if "volume" not in df.columns or len(df) < 2:
        return
    try:
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        cum_tp_vol = (typical_price * df["volume"]).cumsum()
        cum_vol = df["volume"].cumsum()
        last_vol = cum_vol.iloc[-1]
        if last_vol > 0:
            snap.vwap = float(cum_tp_vol.iloc[-1] / last_vol)
    except Exception:
        pass


# ── Composite scoring ────────────────────────────────────────────

def _compute_composite(snap: IndicatorSnapshot):
    """Compute trend_score, momentum_score, exit_score, and regime_vote."""
    _compute_trend_score(snap)
    _compute_momentum_score(snap)
    _compute_exit_score(snap)
    _compute_regime_vote(snap)


def _compute_trend_score(snap: IndicatorSnapshot):
    """
    Trend score (-4 to +4):
      +1 EMA9 > EMA20 (short-term uptrend)
      +1 EMA20 > EMA50 (medium-term uptrend)
      +1 SuperTrend bullish
      +1 ADX > 25 AND DI+ > DI- (strong trend, bullish)
    Negative for bearish equivalents.
    """
    score = 0.0

    # EMA alignment
    if snap.ema9 > 0 and snap.ema20 > 0:
        score += 1.0 if snap.ema9 > snap.ema20 else -1.0

    if snap.ema20 > 0 and snap.ema50 > 0:
        score += 1.0 if snap.ema20 > snap.ema50 else -1.0

    # SuperTrend
    if snap.supertrend_direction != 0:
        score += 1.0 if snap.supertrend_direction == 1 else -1.0

    # ADX trend strength
    if snap.adx > 25:
        score += 1.0 if snap.di_plus > snap.di_minus else -1.0

    snap.trend_score = score


def _compute_momentum_score(snap: IndicatorSnapshot):
    """
    Momentum score (-3 to +3):
      +1 MACD histogram > 0
      +1 RSI > 50 (bullish zone)
      +1 StochRSI K > 50 (bullish momentum)
    Negative for bearish equivalents.
    """
    score = 0.0

    if snap.macd_hist > 0:
        score += 1.0
    elif snap.macd_hist < 0:
        score -= 1.0

    if snap.rsi > 55:
        score += 1.0
    elif snap.rsi < 45:
        score -= 1.0

    if snap.stoch_rsi_k > 55:
        score += 1.0
    elif snap.stoch_rsi_k < 45:
        score -= 1.0

    snap.momentum_score = score


def _compute_exit_score(snap: IndicatorSnapshot):
    """
    Exit score (-5 to +5): health indicator for open positions.
      Positive = position healthy, negative = thesis deteriorating.

      +1/−1 trend_score direction (capped at ±2)
      +1/−1 MACD histogram direction
      +1/−1 RSI position (>50 vs <50)
      +1/−1 Price vs VWAP
      +1/−1 CCI direction (>0 vs <0)
    """
    score = 0.0

    # Trend contribution (capped)
    score += max(-2.0, min(2.0, snap.trend_score))

    # MACD hist
    if snap.macd_hist > 0:
        score += 1.0
    elif snap.macd_hist < 0:
        score -= 1.0

    # RSI
    if snap.rsi > 50:
        score += 0.5
    elif snap.rsi < 50:
        score -= 0.5

    # Price vs VWAP
    if snap.vwap > 0 and snap.close > 0:
        if snap.close > snap.vwap:
            score += 0.5
        else:
            score -= 0.5

    # CCI
    if snap.cci > 0:
        score += 0.5
    elif snap.cci < 0:
        score -= 0.5

    snap.exit_score = score


def _compute_regime_vote(snap: IndicatorSnapshot):
    """
    8-signal bull/bear vote for regime classification.

    Each signal votes bullish (+1) or bearish (-1):
      1. EMA9 > EMA20 cross
      2. Price > EMA20
      3. Price > EMA50
      4. SuperTrend bullish
      5. ADX: DI+ > DI-
      6. MACD line > signal
      7. Price > VWAP
      8. OBV > OBV_EMA (accumulation)
    """
    signals = {}
    bullish = 0
    bearish = 0

    # 1. EMA cross
    if snap.ema9 > 0 and snap.ema20 > 0:
        bull = snap.ema9 > snap.ema20
        signals["ema_cross"] = "bull" if bull else "bear"
        if bull:
            bullish += 1
        else:
            bearish += 1

    # 2. Price > EMA20
    if snap.ema20 > 0 and snap.close > 0:
        bull = snap.close > snap.ema20
        signals["price_vs_ema20"] = "bull" if bull else "bear"
        if bull:
            bullish += 1
        else:
            bearish += 1

    # 3. Price > EMA50
    if snap.ema50 > 0 and snap.close > 0:
        bull = snap.close > snap.ema50
        signals["price_vs_ema50"] = "bull" if bull else "bear"
        if bull:
            bullish += 1
        else:
            bearish += 1

    # 4. SuperTrend
    if snap.supertrend_direction != 0:
        bull = snap.supertrend_direction == 1
        signals["supertrend"] = "bull" if bull else "bear"
        if bull:
            bullish += 1
        else:
            bearish += 1

    # 5. ADX DI+/DI-
    if snap.di_plus > 0 or snap.di_minus > 0:
        bull = snap.di_plus > snap.di_minus
        signals["adx_di"] = "bull" if bull else "bear"
        if bull:
            bullish += 1
        else:
            bearish += 1

    # 6. MACD
    bull = snap.macd_line > snap.macd_signal
    signals["macd"] = "bull" if bull else "bear"
    if bull:
        bullish += 1
    else:
        bearish += 1

    # 7. Price > VWAP
    if snap.vwap > 0 and snap.close > 0:
        bull = snap.close > snap.vwap
        signals["price_vs_vwap"] = "bull" if bull else "bear"
        if bull:
            bullish += 1
        else:
            bearish += 1

    # 8. OBV trend (accumulation vs distribution)
    if snap.obv != 0 and snap.obv_ema != 0:
        bull = snap.obv > snap.obv_ema
        signals["obv_trend"] = "bull" if bull else "bear"
        if bull:
            bullish += 1
        else:
            bearish += 1

    snap.regime_vote = {
        "bullish": bullish,
        "bearish": bearish,
        "total_signals": bullish + bearish,
        "signals": signals,
    }
