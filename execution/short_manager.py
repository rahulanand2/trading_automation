"""
SHORT entry validation gate.

6-check confirmation system for SHORT entries. Requires 4/6 checks passing
PLUS BEAR regime AND ADX > 20 (trending strongly enough to short).

Checks:
  1. SuperTrend bearish
  2. MACD histogram < 0
  3. RSI < 50
  4. Price < VWAP
  5. OBV distribution (OBV < OBV_EMA)
  6. StochRSI bearish (K < 50)

This module is stateless — call validate_short_entry() per evaluation.
"""
from __future__ import annotations

import logging
from typing import Tuple

from market.technical_suite import IndicatorSnapshot

log = logging.getLogger("short_manager")

MIN_CHECKS_PASSING = 4
MIN_ADX_FOR_SHORT = 20.0


def validate_short_entry(
    snap: IndicatorSnapshot,
    pair: str = "",
) -> Tuple[bool, str, float]:
    """
    Validate whether a SHORT entry is safe.

    Args:
        snap: IndicatorSnapshot from technical_suite.compute_all()
        pair: pair name for logging

    Returns:
        (allowed, reason, confidence)
        - allowed: True if SHORT is permitted
        - reason: human-readable explanation
        - confidence: 0.0-1.0 (checks_passing / 6)
    """
    checks = {}

    # Check 1: SuperTrend bearish
    checks["supertrend"] = snap.supertrend_direction == -1

    # Check 2: MACD histogram negative
    checks["macd_hist"] = snap.macd_hist < 0

    # Check 3: RSI < 50 (bearish zone)
    checks["rsi_below_50"] = snap.rsi < 50

    # Check 4: Price < VWAP
    checks["price_below_vwap"] = (
        snap.vwap > 0 and snap.close > 0 and snap.close < snap.vwap
    )

    # Check 5: OBV distribution (OBV below its EMA = selling pressure)
    checks["obv_distribution"] = (
        snap.obv != 0 and snap.obv_ema != 0 and snap.obv < snap.obv_ema
    )

    # Check 6: StochRSI bearish (K < 50)
    checks["stoch_rsi_bearish"] = snap.stoch_rsi_k < 50

    passing = sum(1 for v in checks.values() if v)
    confidence = passing / 6.0

    # ── Gate 1: Minimum checks ───────────────────────────────────
    if passing < MIN_CHECKS_PASSING:
        failed = [k for k, v in checks.items() if not v]
        reason = f"Only {passing}/6 SHORT checks pass (need {MIN_CHECKS_PASSING}). Failed: {failed}"
        log.info(f"SHORT blocked {pair}: {reason}")
        return False, reason, confidence

    # ── Gate 2: Must be in BEAR regime (from regime_vote) ────────
    vote = snap.regime_vote
    bearish_count = vote.get("bearish", 0)
    bullish_count = vote.get("bullish", 0)
    if bearish_count <= bullish_count:
        reason = f"Not bearish regime (bull={bullish_count}, bear={bearish_count})"
        log.info(f"SHORT blocked {pair}: {reason}")
        return False, reason, confidence

    # ── Gate 3: ADX strong enough to short ───────────────────────
    if snap.adx < MIN_ADX_FOR_SHORT:
        reason = f"ADX too low for SHORT ({snap.adx:.1f} < {MIN_ADX_FOR_SHORT})"
        log.info(f"SHORT blocked {pair}: {reason}")
        return False, reason, confidence

    # All gates passed
    passed = [k for k, v in checks.items() if v]
    reason = f"{passing}/6 checks pass: {passed}"
    log.info(f"SHORT allowed {pair}: {reason}, confidence={confidence:.2f}")
    return True, reason, confidence
