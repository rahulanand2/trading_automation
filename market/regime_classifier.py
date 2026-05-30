"""
8-signal composite regime classifier.

Replaces the single-EMA regime detection with a multi-signal vote system.
Used at evaluation time for entry filtering — the hourly pair_scorer regime
is kept for routing/scoring (dual regime system).

Regime determination:
  ≥6 bullish signals → BULL_TREND
  ≥6 bearish signals → BEAR_TREND
  Otherwise           → TRANSITIONING (all entries blocked)

Safety overrides prevent false BULL classifications during actual downtrends.
"""
from __future__ import annotations

import logging

from market.technical_suite import IndicatorSnapshot, compute_all

log = logging.getLogger("regime_classifier")

# Minimum agreement for a clear regime (out of 8 signals)
# 5/8 = 62% agreement — strong consensus without over-filtering
BULL_THRESHOLD = 5
BEAR_THRESHOLD = 5


def classify_regime(candles: list[dict], pair: str = "") -> str:
    """
    Classify the current market regime from candle data.

    Args:
        candles: list of OHLCV dicts (min ~30, ideal 200)
        pair: pair name for logging

    Returns:
        "BULL_TREND", "BEAR_TREND", or "TRANSITIONING"
    """
    snap = compute_all(candles)
    if snap is None:
        return "TRANSITIONING"

    vote = snap.regime_vote
    bullish = vote.get("bullish", 0)
    bearish = vote.get("bearish", 0)
    total = vote.get("total_signals", 0)

    if total < 5:
        # Not enough signals computed — insufficient data
        return "TRANSITIONING"

    # ── Primary classification ───────────────────────────────────
    if bullish >= BULL_THRESHOLD:
        regime = "BULL_TREND"
    elif bearish >= BEAR_THRESHOLD:
        regime = "BEAR_TREND"
    else:
        regime = "TRANSITIONING"

    # ── Safety overrides ─────────────────────────────────────────
    regime = _apply_safety_overrides(snap, regime)

    log.debug(
        f"Regime {pair}: {regime} "
        f"(bull={bullish}/{total}, bear={bearish}/{total}, "
        f"trend={snap.trend_score:.1f}, mom={snap.momentum_score:.1f})"
    )
    return regime


def _apply_safety_overrides(snap: IndicatorSnapshot, regime: str) -> str:
    """
    Override weak BULL classifications when danger signals are present.
    Conservative — prefers TRANSITIONING over false BULL.
    """
    if regime == "BULL_TREND":
        signals = snap.regime_vote.get("signals", {})

        # Override 1: SuperTrend bearish → can't be BULL
        if signals.get("supertrend") == "bear":
            log.debug("Safety override: SuperTrend bearish, downgrading BULL → TRANSITIONING")
            return "TRANSITIONING"

        # Override 2: Both RSI < 45 AND MACD bearish → momentum contradiction
        if snap.rsi < 45 and snap.macd_hist < 0:
            log.debug("Safety override: RSI+MACD bearish, downgrading BULL → TRANSITIONING")
            return "TRANSITIONING"

        # Override 3: ADX < 20 → no clear trend
        if snap.adx < 20:
            log.debug("Safety override: ADX weak (<20), downgrading BULL → TRANSITIONING")
            return "TRANSITIONING"

    if regime == "BEAR_TREND":
        # Override: SuperTrend bullish → can't be BEAR
        signals = snap.regime_vote.get("signals", {})
        if signals.get("supertrend") == "bull":
            log.debug("Safety override: SuperTrend bullish, downgrading BEAR → TRANSITIONING")
            return "TRANSITIONING"

        # Override: ADX < 20 → no clear trend
        if snap.adx < 20:
            log.debug("Safety override: ADX weak (<20), downgrading BEAR → TRANSITIONING")
            return "TRANSITIONING"

    return regime


def get_entry_direction(candles: list[dict]) -> int:
    """
    Determine recommended entry direction from candle data.

    Returns:
        +1  LONG (bullish regime + positive trend)
        -1  SHORT (bearish regime + negative trend)
         0  No trade (transitioning or weak signals)
    """
    snap = compute_all(candles)
    if snap is None:
        return 0

    regime = classify_regime(candles)

    if regime == "TRANSITIONING":
        return 0

    if regime == "BULL_TREND" and snap.trend_score >= 2:
        return 1

    if regime == "BEAR_TREND" and snap.trend_score <= -2:
        return -1

    return 0


def is_transitioning(candles: list[dict]) -> bool:
    """
    Returns True if the market is in TRANSITIONING regime.
    When True, ALL entries (long AND short) should be blocked.
    """
    return classify_regime(candles) == "TRANSITIONING"
