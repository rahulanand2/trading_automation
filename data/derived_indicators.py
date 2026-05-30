"""
data/derived_indicators.py — Derived indicators for prediction markets and alt data.

Extends existing market/technical_suite.py with indicators specific to
prediction markets, orderbook analysis, and alternative data.

V2 module — does NOT modify existing technical_suite.py.
"""
from __future__ import annotations

import logging
import math
from typing import Optional

log = logging.getLogger("derived_indicators")


def orderbook_imbalance(orderbook: dict) -> float:
    """Compute bid/ask volume imbalance ratio.

    A ratio > 0.5 means more buy pressure, < 0.5 means more sell pressure.

    Args:
        orderbook: Dict with keys "bids" and "asks", each a list of
                   [price, size] pairs. Or "bid_volume" and "ask_volume" floats.

    Returns:
        Imbalance ratio 0.0-1.0 (0.5 = balanced).
    """
    bid_vol = orderbook.get("bid_volume", 0)
    ask_vol = orderbook.get("ask_volume", 0)

    # If raw bids/asks provided, sum volumes
    if not bid_vol and "bids" in orderbook:
        bid_vol = sum(float(level[1]) for level in orderbook["bids"])
    if not ask_vol and "asks" in orderbook:
        ask_vol = sum(float(level[1]) for level in orderbook["asks"])

    total = bid_vol + ask_vol
    if total == 0:
        return 0.5  # No data = neutral
    return bid_vol / total


def price_momentum(price_history: list[float], window: int = 10) -> float:
    """Compute recent price momentum over a window.

    Returns the percentage change over the last `window` prices.
    Positive = upward momentum, negative = downward.

    Args:
        price_history: List of prices (oldest first).
        window: Number of periods to look back.

    Returns:
        Momentum as decimal (e.g. 0.02 = +2% momentum).
    """
    if len(price_history) < 2:
        return 0.0

    effective_window = min(window, len(price_history))
    start_price = price_history[-effective_window]
    end_price = price_history[-1]

    if start_price == 0:
        return 0.0
    return (end_price - start_price) / start_price


def volume_spike_detector(
    volume_history: list[float],
    threshold: float = 2.0,
    window: int = 20,
) -> bool:
    """Detect if current volume is a spike relative to recent average.

    Args:
        volume_history: List of volume values (oldest first).
        threshold: Spike multiplier (2.0 = 2x average).
        window: Lookback window for average calculation.

    Returns:
        True if latest volume > threshold * average.
    """
    if len(volume_history) < 2:
        return False

    effective_window = min(window, len(volume_history) - 1)
    recent = volume_history[-(effective_window + 1):-1]  # Exclude latest
    if not recent:
        return False

    avg_vol = sum(recent) / len(recent)
    if avg_vol == 0:
        return False

    current_vol = volume_history[-1]
    return current_vol > threshold * avg_vol


def implied_probability_from_price(yes_price: float) -> float:
    """Convert a prediction market YES price to implied probability.

    In a binary prediction market, the YES price directly represents
    the market's implied probability (assuming no fee).

    Args:
        yes_price: Current YES share price (0.0-1.0).

    Returns:
        Implied probability (0.0-1.0). Clamped to valid range.
    """
    return max(0.0, min(1.0, yes_price))


def get_fear_greed() -> dict:
    """Get the current Fear & Greed index.

    TODO (Phase 3+):
    - Aggregate multiple sentiment signals:
      * Crypto Fear & Greed Index (alternative.me API)
      * VIX level (CBOE)
      * Put/Call ratio
      * Market breadth
      * Social sentiment volume
    - Return composite score 0-100 with label

    Returns:
        Placeholder dict with neutral values.
    """
    return {
        "score": 50,
        "label": "NEUTRAL",
        "components": {
            "crypto_fg": None,  # Will be from alternative.me API
            "vix": None,        # Will be from market data
            "put_call": None,   # Will be from options data
            "social": None,     # Will be from social feed
        },
        "note": "Placeholder — real data sources not yet connected",
    }


def compute_rsi(prices: list[float], period: int = 14) -> float:
    """Standalone RSI calculation for use outside technical_suite.

    Useful for prediction market price series which don't go through
    the existing OHLCV pipeline.

    Args:
        prices: List of prices (oldest first).
        period: RSI lookback period.

    Returns:
        RSI value 0-100, or 50 if insufficient data.
    """
    if len(prices) < period + 1:
        return 50.0

    changes = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    recent = changes[-period:]

    gains = [c for c in recent if c > 0]
    losses = [-c for c in recent if c < 0]

    avg_gain = sum(gains) / period if gains else 0
    avg_loss = sum(losses) / period if losses else 0

    if avg_loss == 0:
        return 50.0 if avg_gain == 0 else 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))
