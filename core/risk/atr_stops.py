"""ATRStopCalculator — volatility-adaptive stop-loss and take-profit levels.

Replaces fixed-percentage SL/TP (e.g. 3%/9%) with ATR-based levels that
respect each pair's actual price movement range:

  - High-volatility pairs (ATR% = 5%) → wider stops to avoid noise exits
  - Low-volatility pairs (ATR% = 0.5%) → tighter stops for capital efficiency

The calculator uses the 14-period ATR from the candle-based indicator snapshot,
expressed as a percentage of the current price (ATR%).

Key design choices (conservative — CLAUDE.md Rule 5):
  - Hard min/max bounds on SL and TP percentages
  - Minimum R:R ratio enforced (default 2:1)
  - Falls back to fixed config values if ATR unavailable
  - ATR multipliers tuned conservatively: SL = 1.5× ATR, TP = SL × R:R

Thread-safe. No external dependencies.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger("atr_stops")


@dataclass
class StopLevels:
    """Computed stop-loss and take-profit parameters for a single trade."""

    sl_pct: float          # Stop-loss distance as decimal (e.g. 0.03 = 3%)
    tp_pct: float          # Take-profit distance as decimal (e.g. 0.09 = 9%)
    sl_price: float        # Absolute SL price
    tp_price: float        # Absolute TP price
    atr_pct: float         # ATR as % of price (for logging)
    source: str            # "atr" or "fixed" — how levels were determined
    rr_ratio: float        # Actual risk:reward ratio (tp_pct / sl_pct)


class ATRStopCalculator:
    """Compute per-pair ATR-based SL/TP levels.

    Usage:
        calc = ATRStopCalculator()
        levels = calc.compute(
            entry_price=2000.0, direction=1,
            atr=50.0, close=2000.0,
        )
        # levels.sl_pct, levels.tp_pct, levels.sl_price, levels.tp_price
    """

    # ATR multipliers — v15: wider stops to avoid noise exits, higher R:R for profit
    SL_ATR_MULT = 2.0     # v15: 1.5→2.0 — SL = 2.0× ATR distance (fewer noise exits)
    TP_MIN_RR = 2.5       # v15: 2.0→2.5 — minimum reward-to-risk ratio (more profit per win)

    # Hard bounds — v15: wider ranges for crypto volatility
    MIN_SL_PCT = 0.008    # v15: 0.5%→0.8% — avoid micro-stops that get clipped by fees
    MAX_SL_PCT = 0.060    # v15: 5%→6% — give high-vol pairs more room
    MIN_TP_PCT = 0.020    # v15: 1%→2% — minimum TP must exceed fee drag
    MAX_TP_PCT = 0.150    # v15: 10%→15% — let winners run further

    # Fallback fixed values (used when ATR unavailable)
    DEFAULT_SL_PCT = 0.030  # 3%
    DEFAULT_TP_PCT = 0.090  # 9%

    def __init__(
        self,
        sl_atr_mult: float = 1.5,
        tp_min_rr: float = 2.0,
        min_sl_pct: float = 0.005,
        max_sl_pct: float = 0.050,
        min_tp_pct: float = 0.010,
        max_tp_pct: float = 0.100,
        default_sl_pct: float = 0.030,
        default_tp_pct: float = 0.090,
    ) -> None:
        self.SL_ATR_MULT = sl_atr_mult
        self.TP_MIN_RR = tp_min_rr
        self.MIN_SL_PCT = min_sl_pct
        self.MAX_SL_PCT = max_sl_pct
        self.MIN_TP_PCT = min_tp_pct
        self.MAX_TP_PCT = max_tp_pct
        self.DEFAULT_SL_PCT = default_sl_pct
        self.DEFAULT_TP_PCT = default_tp_pct

    def compute(
        self,
        entry_price: float,
        direction: int,
        atr: Optional[float] = None,
        close: Optional[float] = None,
        fallback_sl_pct: Optional[float] = None,
        fallback_tp_pct: Optional[float] = None,
    ) -> StopLevels:
        """Compute ATR-based SL/TP levels for a trade.

        Args:
            entry_price: The fill price for the position.
            direction: 1 for long, -1 for short.
            atr: 14-period ATR value (absolute, e.g. $50 for ETH at $2000).
                 If None, falls back to fixed percentages.
            close: Current close price (used to compute ATR%). If None, uses
                   entry_price.
            fallback_sl_pct: SL % to use if ATR unavailable (default 3%).
            fallback_tp_pct: TP % to use if ATR unavailable (default 9%).

        Returns:
            StopLevels with computed SL/TP prices and percentages.
        """
        ref_price = close if close and close > 0 else entry_price
        fb_sl = fallback_sl_pct if fallback_sl_pct is not None else self.DEFAULT_SL_PCT
        fb_tp = fallback_tp_pct if fallback_tp_pct is not None else self.DEFAULT_TP_PCT

        # No ATR data → use fixed fallback
        if atr is None or atr <= 0 or ref_price <= 0:
            return self._make_levels(entry_price, direction, fb_sl, fb_tp,
                                     atr_pct=0.0, source="fixed")

        # ATR as percentage of price
        atr_pct = atr / ref_price

        # SL distance = SL_ATR_MULT × ATR%
        sl_pct = atr_pct * self.SL_ATR_MULT

        # Clamp SL to bounds
        sl_pct = max(self.MIN_SL_PCT, min(self.MAX_SL_PCT, sl_pct))

        # TP distance = SL × minimum R:R
        tp_pct = sl_pct * self.TP_MIN_RR

        # Clamp TP to bounds
        tp_pct = max(self.MIN_TP_PCT, min(self.MAX_TP_PCT, tp_pct))

        # If clamping TP would break R:R, adjust SL down
        actual_rr = tp_pct / sl_pct if sl_pct > 0 else 0
        if actual_rr < self.TP_MIN_RR and tp_pct >= self.MAX_TP_PCT:
            # TP is at max, need to reduce SL to maintain R:R
            sl_pct = tp_pct / self.TP_MIN_RR
            sl_pct = max(self.MIN_SL_PCT, sl_pct)

        return self._make_levels(entry_price, direction, sl_pct, tp_pct,
                                 atr_pct=atr_pct, source="atr")

    def _make_levels(
        self,
        entry_price: float,
        direction: int,
        sl_pct: float,
        tp_pct: float,
        atr_pct: float,
        source: str,
    ) -> StopLevels:
        """Build StopLevels from SL/TP percentages and direction."""
        if direction == 1:  # LONG
            sl_price = entry_price * (1 - sl_pct)
            tp_price = entry_price * (1 + tp_pct)
        else:  # SHORT
            sl_price = entry_price * (1 + sl_pct)
            tp_price = entry_price * (1 - tp_pct)

        rr_ratio = tp_pct / sl_pct if sl_pct > 0 else 0.0

        return StopLevels(
            sl_pct=sl_pct,
            tp_pct=tp_pct,
            sl_price=sl_price,
            tp_price=tp_price,
            atr_pct=atr_pct,
            source=source,
            rr_ratio=rr_ratio,
        )
