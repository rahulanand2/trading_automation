"""Advanced quantitative position sizing — Kelly Criterion, VaR/CVaR,
regime-aware scaling, drawdown-based scaling, and portfolio heat management.

Integrates with the existing TradeBrain and PaperPortfolio to provide
optimal position sizes based on statistical edge measurement.
"""
from __future__ import annotations

import logging
import math
import numpy as np
from dataclasses import dataclass, field
from collections import deque

log = logging.getLogger("quant_sizing")


@dataclass
class SizingRecommendation:
    """Output of the quant sizing engine."""
    kelly_fraction: float = 0.0      # Raw Kelly optimal fraction
    half_kelly_gbp: float = 0.0      # Half-Kelly sized in GBP (conservative)
    var_95_gbp: float = 0.0          # 95% VaR of current portfolio
    cvar_95_gbp: float = 0.0         # Conditional VaR (expected shortfall)
    regime_mult: float = 1.0         # Regime-based multiplier
    drawdown_mult: float = 1.0       # Drawdown-based multiplier
    heat_mult: float = 1.0           # Portfolio heat multiplier
    final_mult: float = 1.0          # Combined multiplier (all factors)
    reason: str = ""


class QuantSizer:
    """Combines Kelly Criterion, VaR, regime scaling, drawdown scaling,
    and portfolio heat into a single sizing recommendation."""

    # Regime multipliers — trade bigger in favorable regimes
    REGIME_MULTS = {
        "BULL_TREND": 1.2,
        "LOW_VOL_RANGE": 0.8,
        "HIGH_VOL_CHOP": 0.5,
        "BEAR_TREND": 0.6,
        "TRANSITIONING": 0.7,
    }

    def __init__(
        self,
        max_portfolio_heat: float = 0.25,   # Max 25% of portfolio at risk
        var_confidence: float = 0.95,       # VaR confidence level
        max_var_pct: float = 0.05,          # Max 5% portfolio VaR
        drawdown_scale_start: float = 0.05, # Start scaling at 5% DD
        drawdown_scale_max: float = 0.15,   # Min multiplier at 15% DD
        min_trades_for_kelly: int = 20,     # Need 20+ trades for Kelly
    ) -> None:
        self._max_heat = max_portfolio_heat
        self._var_conf = var_confidence
        self._max_var_pct = max_var_pct
        self._dd_start = drawdown_scale_start
        self._dd_max = drawdown_scale_max
        self._min_kelly_trades = min_trades_for_kelly
        # Rolling P&L history for VaR calculation
        self._pnl_history: deque[float] = deque(maxlen=500)

    def record_pnl(self, pnl_pct: float) -> None:
        """Record a trade P&L percentage for VaR calculation."""
        self._pnl_history.append(pnl_pct)

    # ── Kelly Criterion ──────────────────────────────────────────────

    def kelly_fraction(self, win_rate: float, avg_win: float, avg_loss: float) -> float:
        """Calculate Kelly Criterion optimal fraction.

        Formula: f* = (p * b - q) / b
        where p = win probability, q = 1-p, b = avg_win/avg_loss ratio

        Returns:
            Optimal fraction of capital to risk (0.0 if negative edge).
        """
        if avg_loss == 0 or win_rate <= 0 or win_rate >= 1:
            return 0.0
        b = abs(avg_win / avg_loss)  # Win/loss ratio
        p = win_rate
        q = 1.0 - p
        kelly = (p * b - q) / b
        # Clamp: never negative, never more than 25%
        return max(0.0, min(kelly, 0.25))

    def half_kelly_size(
        self, portfolio_value: float, win_rate: float,
        avg_win: float, avg_loss: float,
    ) -> float:
        """Half-Kelly position size in GBP (industry standard: half Kelly for safety).

        Returns:
            Recommended position size in GBP.
        """
        f = self.kelly_fraction(win_rate, avg_win, avg_loss)
        return portfolio_value * f * 0.5  # Half Kelly

    # ── Value at Risk ────────────────────────────────────────────────

    def calculate_var(self, confidence: float = 0.95) -> float:
        """Historical VaR as a percentage of portfolio.

        Returns:
            VaR as a negative percentage (e.g., -0.03 = 3% loss).
        """
        if len(self._pnl_history) < 10:
            return 0.0
        pnls = sorted(self._pnl_history)
        idx = int((1 - confidence) * len(pnls))
        idx = max(0, min(idx, len(pnls) - 1))
        return pnls[idx]

    def calculate_cvar(self, confidence: float = 0.95) -> float:
        """Conditional VaR (Expected Shortfall) — average loss beyond VaR.

        Returns:
            CVaR as a negative percentage.
        """
        if len(self._pnl_history) < 10:
            return 0.0
        pnls = sorted(self._pnl_history)
        cutoff = int((1 - confidence) * len(pnls))
        cutoff = max(1, cutoff)
        tail = pnls[:cutoff]
        return sum(tail) / len(tail) if tail else 0.0

    # ── Regime-aware scaling ─────────────────────────────────────────

    def regime_multiplier(self, regime: str) -> float:
        """Get position size multiplier based on market regime."""
        return self.REGIME_MULTS.get(regime, 1.0)

    # ── Drawdown-based scaling ───────────────────────────────────────

    def drawdown_multiplier(self, current_drawdown_pct: float) -> float:
        """Scale position size down as drawdown increases.

        Linear scaling from 1.0 at dd_start to 0.3 at dd_max.
        Below dd_start: no reduction. Above dd_max: minimum 0.3x.
        """
        if current_drawdown_pct <= self._dd_start:
            return 1.0
        if current_drawdown_pct >= self._dd_max:
            return 0.3
        # Linear interpolation
        progress = (current_drawdown_pct - self._dd_start) / (self._dd_max - self._dd_start)
        return 1.0 - progress * 0.7  # 1.0 → 0.3

    # ── Portfolio heat ───────────────────────────────────────────────

    def portfolio_heat(
        self, open_positions: list[dict], portfolio_value: float
    ) -> float:
        """Calculate current portfolio heat (total capital at risk).

        Heat = sum of (position_size * stop_loss_distance) / portfolio_value
        """
        if portfolio_value <= 0:
            return 0.0
        total_risk = 0.0
        for pos in open_positions:
            size = pos.get("size_gbp", 0)
            entry = pos.get("entry_price", 0)
            sl = pos.get("stop_loss", 0)
            if entry > 0 and sl > 0:
                sl_dist = abs(entry - sl) / entry
                total_risk += size * sl_dist
        return total_risk / portfolio_value

    def heat_multiplier(
        self, open_positions: list[dict], portfolio_value: float
    ) -> float:
        """Scale position size based on portfolio heat.

        If heat exceeds max, reduce proportionally. If heat is low, allow full size.
        """
        heat = self.portfolio_heat(open_positions, portfolio_value)
        if heat <= 0:
            return 1.0
        remaining = max(0.0, self._max_heat - heat)
        if remaining <= 0:
            return 0.0  # Portfolio fully heated — no new positions
        return min(1.0, remaining / (self._max_heat * 0.5))

    # ── Combined recommendation ──────────────────────────────────────

    def recommend(
        self,
        portfolio_value: float,
        base_size_gbp: float,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        regime: str,
        current_drawdown_pct: float,
        open_positions: list[dict],
        total_trades: int = 0,
    ) -> SizingRecommendation:
        """Produce a comprehensive sizing recommendation combining all factors.

        Args:
            portfolio_value: Current total portfolio value in GBP.
            base_size_gbp: The base position size from existing logic.
            win_rate: Historical win rate (0-1).
            avg_win: Average winning trade P&L in GBP.
            avg_loss: Average losing trade P&L in GBP (negative).
            regime: Current market regime string.
            current_drawdown_pct: Current drawdown from peak (0-1).
            open_positions: List of open position dicts with size_gbp, entry_price, stop_loss.
            total_trades: Number of historical trades.

        Returns:
            SizingRecommendation with all multipliers and final recommendation.
        """
        rec = SizingRecommendation()

        # Kelly
        if total_trades >= self._min_kelly_trades and avg_loss != 0:
            rec.kelly_fraction = self.kelly_fraction(win_rate, avg_win, avg_loss)
            rec.half_kelly_gbp = self.half_kelly_size(
                portfolio_value, win_rate, avg_win, avg_loss
            )

        # VaR
        rec.var_95_gbp = self.calculate_var(self._var_conf) * portfolio_value
        rec.cvar_95_gbp = self.calculate_cvar(self._var_conf) * portfolio_value

        # Regime
        rec.regime_mult = self.regime_multiplier(regime)

        # Drawdown
        rec.drawdown_mult = self.drawdown_multiplier(current_drawdown_pct)

        # Heat
        rec.heat_mult = self.heat_multiplier(open_positions, portfolio_value)

        # Combined multiplier
        rec.final_mult = rec.regime_mult * rec.drawdown_mult * rec.heat_mult

        # If Kelly is available and suggests smaller size, respect it
        if rec.half_kelly_gbp > 0 and total_trades >= self._min_kelly_trades:
            kelly_mult = min(1.0, rec.half_kelly_gbp / base_size_gbp) if base_size_gbp > 0 else 1.0
            rec.final_mult *= kelly_mult

        # VaR gate: if adding this position would breach VaR limit, reduce
        current_var_pct = abs(self.calculate_var(self._var_conf))
        if current_var_pct > self._max_var_pct and len(self._pnl_history) >= 20:
            var_penalty = self._max_var_pct / current_var_pct
            rec.final_mult *= var_penalty
            rec.reason += f"VaR_breach({current_var_pct:.1%}>{self._max_var_pct:.1%}) "

        # Clamp final multiplier
        rec.final_mult = max(0.1, min(rec.final_mult, 2.0))

        reasons = []
        if rec.regime_mult != 1.0:
            reasons.append(f"regime={regime}({rec.regime_mult:.1f}x)")
        if rec.drawdown_mult < 1.0:
            reasons.append(f"dd_scale({rec.drawdown_mult:.2f}x)")
        if rec.heat_mult < 1.0:
            reasons.append(f"heat({rec.heat_mult:.2f}x)")
        if rec.kelly_fraction > 0:
            reasons.append(f"kelly={rec.kelly_fraction:.3f}")
        rec.reason = " ".join(reasons) if reasons else "nominal"

        return rec

    def summary(self) -> dict:
        """Return current state for logging/dashboard."""
        var = self.calculate_var()
        cvar = self.calculate_cvar()
        return {
            "pnl_samples": len(self._pnl_history),
            "var_95_pct": round(var * 100, 2) if var else 0,
            "cvar_95_pct": round(cvar * 100, 2) if cvar else 0,
        }
