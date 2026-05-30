"""
risk/prediction_market_risk.py — Kelly Criterion sizing for binary prediction markets.

Computes optimal position sizes for Polymarket/Kalshi binary contracts,
accounting for winner fees, liquidity, and portfolio-level exposure limits.

V2 module — does NOT modify existing risk/manager.py or risk/quant_sizing.py.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger("prediction_market_risk")

# ── Platform fee constants ────────────────────────────────────────────
POLYMARKET_WINNER_FEE = 0.02   # 2% fee on winning positions
KALSHI_WINNER_FEE = 0.0        # Kalshi fees vary; placeholder

# ── Portfolio limits ──────────────────────────────────────────────────
MAX_SINGLE_PREDICTION_PCT = 0.02    # Max 2% of portfolio per prediction market
MAX_TOTAL_PREDICTION_PCT = 0.20     # Max 20% total prediction market exposure
DAILY_PREDICTION_BUDGET_PCT = 0.05  # Max 5% of portfolio per day on predictions
MIN_ORDERBOOK_DEPTH_USD = 5_000.0   # Reject if depth < $5K on trading side
MIN_ESTIMATED_PROB = 0.05           # Reject obvious noise (<5% edge)
MAX_ESTIMATED_PROB = 0.95           # Reject if too confident (>95%)


@dataclass
class PredictionSizing:
    """Result of Kelly sizing for a prediction market trade."""
    kelly_full: float           # Full Kelly fraction
    kelly_half: float           # Half-Kelly (conservative)
    recommended_size_pct: float # Recommended allocation as % of portfolio
    recommended_size_usd: float # Recommended USD size
    approved: bool
    rejection_reason: str = ""
    edge_pct: float = 0.0      # Estimated edge (estimated_prob - market_price)
    expected_value: float = 0.0 # Expected value per dollar risked


class PredictionMarketRisk:
    """Kelly Criterion-based risk management for binary prediction markets.

    Usage:
        pmr = PredictionMarketRisk(portfolio_value=10_000.0)
        sizing = pmr.kelly_binary(estimated_prob=0.65, market_price=0.50)
        limits = pmr.check_prediction_limits(current_exposure=500.0, proposed_size=200.0)
    """

    def __init__(
        self,
        portfolio_value: float = 10_000.0,
        winner_fee: float = POLYMARKET_WINNER_FEE,
        max_single_pct: float = MAX_SINGLE_PREDICTION_PCT,
        max_total_pct: float = MAX_TOTAL_PREDICTION_PCT,
        daily_budget_pct: float = DAILY_PREDICTION_BUDGET_PCT,
        min_depth_usd: float = MIN_ORDERBOOK_DEPTH_USD,
    ):
        self.portfolio_value = portfolio_value
        self.winner_fee = winner_fee
        self.max_single_pct = max_single_pct
        self.max_total_pct = max_total_pct
        self.daily_budget_pct = daily_budget_pct
        self.min_depth_usd = min_depth_usd

    def update_portfolio_value(self, value: float) -> None:
        """Update portfolio value for limit calculations."""
        self.portfolio_value = value

    def kelly_binary(
        self,
        estimated_prob: float,
        market_price: float,
        platform: str = "polymarket",
    ) -> float:
        """Compute half-Kelly fraction for a binary prediction market position.

        Args:
            estimated_prob: Our estimated probability of YES outcome (0.0-1.0).
            market_price: Current market YES price (0.0-1.0).
            platform: "polymarket" or "kalshi" (affects winner fee).

        Returns:
            Half-Kelly fraction (0.0-1.0). Negative means don't trade.
        """
        if market_price <= 0.0 or market_price >= 1.0:
            return 0.0
        if estimated_prob <= MIN_ESTIMATED_PROB or estimated_prob >= MAX_ESTIMATED_PROB:
            return 0.0

        # Payout odds: buying YES at price p pays 1/p - 1 on win
        b = (1.0 / market_price) - 1.0

        # Account for winner fee (reduces effective payout)
        fee = self.winner_fee if platform == "polymarket" else KALSHI_WINNER_FEE
        b_after_fee = b * (1.0 - fee)

        # Kelly: f* = (p * b - q) / b where p = estimated_prob, q = 1 - p
        q = 1.0 - estimated_prob
        kelly_full = (estimated_prob * b_after_fee - q) / b_after_fee

        # Half-Kelly for conservatism
        half_kelly = max(0.0, kelly_full / 2.0)
        return half_kelly

    def size_prediction_trade(
        self,
        estimated_prob: float,
        market_price: float,
        orderbook_depth_usd: float = 0.0,
        current_prediction_exposure: float = 0.0,
        todays_prediction_spent: float = 0.0,
        platform: str = "polymarket",
    ) -> PredictionSizing:
        """Full sizing recommendation for a prediction market trade.

        Combines Kelly criterion with portfolio limits, liquidity checks,
        and daily budget constraints.

        Returns:
            PredictionSizing with approval status and recommended size.
        """
        # Kelly sizing
        kelly_half = self.kelly_binary(estimated_prob, market_price, platform)
        kelly_full_raw = kelly_half * 2.0  # Reconstruct for reporting

        if kelly_half <= 0.0:
            return PredictionSizing(
                kelly_full=kelly_full_raw, kelly_half=0.0,
                recommended_size_pct=0.0, recommended_size_usd=0.0,
                approved=False, rejection_reason="NO_EDGE",
                edge_pct=estimated_prob - market_price,
            )

        # Liquidity check
        if orderbook_depth_usd > 0 and orderbook_depth_usd < self.min_depth_usd:
            return PredictionSizing(
                kelly_full=kelly_full_raw, kelly_half=kelly_half,
                recommended_size_pct=0.0, recommended_size_usd=0.0,
                approved=False,
                rejection_reason=f"LOW_LIQUIDITY (depth=${orderbook_depth_usd:,.0f} < ${self.min_depth_usd:,.0f})",
                edge_pct=estimated_prob - market_price,
            )

        # Size as % of portfolio (capped at single-position limit)
        size_pct = min(kelly_half, self.max_single_pct)
        size_usd = size_pct * self.portfolio_value

        # Check total prediction exposure limit
        limit_check = self.check_prediction_limits(
            current_prediction_exposure, size_usd,
        )
        if not limit_check["approved"]:
            return PredictionSizing(
                kelly_full=kelly_full_raw, kelly_half=kelly_half,
                recommended_size_pct=size_pct, recommended_size_usd=0.0,
                approved=False, rejection_reason=limit_check["reason"],
                edge_pct=estimated_prob - market_price,
            )

        # Check daily budget
        budget = self.daily_budget_remaining(todays_prediction_spent)
        if size_usd > budget:
            if budget <= 0:
                return PredictionSizing(
                    kelly_full=kelly_full_raw, kelly_half=kelly_half,
                    recommended_size_pct=size_pct, recommended_size_usd=0.0,
                    approved=False, rejection_reason="DAILY_BUDGET_EXHAUSTED",
                    edge_pct=estimated_prob - market_price,
                )
            size_usd = budget
            size_pct = size_usd / self.portfolio_value

        # Expected value per dollar
        fee = self.winner_fee if platform == "polymarket" else KALSHI_WINNER_FEE
        payout_per_dollar = (1.0 / market_price) * (1.0 - fee)
        ev = estimated_prob * payout_per_dollar - 1.0

        return PredictionSizing(
            kelly_full=kelly_full_raw,
            kelly_half=kelly_half,
            recommended_size_pct=size_pct,
            recommended_size_usd=round(size_usd, 2),
            approved=True,
            edge_pct=round(estimated_prob - market_price, 4),
            expected_value=round(ev, 4),
        )

    def check_prediction_limits(
        self,
        current_exposure: float,
        proposed_size: float,
    ) -> dict:
        """Check if a proposed prediction trade fits within portfolio limits.

        Returns:
            {"approved": bool, "reason": str, "remaining_capacity": float}
        """
        max_total = self.portfolio_value * self.max_total_pct
        max_single = self.portfolio_value * self.max_single_pct
        remaining = max_total - current_exposure

        if proposed_size > max_single:
            return {
                "approved": False,
                "reason": f"EXCEEDS_SINGLE_LIMIT (${proposed_size:,.0f} > ${max_single:,.0f})",
                "remaining_capacity": remaining,
            }

        if current_exposure + proposed_size > max_total:
            return {
                "approved": False,
                "reason": f"EXCEEDS_TOTAL_LIMIT (${current_exposure + proposed_size:,.0f} > ${max_total:,.0f})",
                "remaining_capacity": max(0, remaining),
            }

        return {
            "approved": True,
            "reason": "",
            "remaining_capacity": remaining - proposed_size,
        }

    def daily_budget_remaining(self, todays_spent: float) -> float:
        """How much prediction market budget remains for today.

        Returns:
            Remaining USD budget (can be 0 or negative if overspent).
        """
        daily_limit = self.portfolio_value * self.daily_budget_pct
        return max(0.0, daily_limit - todays_spent)
