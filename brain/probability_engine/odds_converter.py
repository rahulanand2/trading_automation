"""
brain/probability_engine/odds_converter.py — Odds format conversion utilities.

Converts between Betfair decimal odds, Polymarket prices, American odds,
and implied probabilities. Used throughout the arbitrage detection system.

V2 module — part of the Probability Engine.
"""
from __future__ import annotations


class OddsConverter:
    """Utility for converting between different odds formats.

    All internal calculations use implied probability (0.0-1.0).
    Platform-specific formats are converted at the boundary.

    Usage:
        prob = OddsConverter.decimal_to_probability(2.50)  # → 0.40
        odds = OddsConverter.probability_to_decimal(0.40)  # → 2.50
        overround = OddsConverter.calculate_overround([0.55, 0.48])  # → 1.03
    """

    @staticmethod
    def decimal_to_probability(decimal_odds: float) -> float:
        """Convert Betfair decimal odds to implied probability.

        Betfair decimal odds represent total return per £1 staked.
        Back odds of 2.0 = evens = 50% probability.
        Back odds of 1.5 = 66.7% probability.

        Args:
            decimal_odds: Betfair decimal odds (must be > 1.0).

        Returns:
            Implied probability (0.0-1.0). Returns 1.0 for odds <= 1.0.
        """
        if decimal_odds <= 1.0:
            return 1.0
        return 1.0 / decimal_odds

    @staticmethod
    def probability_to_decimal(probability: float) -> float:
        """Convert implied probability to Betfair decimal odds.

        Args:
            probability: Probability (0.0-1.0).

        Returns:
            Betfair decimal odds, clamped to [1.01, 1000.0].
        """
        if probability <= 0.0:
            return 1000.0
        if probability >= 1.0:
            return 1.01
        return max(1.01, min(1000.0, 1.0 / probability))

    @staticmethod
    def polymarket_price_to_probability(yes_price: float) -> float:
        """Convert Polymarket YES price to implied probability.

        On Polymarket, the YES price IS the probability.
        $0.65 YES = 65% implied probability.

        Args:
            yes_price: Polymarket YES token price ($0.01-$0.99).

        Returns:
            Implied probability (0.0-1.0).
        """
        return max(0.0, min(1.0, yes_price))

    @staticmethod
    def opinion_price_to_probability(price: float) -> float:
        """Convert Opinion.Trade price to implied probability.

        Similar to Polymarket — price is probability.

        Args:
            price: Opinion.Trade market price.

        Returns:
            Implied probability (0.0-1.0).
        """
        return max(0.0, min(1.0, price))

    @staticmethod
    def calculate_overround(probabilities: list[float]) -> float:
        """Calculate the overround (sum of implied probabilities).

        For fair odds, overround = 1.0 exactly.
        Overround > 1.0 = bookmaker margin / exchange spread.
        Overround < 1.0 = arbitrage opportunity (buy all outcomes cheaply).

        Args:
            probabilities: List of implied probabilities for all outcomes.

        Returns:
            Sum of probabilities. 1.0 = fair, >1.0 = overround, <1.0 = underround.
        """
        return sum(probabilities)

    @staticmethod
    def back_lay_spread(back_odds: float, lay_odds: float) -> float:
        """Calculate spread between back and lay in probability terms.

        On Betfair, back odds are always <= lay odds for the same selection.
        Spread = implied probability gap between back and lay.

        Args:
            back_odds: Best available back (buy) odds.
            lay_odds: Best available lay (sell) odds.

        Returns:
            Probability spread (positive if valid back < lay).
        """
        if back_odds <= 1.0 or lay_odds <= 1.0:
            return 0.0
        back_prob = 1.0 / back_odds
        lay_prob = 1.0 / lay_odds
        return back_prob - lay_prob

    @staticmethod
    def remove_overround(probabilities: list[float]) -> list[float]:
        """Remove overround to get fair probabilities.

        Divides each probability by the total overround so they sum to 1.0.

        Args:
            probabilities: Raw implied probabilities (may sum > 1.0).

        Returns:
            Normalised fair probabilities summing to 1.0.
        """
        total = sum(probabilities)
        if total <= 0:
            return probabilities
        return [p / total for p in probabilities]

    @staticmethod
    def calculate_arb_profit(
        prob_buy: float,
        prob_sell: float,
        fee_buy: float = 0.0,
        fee_sell: float = 0.0,
    ) -> float:
        """Calculate expected profit per dollar from buying low / selling high.

        For cross-platform arb: buy YES on cheap platform, sell YES
        (or buy NO) on expensive platform.

        Args:
            prob_buy: Implied probability on platform where we buy (lower).
            prob_sell: Implied probability on platform where we sell (higher).
            fee_buy: Fee rate on buying platform.
            fee_sell: Fee rate on selling platform.

        Returns:
            Expected profit per dollar invested, after fees.
            Positive = profitable arbitrage.
        """
        gross_spread = prob_sell - prob_buy
        total_fees = fee_buy + fee_sell
        return gross_spread - total_fees
