"""
hands/whale_tracker/copy_trade_engine.py — Generate copy signals from whale trades.

When a tracked whale makes a trade, this engine generates a copy signal
for the Orchestrator to validate independently. Filters out anti-patterns
(market makers, bots, noise trades).

V2 module — output signals go to brain/orchestrator/ for independent validation.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from hands.whale_tracker.models import TrackedWallet

log = logging.getLogger("whale_tracker.copy_trade")

# ── Anti-pattern thresholds ───────────────────────────────────────────
MIN_TRADE_SIZE_USD = 100.0         # Skip trades < $100 (noise)
MAX_DIRECTIONAL_RATIO = 0.90       # Skip if >90% trades same direction (bot)
MAX_COPY_SIZE_RATIO = 0.50         # Max 50% of whale's size
MIN_WALLET_SCORE = 0.30            # Don't copy low-score wallets
MM_PNL_PER_TRADE_THRESHOLD = 10.0  # Avg PnL < $10/trade = market maker


@dataclass
class CopySignal:
    """A signal to copy a whale's trade."""
    wallet_address: str
    market_id: str
    direction: int                  # 1=YES, -1=NO
    recommended_size_usd: float     # Scaled to our portfolio
    whale_size_usd: float           # Original whale size
    confidence: float               # Based on wallet score
    wallet_score: float
    approved: bool
    rejection_reason: str = ""
    market_title: str = ""


class CopyTradeEngine:
    """Generate copy signals from whale trades.

    Usage:
        engine = CopyTradeEngine(portfolio_value=10_000.0)
        signal = engine.generate_copy_signal(whale_trade, wallet)
    """

    def __init__(
        self,
        portfolio_value: float = 10_000.0,
        max_copy_pct: float = 0.02,     # Max 2% of portfolio per copy trade
        min_wallet_score: float = MIN_WALLET_SCORE,
    ):
        self.portfolio_value = portfolio_value
        self.max_copy_pct = max_copy_pct
        self.min_wallet_score = min_wallet_score

    def update_portfolio_value(self, value: float) -> None:
        self.portfolio_value = value

    def generate_copy_signal(
        self,
        whale_trade: dict,
        wallet: TrackedWallet,
    ) -> CopySignal:
        """Generate a copy signal from a whale trade.

        Args:
            whale_trade: Dict with keys: market_id, direction, size_usd,
                         price, market_title (optional).
            wallet: The TrackedWallet making the trade.

        Returns:
            CopySignal with approval status and recommended size.
        """
        market_id = whale_trade.get("market_id", "")
        direction = whale_trade.get("direction", 1)
        whale_size = whale_trade.get("size_usd", 0)
        market_title = whale_trade.get("market_title", "")

        base = {
            "wallet_address": wallet.address,
            "market_id": market_id,
            "direction": direction,
            "whale_size_usd": whale_size,
            "wallet_score": wallet.score,
            "market_title": market_title,
        }

        # Anti-pattern: trade too small (noise)
        if whale_size < MIN_TRADE_SIZE_USD:
            return CopySignal(
                **base, recommended_size_usd=0, confidence=0,
                approved=False, rejection_reason="NOISE_TRADE",
            )

        # Anti-pattern: wallet score too low
        if wallet.score < self.min_wallet_score:
            return CopySignal(
                **base, recommended_size_usd=0, confidence=0,
                approved=False, rejection_reason="LOW_WALLET_SCORE",
            )

        # Anti-pattern: market maker (high volume, low PnL per trade)
        if self._is_market_maker(wallet):
            return CopySignal(
                **base, recommended_size_usd=0, confidence=0,
                approved=False, rejection_reason="MARKET_MAKER",
            )

        # Anti-pattern: directional bot (>90% same direction)
        if self._is_directional_bot(wallet):
            return CopySignal(
                **base, recommended_size_usd=0, confidence=0,
                approved=False, rejection_reason="DIRECTIONAL_BOT",
            )

        # Calculate recommended size
        # Max 50% of whale's size, scaled to our portfolio, capped at max_copy_pct
        scaled_size = whale_size * MAX_COPY_SIZE_RATIO
        max_size = self.portfolio_value * self.max_copy_pct
        recommended_size = min(scaled_size, max_size)

        # Scale by wallet score for confidence
        confidence = wallet.score
        recommended_size *= confidence  # Higher score = bigger size

        return CopySignal(
            **base,
            recommended_size_usd=round(recommended_size, 2),
            confidence=round(confidence, 4),
            approved=True,
        )

    def _is_market_maker(self, wallet: TrackedWallet) -> bool:
        """Detect market-making wallets (high volume, small PnL per trade)."""
        if wallet.total_trades == 0:
            return False
        avg_pnl_per_trade = abs(wallet.total_pnl) / wallet.total_trades
        # High trade count but tiny avg PnL = likely market maker
        return (
            wallet.total_trades > 200
            and avg_pnl_per_trade < MM_PNL_PER_TRADE_THRESHOLD
        )

    def _is_directional_bot(self, wallet: TrackedWallet) -> bool:
        """Detect directional bots (>90% trades in same direction)."""
        # We approximate from win/loss ratio — a true directional bot
        # would need trade-level direction data, but this heuristic works:
        # If wins >> losses or vice versa in a highly skewed way with
        # high trade count, likely a bot.
        if wallet.total_trades < 50:
            return False  # Need enough data
        # Using win_rate as proxy: if >90% wins or >90% losses, suspicious
        return wallet.win_rate > MAX_DIRECTIONAL_RATIO or wallet.win_rate < (1 - MAX_DIRECTIONAL_RATIO)
