"""
connectors/prediction_markets/base_adapter.py — Abstract base for all prediction market connectors.

Every platform adapter (Betfair, Opinion.Trade, Polymarket, etc.) implements
this interface. Brain agents never call platform-specific code — they only
use this interface, making platforms interchangeable.

V2 module — part of the universal prediction market adapter layer.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from common.schemas import (
    MarketCategory,
    Orderbook,
    PredictionFill,
    PredictionMarket,
    PredictionPosition,
)


class PredictionMarketAdapter(ABC):
    """Universal interface for prediction market platforms.

    Every platform adapter implements this same interface.
    Brain agents never call platform-specific code — they only
    use this interface, making platforms interchangeable.

    Usage:
        adapter = BetfairAdapter()
        markets = await adapter.get_markets(category="politics")
        fill = await adapter.buy_yes(market_id, amount=50.0)
        positions = await adapter.get_positions()
    """

    @property
    @abstractmethod
    def platform_name(self) -> str:
        """Canonical platform identifier (e.g. 'BETFAIR', 'OPINION_TRADE')."""
        ...

    @property
    @abstractmethod
    def supported_categories(self) -> List[MarketCategory]:
        """What types of markets does this platform offer?"""
        ...

    @property
    @abstractmethod
    def paper_mode(self) -> bool:
        """Whether this adapter is in paper/simulation mode."""
        ...

    # ── Market Discovery ──────────────────────────────────────────────

    @abstractmethod
    async def get_markets(
        self, category: Optional[str] = None, limit: int = 100,
    ) -> List[PredictionMarket]:
        """Get active markets, optionally filtered by category."""
        ...

    @abstractmethod
    async def get_market_details(self, market_id: str) -> PredictionMarket:
        """Full details for a specific market."""
        ...

    @abstractmethod
    async def search_markets(self, query: str) -> List[PredictionMarket]:
        """Search markets by keyword."""
        ...

    # ── Pricing & Orderbook ───────────────────────────────────────────

    @abstractmethod
    async def get_orderbook(self, market_id: str) -> Orderbook:
        """Current bids and asks for a market."""
        ...

    @abstractmethod
    async def get_price(self, market_id: str) -> dict:
        """Current YES/NO prices and implied probability.

        Returns:
            Dict with yes_price, no_price, implied_prob, spread.
        """
        ...

    # ── Trading ───────────────────────────────────────────────────────

    @abstractmethod
    async def buy_yes(
        self, market_id: str, amount: float, max_price: Optional[float] = None,
    ) -> PredictionFill:
        """Buy YES position (equivalent to Back on Betfair)."""
        ...

    @abstractmethod
    async def buy_no(
        self, market_id: str, amount: float, max_price: Optional[float] = None,
    ) -> PredictionFill:
        """Buy NO position (equivalent to Lay on Betfair)."""
        ...

    @abstractmethod
    async def sell_position(
        self, market_id: str, direction: str = "YES",
    ) -> PredictionFill:
        """Sell an existing position."""
        ...

    # ── Position & Balance ────────────────────────────────────────────

    @abstractmethod
    async def get_positions(self) -> List[PredictionPosition]:
        """All open positions on this platform."""
        ...

    @abstractmethod
    async def get_balance(self) -> float:
        """Available balance in platform currency (USD/GBP)."""
        ...

    # ── Platform Info ─────────────────────────────────────────────────

    @abstractmethod
    async def get_platform_fee(self) -> float:
        """Platform fee rate (e.g. 0.02 for 2%)."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Is this platform API responsive?"""
        ...
