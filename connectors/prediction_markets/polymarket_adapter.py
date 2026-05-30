"""
connectors/prediction_markets/polymarket_adapter.py — Polymarket adapter.

Wraps the existing connectors/polymarket/ connector behind the universal
prediction market adapter interface.

TWO ACCESS MODES:
  Mode A: Gate.io integration (trade with USDT, simpler)
  Mode B: Direct Web3 via Polygon (USDC, requires wallet)

If POLYMARKET_ACCESS_MODE=disabled, all methods return empty results
and the system works without Polymarket.

V2 module — part of the universal prediction market adapter layer.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import List, Optional

from connectors.prediction_markets.base_adapter import PredictionMarketAdapter
from common.schemas import (
    MarketCategory,
    Orderbook,
    PredictionFill,
    PredictionMarket,
    PredictionPosition,
)

log = logging.getLogger("polymarket_adapter")

# ── Configuration ─────────────────────────────────────────────────────
# Access mode: "web3" (direct Polygon), "gate_io", or "disabled"
POLYMARKET_ACCESS_MODE = os.getenv("POLYMARKET_ACCESS_MODE", "web3").lower()

_alpha_mode = os.getenv("ALPHA_MODE", "paper").lower()
POLYMARKET_PAPER_MODE = _alpha_mode != "live"


class PolymarketAdapter(PredictionMarketAdapter):
    """Polymarket adapter — wraps existing connectors/polymarket/.

    Delegates to PolymarketScanner for discovery and PolymarketExecutor
    for trading. Supports paper mode and disabled mode.

    Usage:
        adapter = PolymarketAdapter()
        markets = await adapter.get_markets(category="crypto")
        fill = await adapter.buy_yes(market_id, amount=50.0)
    """

    def __init__(self, paper_mode: bool = POLYMARKET_PAPER_MODE):
        self._paper_mode_flag = paper_mode
        self._disabled = POLYMARKET_ACCESS_MODE == "disabled"
        self._scanner = None
        self._executor = None
        self._access_mode = POLYMARKET_ACCESS_MODE

        if not self._disabled:
            self._try_init()

    def _try_init(self) -> None:
        """Initialise the underlying Polymarket connector."""
        try:
            from connectors.polymarket.scanner import PolymarketScanner
            from connectors.polymarket.executor import PolymarketExecutor

            self._scanner = PolymarketScanner()
            self._executor = PolymarketExecutor(paper_mode=self._paper_mode_flag)
            log.info(f"Polymarket adapter initialised (mode={self._access_mode}, paper={self._paper_mode_flag})")
        except Exception as e:
            log.warning(f"Polymarket adapter init failed: {e}")

    # ── PredictionMarketAdapter interface ─────────────────────────────

    @property
    def platform_name(self) -> str:
        return "POLYMARKET"

    @property
    def supported_categories(self) -> List[MarketCategory]:
        return [
            MarketCategory.CRYPTO,
            MarketCategory.POLITICS,
            MarketCategory.WEATHER,
            MarketCategory.SPORTS,
            MarketCategory.MACRO,
            MarketCategory.ECONOMICS,
            MarketCategory.ENTERTAINMENT,
            MarketCategory.SCIENCE,
        ]

    @property
    def paper_mode(self) -> bool:
        return self._paper_mode_flag

    async def get_markets(
        self, category: Optional[str] = None, limit: int = 100,
    ) -> List[PredictionMarket]:
        if self._disabled or not self._scanner:
            return []

        try:
            if category:
                raw = self._scanner.get_markets_by_category(category, limit=limit)
            else:
                raw = self._scanner.get_trending_markets(limit=limit)
            return [self._summary_to_pm(m) for m in raw]
        except Exception as e:
            log.error(f"Polymarket get_markets failed: {e}")
            return []

    async def get_market_details(self, market_id: str) -> PredictionMarket:
        if self._disabled or not self._scanner:
            return PredictionMarket(
                platform="POLYMARKET", market_id=market_id,
                title="", yes_price=0.5, no_price=0.5,
            )

        try:
            details = self._scanner.get_market_details(market_id)
            if not details:
                return PredictionMarket(
                    platform="POLYMARKET", market_id=market_id,
                    title="", yes_price=0.5, no_price=0.5,
                )
            return PredictionMarket(
                platform="POLYMARKET",
                market_id=details.get("market_id", market_id),
                title=details.get("question", ""),
                yes_price=details.get("yes_price", 0.5),
                no_price=details.get("no_price", 0.5),
                volume_usd=details.get("volume_24h", 0),
                liquidity_usd=details.get("liquidity", 0),
                resolution_date=details.get("end_date", ""),
                category=details.get("category", ""),
                metadata={
                    "spread": details.get("spread", 0),
                    "bid_depth_usd": details.get("bid_depth_usd", 0),
                    "ask_depth_usd": details.get("ask_depth_usd", 0),
                    "unique_traders": details.get("unique_traders", 0),
                },
            )
        except Exception as e:
            log.error(f"Polymarket get_market_details failed: {e}")
            return PredictionMarket(
                platform="POLYMARKET", market_id=market_id,
                title="", yes_price=0.5, no_price=0.5,
            )

    async def search_markets(self, query: str) -> List[PredictionMarket]:
        if self._disabled or not self._scanner:
            return []
        try:
            raw = self._scanner.search_markets(query)
            return [self._summary_to_pm(m) for m in raw]
        except Exception as e:
            log.error(f"Polymarket search failed: {e}")
            return []

    async def get_orderbook(self, market_id: str) -> Orderbook:
        if self._disabled or not self._scanner:
            return Orderbook(market_id=market_id, platform="POLYMARKET")

        try:
            details = self._scanner.get_market_details(market_id)
            return Orderbook(
                market_id=market_id,
                platform="POLYMARKET",
                best_bid=details.get("yes_price", 0),
                best_ask=1.0 - details.get("no_price", 0),
                spread=details.get("spread", 0),
                bid_depth_usd=details.get("bid_depth_usd", 0),
                ask_depth_usd=details.get("ask_depth_usd", 0),
            )
        except Exception as e:
            log.error(f"Polymarket get_orderbook failed: {e}")
            return Orderbook(market_id=market_id, platform="POLYMARKET")

    async def get_price(self, market_id: str) -> dict:
        details = await self.get_market_details(market_id)
        return {
            "yes_price": details.yes_price,
            "no_price": details.no_price,
            "implied_prob": details.yes_price,
            "spread": details.metadata.get("spread", 0),
        }

    async def buy_yes(
        self, market_id: str, amount: float, max_price: Optional[float] = None,
    ) -> PredictionFill:
        if self._disabled or not self._executor:
            return PredictionFill(
                platform="POLYMARKET", fill_id="", market_id=market_id,
                direction="YES", side="BUY", price=0, size_shares=0,
                cost_usd=0, success=False, error="Polymarket disabled",
            )

        fill = self._executor.buy_yes(market_id, amount, max_price=max_price)
        return PredictionFill(
            platform="POLYMARKET",
            fill_id=fill.fill_id,
            market_id=fill.market_id,
            direction="YES",
            side="BUY",
            price=fill.price,
            size_shares=fill.size_shares,
            cost_usd=fill.cost_usd,
            fees_usd=fill.fees_usd,
            success=fill.success,
            error=fill.error,
            timestamp=fill.timestamp,
        )

    async def buy_no(
        self, market_id: str, amount: float, max_price: Optional[float] = None,
    ) -> PredictionFill:
        if self._disabled or not self._executor:
            return PredictionFill(
                platform="POLYMARKET", fill_id="", market_id=market_id,
                direction="NO", side="BUY", price=0, size_shares=0,
                cost_usd=0, success=False, error="Polymarket disabled",
            )

        fill = self._executor.buy_no(market_id, amount, max_price=max_price)
        return PredictionFill(
            platform="POLYMARKET",
            fill_id=fill.fill_id,
            market_id=fill.market_id,
            direction="NO",
            side="BUY",
            price=fill.price,
            size_shares=fill.size_shares,
            cost_usd=fill.cost_usd,
            fees_usd=fill.fees_usd,
            success=fill.success,
            error=fill.error,
            timestamp=fill.timestamp,
        )

    async def sell_position(
        self, market_id: str, direction: str = "YES",
    ) -> PredictionFill:
        if self._disabled or not self._executor:
            return PredictionFill(
                platform="POLYMARKET", fill_id="", market_id=market_id,
                direction=direction, side="SELL", price=0, size_shares=0,
                cost_usd=0, success=False, error="Polymarket disabled",
            )

        fill = self._executor.sell_position(market_id, token_type=direction)
        return PredictionFill(
            platform="POLYMARKET",
            fill_id=fill.fill_id,
            market_id=fill.market_id,
            direction=direction,
            side="SELL",
            price=fill.price,
            size_shares=fill.size_shares,
            cost_usd=fill.cost_usd,
            success=fill.success,
            error=fill.error,
            timestamp=fill.timestamp,
        )

    async def get_positions(self) -> List[PredictionPosition]:
        if self._disabled or not self._executor:
            return []

        try:
            positions = self._executor.get_positions()
            return [
                PredictionPosition(
                    platform="POLYMARKET",
                    market_id=p.market_id,
                    title=p.question,
                    direction=p.token_type,
                    shares=p.shares,
                    entry_price=p.entry_price,
                    current_price=p.current_price,
                    cost_usd=p.cost_usd,
                    current_value_usd=p.current_value_usd,
                    unrealized_pnl_usd=p.unrealized_pnl_usd,
                    unrealized_pnl_pct=p.unrealized_pnl_pct,
                    fees_usd=p.winner_fee_usd,
                )
                for p in positions
            ]
        except Exception as e:
            log.error(f"Polymarket get_positions failed: {e}")
            return []

    async def get_balance(self) -> float:
        if self._disabled or not self._executor:
            return 0.0
        return self._executor.get_balance()

    async def get_platform_fee(self) -> float:
        """Polymarket: 2% winner fee on resolution."""
        return 0.02

    async def health_check(self) -> bool:
        if self._disabled:
            return False
        if not self._scanner:
            return False
        try:
            return self._scanner._client.health_check()
        except Exception:
            return False

    # ── Internal Helpers ──────────────────────────────────────────────

    def _summary_to_pm(self, summary: dict) -> PredictionMarket:
        """Convert scanner summary dict to PredictionMarket."""
        return PredictionMarket(
            platform="POLYMARKET",
            market_id=summary.get("market_id", ""),
            title=summary.get("question", ""),
            yes_price=summary.get("yes_price", 0.5),
            no_price=summary.get("no_price", 0.5),
            volume_usd=summary.get("volume_24h", 0),
            liquidity_usd=summary.get("liquidity", 0),
            resolution_date=summary.get("end_date", ""),
            category=summary.get("category", ""),
        )
