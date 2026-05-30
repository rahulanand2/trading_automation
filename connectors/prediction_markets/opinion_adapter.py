"""
connectors/prediction_markets/opinion_adapter.py — Opinion.Trade adapter.

Decentralized prediction exchange focused on macroeconomic events:
CPI, Fed rates, employment, GDP, geopolitics. CLOB order book on-chain.
$130M open interest, taker-pays-only fee model (makers pay $0).

No KYC, no geo-restrictions at protocol level.

V2 module — part of the universal prediction market adapter layer.

NOTE: Full implementation depends on Opinion.Trade API maturity.
All methods are defined; the API integration will be filled in as
their documentation stabilises. The adapter interface is what matters.
"""
from __future__ import annotations

import logging
import os
import uuid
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

log = logging.getLogger("opinion_adapter")

# ── Configuration ─────────────────────────────────────────────────────
OPINION_PRIVATE_KEY = os.getenv("OPINION_PRIVATE_KEY", "")
OPINION_RPC_URL = os.getenv("OPINION_RPC_URL", "")
OPINION_API_URL = os.getenv("OPINION_API_URL", "https://api.opinion.trade")

_alpha_mode = os.getenv("ALPHA_MODE", "paper").lower()
OPINION_PAPER_MODE = _alpha_mode != "live"

PAPER_STARTING_BALANCE = 1000.0
PAPER_FILL_SLIPPAGE_PCT = 0.005

# Fee: Taker-pays-only. Makers pay $0.
TAKER_FEE_PCT = 0.01  # ~1% taker fee (varies by market)


class OpinionTradeAdapter(PredictionMarketAdapter):
    """Opinion.Trade adapter — decentralized macro prediction exchange.

    Focus: macroeconomic events (CPI, Fed rates, employment, GDP).
    CLOB order book on-chain, taker-pays-only fee model.

    Usage:
        adapter = OpinionTradeAdapter()
        markets = await adapter.get_markets(category="macro")
        fill = await adapter.buy_yes(market_id, amount=50.0)
    """

    def __init__(self, paper_mode: bool = OPINION_PAPER_MODE):
        self._paper_mode_flag = paper_mode
        self._client = None

        # Paper state
        self._paper_balance = PAPER_STARTING_BALANCE if paper_mode else 0.0
        self._paper_positions: dict[str, dict] = {}

        if not paper_mode and OPINION_PRIVATE_KEY:
            self._try_init_client()

    def _try_init_client(self) -> None:
        """Try to initialise on-chain client for Opinion.Trade."""
        try:
            from web3 import Web3
            w3 = Web3(Web3.HTTPProvider(OPINION_RPC_URL))
            if w3.is_connected():
                self._client = w3
                log.info("Opinion.Trade Web3 client connected")
            else:
                log.warning("Opinion.Trade RPC connection failed")
        except ImportError:
            log.debug("web3 not installed — Opinion.Trade disabled")
        except Exception as e:
            log.warning(f"Opinion.Trade init failed: {e}")

    # ── PredictionMarketAdapter interface ─────────────────────────────

    @property
    def platform_name(self) -> str:
        return "OPINION_TRADE"

    @property
    def supported_categories(self) -> List[MarketCategory]:
        return [
            MarketCategory.MACRO,
            MarketCategory.ECONOMICS,
            MarketCategory.CRYPTO,
            MarketCategory.CULTURE,
            MarketCategory.GEOPOLITICS,
        ]

    @property
    def paper_mode(self) -> bool:
        return self._paper_mode_flag

    async def get_markets(
        self, category: Optional[str] = None, limit: int = 100,
    ) -> List[PredictionMarket]:
        """Get active Opinion.Trade markets.

        TODO: Integrate with Opinion.Trade REST API when docs mature.
        Expected endpoint: GET /api/v1/markets?category=macro&limit=100
        """
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                params = {"limit": limit}
                if category:
                    params["category"] = category
                async with session.get(
                    f"{OPINION_API_URL}/api/v1/markets", params=params,
                ) as resp:
                    if resp.status != 200:
                        return []
                    data = await resp.json()
                    return [
                        self._raw_to_prediction_market(m)
                        for m in (data if isinstance(data, list) else data.get("markets", []))
                    ][:limit]
        except ImportError:
            log.debug("aiohttp not installed")
            return []
        except Exception as e:
            log.debug(f"Opinion.Trade get_markets failed: {e}")
            return []

    async def get_market_details(self, market_id: str) -> PredictionMarket:
        """Get full details for an Opinion.Trade market.

        TODO: GET /api/v1/markets/{market_id}
        """
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{OPINION_API_URL}/api/v1/markets/{market_id}",
                ) as resp:
                    if resp.status != 200:
                        return PredictionMarket(
                            platform="OPINION_TRADE", market_id=market_id,
                            title="", yes_price=0.5, no_price=0.5,
                        )
                    data = await resp.json()
                    return self._raw_to_prediction_market(data)
        except Exception as e:
            log.debug(f"Opinion.Trade get_market_details failed: {e}")
            return PredictionMarket(
                platform="OPINION_TRADE", market_id=market_id,
                title="", yes_price=0.5, no_price=0.5,
            )

    async def search_markets(self, query: str) -> List[PredictionMarket]:
        """Search Opinion.Trade markets by keyword.

        TODO: GET /api/v1/markets/search?q=query
        """
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{OPINION_API_URL}/api/v1/markets/search",
                    params={"q": query},
                ) as resp:
                    if resp.status != 200:
                        return []
                    data = await resp.json()
                    return [
                        self._raw_to_prediction_market(m)
                        for m in (data if isinstance(data, list) else data.get("markets", []))
                    ]
        except Exception as e:
            log.debug(f"Opinion.Trade search failed: {e}")
            return []

    async def get_orderbook(self, market_id: str) -> Orderbook:
        """Get orderbook from Opinion.Trade CLOB.

        TODO: GET /api/v1/orderbook/{market_id}
        """
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{OPINION_API_URL}/api/v1/orderbook/{market_id}",
                ) as resp:
                    if resp.status != 200:
                        return Orderbook(market_id=market_id, platform="OPINION_TRADE")
                    data = await resp.json()
                    bids = [[float(o["price"]), float(o["size"])] for o in data.get("bids", [])]
                    asks = [[float(o["price"]), float(o["size"])] for o in data.get("asks", [])]
                    best_bid = bids[0][0] if bids else 0.0
                    best_ask = asks[0][0] if asks else 1.0
                    return Orderbook(
                        market_id=market_id, platform="OPINION_TRADE",
                        bids=bids, asks=asks,
                        best_bid=best_bid, best_ask=best_ask,
                        spread=best_ask - best_bid,
                        bid_depth_usd=sum(b[0] * b[1] for b in bids),
                        ask_depth_usd=sum(a[0] * a[1] for a in asks),
                    )
        except Exception as e:
            log.debug(f"Opinion.Trade get_orderbook failed: {e}")
            return Orderbook(market_id=market_id, platform="OPINION_TRADE")

    async def get_price(self, market_id: str) -> dict:
        """Get current YES/NO prices."""
        details = await self.get_market_details(market_id)
        return {
            "yes_price": details.yes_price,
            "no_price": details.no_price,
            "implied_prob": details.yes_price,
            "spread": abs(details.yes_price - details.no_price),
        }

    async def buy_yes(
        self, market_id: str, amount: float, max_price: Optional[float] = None,
    ) -> PredictionFill:
        """Buy YES position on Opinion.Trade."""
        if self._paper_mode_flag:
            return self._paper_buy(market_id, "YES", amount, max_price)

        # TODO: Submit on-chain transaction via Web3
        return PredictionFill(
            platform="OPINION_TRADE", fill_id="", market_id=market_id,
            direction="YES", side="BUY", price=0, size_shares=0,
            cost_usd=0, success=False,
            error="Live trading not yet implemented for Opinion.Trade",
        )

    async def buy_no(
        self, market_id: str, amount: float, max_price: Optional[float] = None,
    ) -> PredictionFill:
        """Buy NO position on Opinion.Trade."""
        if self._paper_mode_flag:
            return self._paper_buy(market_id, "NO", amount, max_price)

        return PredictionFill(
            platform="OPINION_TRADE", fill_id="", market_id=market_id,
            direction="NO", side="BUY", price=0, size_shares=0,
            cost_usd=0, success=False,
            error="Live trading not yet implemented for Opinion.Trade",
        )

    async def sell_position(
        self, market_id: str, direction: str = "YES",
    ) -> PredictionFill:
        """Sell position on Opinion.Trade."""
        key = f"{market_id}_{direction}"
        position = self._paper_positions.get(key)

        if self._paper_mode_flag:
            if not position or position["shares"] <= 0:
                return PredictionFill(
                    platform="OPINION_TRADE", fill_id=f"OT-{uuid.uuid4().hex[:8]}",
                    market_id=market_id, direction=direction, side="SELL",
                    price=0, size_shares=0, cost_usd=0, success=False,
                    error="No position to sell",
                )
            sell_price = position["entry_price"] * (1.0 - PAPER_FILL_SLIPPAGE_PCT)
            proceeds = position["shares"] * sell_price
            self._paper_balance += proceeds
            fill_id = f"OT-{uuid.uuid4().hex[:8]}"
            del self._paper_positions[key]
            return PredictionFill(
                platform="OPINION_TRADE", fill_id=fill_id,
                market_id=market_id, direction=direction, side="SELL",
                price=sell_price, size_shares=position["shares"],
                cost_usd=proceeds,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )

        return PredictionFill(
            platform="OPINION_TRADE", fill_id="", market_id=market_id,
            direction=direction, side="SELL", price=0, size_shares=0,
            cost_usd=0, success=False,
            error="Live trading not yet implemented for Opinion.Trade",
        )

    async def get_positions(self) -> List[PredictionPosition]:
        """Get open paper positions."""
        positions = []
        for key, pos in self._paper_positions.items():
            if pos["shares"] <= 0:
                continue
            positions.append(PredictionPosition(
                platform="OPINION_TRADE",
                market_id=pos["market_id"],
                title=pos.get("title", ""),
                direction=pos["direction"],
                shares=pos["shares"],
                entry_price=pos["entry_price"],
                current_price=pos["entry_price"],
                cost_usd=pos["cost"],
                current_value_usd=pos["shares"] * pos["entry_price"],
                unrealized_pnl_usd=0.0,
                unrealized_pnl_pct=0.0,
            ))
        return positions

    async def get_balance(self) -> float:
        if self._paper_mode_flag:
            return self._paper_balance
        return 0.0

    async def get_platform_fee(self) -> float:
        """Taker-pays-only: ~1% taker fee, 0% maker fee."""
        return TAKER_FEE_PCT

    async def health_check(self) -> bool:
        """Check if Opinion.Trade API is responsive."""
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{OPINION_API_URL}/api/v1/health", timeout=aiohttp.ClientTimeout(total=5),
                ) as resp:
                    return resp.status == 200
        except Exception:
            return False

    # ── Internal Helpers ──────────────────────────────────────────────

    def _paper_buy(
        self, market_id: str, direction: str, amount: float,
        max_price: Optional[float],
    ) -> PredictionFill:
        """Simulate a buy in paper mode."""
        fill_id = f"OT-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()

        if amount > self._paper_balance:
            return PredictionFill(
                platform="OPINION_TRADE", fill_id=fill_id,
                market_id=market_id, direction=direction, side="BUY",
                price=0, size_shares=0, cost_usd=0, success=False,
                error=f"Insufficient balance (${self._paper_balance:.2f} < ${amount:.2f})",
                timestamp=now,
            )

        # Use 0.5 as default price (would come from API in real impl)
        sim_price = 0.5 * (1.0 + PAPER_FILL_SLIPPAGE_PCT)

        if max_price is not None and sim_price > max_price:
            return PredictionFill(
                platform="OPINION_TRADE", fill_id=fill_id,
                market_id=market_id, direction=direction, side="BUY",
                price=sim_price, size_shares=0, cost_usd=0, success=False,
                error=f"Price {sim_price:.4f} exceeds max {max_price:.4f}",
                timestamp=now,
            )

        shares = amount / sim_price if sim_price > 0 else 0
        fee = amount * TAKER_FEE_PCT
        self._paper_balance -= amount

        key = f"{market_id}_{direction}"
        existing = self._paper_positions.get(key, {})
        old_shares = existing.get("shares", 0)
        old_cost = existing.get("cost", 0)

        self._paper_positions[key] = {
            "market_id": market_id,
            "direction": direction,
            "shares": old_shares + shares,
            "cost": old_cost + amount,
            "entry_price": (old_cost + amount) / (old_shares + shares) if (old_shares + shares) > 0 else sim_price,
            "title": "",
        }

        log.info(f"PAPER BUY {direction} on {market_id}: {shares:.2f} @ ${sim_price:.4f} = ${amount:.2f}")
        return PredictionFill(
            platform="OPINION_TRADE", fill_id=fill_id,
            market_id=market_id, direction=direction, side="BUY",
            price=sim_price, size_shares=shares, cost_usd=amount,
            fees_usd=fee, timestamp=now,
        )

    def _raw_to_prediction_market(self, raw: dict) -> PredictionMarket:
        """Convert raw API response to PredictionMarket."""
        yes_price = float(raw.get("yes_price", raw.get("probability", 0.5)))
        return PredictionMarket(
            platform="OPINION_TRADE",
            market_id=raw.get("id", raw.get("market_id", "")),
            title=raw.get("title", raw.get("question", "")),
            yes_price=round(yes_price, 4),
            no_price=round(1.0 - yes_price, 4),
            volume_usd=float(raw.get("volume", 0)),
            liquidity_usd=float(raw.get("liquidity", 0)),
            resolution_date=raw.get("resolution_date", raw.get("end_date", "")),
            category=raw.get("category", "macro"),
        )
