"""
connectors/prediction_markets/betfair_adapter.py — Betfair Exchange adapter.

PRIMARY prediction market platform for UK-based trading.
UK Gambling Commission regulated. Uses betfairlightweight for API access.

Maps Betfair concepts to the universal prediction market interface:
  - Back bet → BUY YES (betting FOR an outcome)
  - Lay bet  → BUY NO  (betting AGAINST an outcome)
  - Betfair odds (decimal) → Implied probability: prob = 1 / odds
  - Commission: 2-5% on NET WINNINGS (not per-trade)

V2 module — part of the universal prediction market adapter layer.
"""
from __future__ import annotations

import logging
import os
import threading
import time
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

log = logging.getLogger("betfair_adapter")

# ── Configuration ─────────────────────────────────────────────────────
BETFAIR_USERNAME = os.getenv("BETFAIR_USERNAME", "")
BETFAIR_PASSWORD = os.getenv("BETFAIR_PASSWORD", "")
BETFAIR_APP_KEY = os.getenv("BETFAIR_APP_KEY", "")
BETFAIR_CERT_PATH = os.getenv("BETFAIR_CERT_PATH", "")
BETFAIR_COMMISSION_RATE = float(os.getenv("BETFAIR_COMMISSION_RATE", "0.05"))

_alpha_mode = os.getenv("ALPHA_MODE", "paper").lower()
BETFAIR_PAPER_MODE = _alpha_mode != "live"

# Paper trading defaults
PAPER_STARTING_BALANCE_GBP = 1000.0
PAPER_FILL_SLIPPAGE_PCT = 0.005  # 0.5% simulated slippage

# ── Category mapping ──────────────────────────────────────────────────
# Betfair event type IDs → our MarketCategory
BETFAIR_EVENT_TYPE_MAP = {
    "1": MarketCategory.SPORTS,          # Soccer
    "2": MarketCategory.SPORTS,          # Tennis
    "3": MarketCategory.SPORTS,          # Golf
    "4": MarketCategory.SPORTS,          # Cricket
    "5": MarketCategory.SPORTS,          # Rugby Union
    "6": MarketCategory.SPORTS,          # Boxing
    "7": MarketCategory.SPORTS,          # Horse Racing
    "8": MarketCategory.SPORTS,          # Motor Sport
    "10": MarketCategory.ENTERTAINMENT,  # Special Bets
    "315220": MarketCategory.POLITICS,   # Politics
    "998917": MarketCategory.ECONOMICS,  # Financial Bets
    "2378961": MarketCategory.POLITICS,  # Politics
}

# Reverse: our categories → Betfair event type IDs to query
CATEGORY_TO_EVENT_TYPES = {
    MarketCategory.POLITICS: ["315220", "2378961"],
    MarketCategory.ECONOMICS: ["998917"],
    MarketCategory.SPORTS: ["1", "2", "3", "4", "5", "6", "7", "8"],
    MarketCategory.ENTERTAINMENT: ["10"],
}


def odds_to_probability(decimal_odds: float) -> float:
    """Convert Betfair decimal odds to implied probability.

    Args:
        decimal_odds: Betfair decimal odds (e.g. 2.0 = evens).

    Returns:
        Implied probability (0.0-1.0). Returns 0.5 for invalid odds.
    """
    if decimal_odds <= 1.0:
        return 1.0
    return 1.0 / decimal_odds


def probability_to_odds(probability: float) -> float:
    """Convert probability to Betfair decimal odds.

    Args:
        probability: Probability (0.0-1.0).

    Returns:
        Betfair decimal odds. Clamped to [1.01, 1000].
    """
    if probability <= 0.0:
        return 1000.0
    if probability >= 1.0:
        return 1.01
    return max(1.01, min(1000.0, 1.0 / probability))


def calculate_commission(net_winnings: float, rate: float = BETFAIR_COMMISSION_RATE) -> float:
    """Calculate Betfair commission on net winnings.

    Betfair charges commission on NET WINNINGS per market (not per bet).
    If you lose overall on a market, commission is zero.

    Args:
        net_winnings: Net profit from a market (can be negative).
        rate: Commission rate (default 5%).

    Returns:
        Commission amount (always >= 0).
    """
    return max(0.0, net_winnings * rate)


class BetfairAdapter(PredictionMarketAdapter):
    """Betfair Exchange adapter — primary UK prediction market platform.

    UK Gambling Commission regulated. Covers politics, economics, sports,
    entertainment. Commission: 2-5% on net winnings.

    Usage:
        adapter = BetfairAdapter()
        markets = await adapter.get_markets(category="politics")
        fill = await adapter.buy_yes(market_id, amount=50.0)
    """

    def __init__(self, paper_mode: bool = BETFAIR_PAPER_MODE):
        self._paper_mode_flag = paper_mode
        self._client = None
        self._stream_client = None
        self._lock = threading.Lock()

        # Paper mode state
        self._paper_balance = PAPER_STARTING_BALANCE_GBP if paper_mode else 0.0
        self._paper_positions: dict[str, dict] = {}
        self._paper_fills: list[dict] = []

        # Lifetime tracking for premium charge awareness
        self._lifetime_profit_gbp = 0.0

        self._try_init_client()

    def _try_init_client(self) -> None:
        """Try to initialise the betfairlightweight API client."""
        if not BETFAIR_USERNAME or not BETFAIR_APP_KEY:
            log.debug("Betfair credentials not set — data-only mode")
            return
        try:
            import betfairlightweight

            self._client = betfairlightweight.APIClient(
                username=BETFAIR_USERNAME,
                password=BETFAIR_PASSWORD,
                app_key=BETFAIR_APP_KEY,
                certs=BETFAIR_CERT_PATH or None,
            )
            self._client.login()
            log.info("Betfair API client initialised and logged in")
        except ImportError:
            log.debug("betfairlightweight not installed — Betfair disabled")
        except Exception as e:
            log.warning(f"Betfair login failed: {e}")

    # ── PredictionMarketAdapter interface ─────────────────────────────

    @property
    def platform_name(self) -> str:
        return "BETFAIR"

    @property
    def supported_categories(self) -> List[MarketCategory]:
        return [
            MarketCategory.POLITICS,
            MarketCategory.ECONOMICS,
            MarketCategory.SPORTS,
            MarketCategory.ENTERTAINMENT,
        ]

    @property
    def paper_mode(self) -> bool:
        return self._paper_mode_flag

    async def get_markets(
        self, category: Optional[str] = None, limit: int = 100,
    ) -> List[PredictionMarket]:
        """Get active Betfair markets, optionally filtered by category."""
        if not self._client:
            return []

        try:
            # Build event type filter
            event_filter = {}
            if category:
                cat_enum = MarketCategory(category.lower()) if isinstance(category, str) else category
                event_type_ids = CATEGORY_TO_EVENT_TYPES.get(cat_enum, [])
                if event_type_ids:
                    event_filter["eventTypeIds"] = event_type_ids

            import betfairlightweight.filters as bf_filters
            market_filter = bf_filters.market_filter(
                **event_filter,
                in_play_only=False,
                market_type_codes=["WIN", "MATCH_ODDS", "CORRECT_SCORE"],
            )

            catalogues = self._client.betting.list_market_catalogue(
                filter=market_filter,
                max_results=str(limit),
                market_projection=["MARKET_START_TIME", "EVENT", "COMPETITION", "RUNNER_DESCRIPTION"],
            )

            markets = []
            for cat in catalogues:
                market = self._catalogue_to_prediction_market(cat)
                if market:
                    markets.append(market)
            return markets[:limit]

        except Exception as e:
            log.error(f"Betfair get_markets failed: {e}")
            return []

    async def get_market_details(self, market_id: str) -> PredictionMarket:
        """Get full details for a Betfair market including prices."""
        if not self._client:
            return PredictionMarket(
                platform="BETFAIR", market_id=market_id, title="",
                yes_price=0.5, no_price=0.5,
            )

        try:
            books = self._client.betting.list_market_book(
                market_ids=[market_id],
                price_projection={"priceData": ["EX_BEST_OFFERS", "EX_TRADED"]},
            )
            if not books:
                return PredictionMarket(
                    platform="BETFAIR", market_id=market_id, title="",
                    yes_price=0.5, no_price=0.5,
                )

            book = books[0]
            runners = book.runners or []
            best_back = 0.0
            best_lay = 0.0
            matched = 0.0

            if runners:
                ex = runners[0].ex
                if ex and ex.available_to_back:
                    best_back = ex.available_to_back[0].price
                if ex and ex.available_to_lay:
                    best_lay = ex.available_to_lay[0].price
                matched = runners[0].total_matched or 0

            yes_price = odds_to_probability(best_back) if best_back > 0 else 0.5
            no_price = 1.0 - yes_price

            return PredictionMarket(
                platform="BETFAIR",
                market_id=market_id,
                title="",
                yes_price=round(yes_price, 4),
                no_price=round(no_price, 4),
                volume_usd=matched,
                metadata={
                    "best_back_odds": best_back,
                    "best_lay_odds": best_lay,
                    "status": book.status,
                },
            )

        except Exception as e:
            log.error(f"Betfair get_market_details failed: {e}")
            return PredictionMarket(
                platform="BETFAIR", market_id=market_id, title="",
                yes_price=0.5, no_price=0.5,
            )

    async def search_markets(self, query: str) -> List[PredictionMarket]:
        """Search Betfair markets by keyword."""
        if not self._client:
            return []

        try:
            import betfairlightweight.filters as bf_filters
            market_filter = bf_filters.market_filter(
                text_query=query,
                in_play_only=False,
            )
            catalogues = self._client.betting.list_market_catalogue(
                filter=market_filter,
                max_results="50",
                market_projection=["MARKET_START_TIME", "EVENT", "RUNNER_DESCRIPTION"],
            )
            return [
                self._catalogue_to_prediction_market(cat)
                for cat in catalogues
                if cat
            ]
        except Exception as e:
            log.error(f"Betfair search failed: {e}")
            return []

    async def get_orderbook(self, market_id: str) -> Orderbook:
        """Get current orderbook (back/lay offers) for a Betfair market."""
        if not self._client:
            return Orderbook(market_id=market_id, platform="BETFAIR")

        try:
            books = self._client.betting.list_market_book(
                market_ids=[market_id],
                price_projection={"priceData": ["EX_BEST_OFFERS"]},
            )
            if not books or not books[0].runners:
                return Orderbook(market_id=market_id, platform="BETFAIR")

            runner = books[0].runners[0]
            ex = runner.ex
            bids = []  # Back offers (buying YES)
            asks = []  # Lay offers (buying NO / selling YES)

            if ex:
                for o in (ex.available_to_back or []):
                    bids.append([odds_to_probability(o.price), o.size])
                for o in (ex.available_to_lay or []):
                    asks.append([odds_to_probability(o.price), o.size])

            best_bid = bids[0][0] if bids else 0.0
            best_ask = asks[0][0] if asks else 1.0
            bid_depth = sum(b[1] for b in bids)
            ask_depth = sum(a[1] for a in asks)

            return Orderbook(
                market_id=market_id,
                platform="BETFAIR",
                bids=bids,
                asks=asks,
                best_bid=best_bid,
                best_ask=best_ask,
                spread=abs(best_ask - best_bid),
                bid_depth_usd=bid_depth,
                ask_depth_usd=ask_depth,
            )

        except Exception as e:
            log.error(f"Betfair get_orderbook failed: {e}")
            return Orderbook(market_id=market_id, platform="BETFAIR")

    async def get_price(self, market_id: str) -> dict:
        """Get current YES/NO prices (from best back/lay odds)."""
        details = await self.get_market_details(market_id)
        return {
            "yes_price": details.yes_price,
            "no_price": details.no_price,
            "implied_prob": details.yes_price,
            "spread": abs(details.yes_price - details.no_price),
            "best_back_odds": details.metadata.get("best_back_odds", 0),
            "best_lay_odds": details.metadata.get("best_lay_odds", 0),
        }

    async def buy_yes(
        self, market_id: str, amount: float, max_price: Optional[float] = None,
    ) -> PredictionFill:
        """Place a Back bet (buying YES / betting FOR the outcome)."""
        if self._paper_mode_flag:
            return await self._paper_back(market_id, amount, max_price)
        return await self._live_back(market_id, amount, max_price)

    async def buy_no(
        self, market_id: str, amount: float, max_price: Optional[float] = None,
    ) -> PredictionFill:
        """Place a Lay bet (buying NO / betting AGAINST the outcome)."""
        if self._paper_mode_flag:
            return await self._paper_lay(market_id, amount, max_price)
        return await self._live_lay(market_id, amount, max_price)

    async def sell_position(
        self, market_id: str, direction: str = "YES",
    ) -> PredictionFill:
        """Close a position by placing the opposite bet."""
        key = f"{market_id}_{direction}"
        position = self._paper_positions.get(key)

        if self._paper_mode_flag:
            if not position or position["shares"] <= 0:
                return PredictionFill(
                    platform="BETFAIR", fill_id=f"BF-{uuid.uuid4().hex[:8]}",
                    market_id=market_id, direction=direction, side="SELL",
                    price=0, size_shares=0, cost_usd=0, success=False,
                    error="No position to sell",
                )
            # Sell = place opposite bet to close
            details = await self.get_market_details(market_id)
            sell_price = details.yes_price * (1.0 - PAPER_FILL_SLIPPAGE_PCT)
            sell_price = max(sell_price, 0.01)
            proceeds = position["shares"] * sell_price
            pnl = proceeds - position["cost"]
            commission = calculate_commission(pnl)

            self._paper_balance += proceeds - commission
            fill_id = f"BF-{uuid.uuid4().hex[:8]}"
            del self._paper_positions[key]

            return PredictionFill(
                platform="BETFAIR", fill_id=fill_id,
                market_id=market_id, direction=direction, side="SELL",
                price=sell_price, size_shares=position["shares"],
                cost_usd=proceeds, fees_usd=commission,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )

        # Live mode: not yet implemented
        return PredictionFill(
            platform="BETFAIR", fill_id="", market_id=market_id,
            direction=direction, side="SELL", price=0, size_shares=0,
            cost_usd=0, success=False, error="Live sell not yet implemented",
        )

    async def get_positions(self) -> List[PredictionPosition]:
        """Get all open paper positions."""
        positions = []
        for key, pos in self._paper_positions.items():
            if pos["shares"] <= 0:
                continue
            positions.append(PredictionPosition(
                platform="BETFAIR",
                market_id=pos["market_id"],
                title=pos.get("title", ""),
                direction=pos["direction"],
                shares=pos["shares"],
                entry_price=pos["entry_price"],
                current_price=pos["entry_price"],  # Would need live price
                cost_usd=pos["cost"],
                current_value_usd=pos["shares"] * pos["entry_price"],
                unrealized_pnl_usd=0.0,
                unrealized_pnl_pct=0.0,
            ))
        return positions

    async def get_balance(self) -> float:
        """Get available balance (paper or live)."""
        if self._paper_mode_flag:
            return self._paper_balance

        if self._client:
            try:
                account = self._client.account.get_account_funds()
                return account.available_to_bet_balance or 0.0
            except Exception as e:
                log.error(f"Betfair get_balance failed: {e}")
        return 0.0

    async def get_platform_fee(self) -> float:
        """Betfair commission rate (2-5% on net winnings)."""
        return BETFAIR_COMMISSION_RATE

    async def health_check(self) -> bool:
        """Check if Betfair API is responsive."""
        if not self._client:
            return False
        try:
            self._client.betting.list_event_types()
            return True
        except Exception:
            return False

    # ── Paper Mode Helpers ────────────────────────────────────────────

    async def _paper_back(
        self, market_id: str, amount: float, max_price: Optional[float],
    ) -> PredictionFill:
        """Simulate a Back bet (buy YES) in paper mode."""
        fill_id = f"BF-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()

        if amount > self._paper_balance:
            return PredictionFill(
                platform="BETFAIR", fill_id=fill_id,
                market_id=market_id, direction="YES", side="BUY",
                price=0, size_shares=0, cost_usd=0, success=False,
                error=f"Insufficient balance (£{self._paper_balance:.2f} < £{amount:.2f})",
                timestamp=now,
            )

        details = await self.get_market_details(market_id)
        sim_price = details.yes_price * (1.0 + PAPER_FILL_SLIPPAGE_PCT)
        sim_price = min(sim_price, 0.99)

        if max_price is not None and sim_price > max_price:
            return PredictionFill(
                platform="BETFAIR", fill_id=fill_id,
                market_id=market_id, direction="YES", side="BUY",
                price=sim_price, size_shares=0, cost_usd=0, success=False,
                error=f"Price {sim_price:.4f} exceeds max {max_price:.4f}",
                timestamp=now,
            )

        shares = amount / sim_price if sim_price > 0 else 0
        self._paper_balance -= amount

        key = f"{market_id}_YES"
        existing = self._paper_positions.get(key, {})
        old_shares = existing.get("shares", 0)
        old_cost = existing.get("cost", 0)

        self._paper_positions[key] = {
            "market_id": market_id,
            "direction": "YES",
            "shares": old_shares + shares,
            "cost": old_cost + amount,
            "entry_price": (old_cost + amount) / (old_shares + shares) if (old_shares + shares) > 0 else sim_price,
            "title": details.title,
        }

        log.info(f"PAPER BACK on {market_id}: {shares:.2f} shares @ {sim_price:.4f} = £{amount:.2f}")
        return PredictionFill(
            platform="BETFAIR", fill_id=fill_id,
            market_id=market_id, direction="YES", side="BUY",
            price=sim_price, size_shares=shares, cost_usd=amount,
            timestamp=now,
        )

    async def _paper_lay(
        self, market_id: str, amount: float, max_price: Optional[float],
    ) -> PredictionFill:
        """Simulate a Lay bet (buy NO) in paper mode."""
        fill_id = f"BF-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()

        if amount > self._paper_balance:
            return PredictionFill(
                platform="BETFAIR", fill_id=fill_id,
                market_id=market_id, direction="NO", side="BUY",
                price=0, size_shares=0, cost_usd=0, success=False,
                error=f"Insufficient balance (£{self._paper_balance:.2f} < £{amount:.2f})",
                timestamp=now,
            )

        details = await self.get_market_details(market_id)
        sim_price = details.no_price * (1.0 + PAPER_FILL_SLIPPAGE_PCT)
        sim_price = min(sim_price, 0.99)

        if max_price is not None and sim_price > max_price:
            return PredictionFill(
                platform="BETFAIR", fill_id=fill_id,
                market_id=market_id, direction="NO", side="BUY",
                price=sim_price, size_shares=0, cost_usd=0, success=False,
                error=f"Price {sim_price:.4f} exceeds max {max_price:.4f}",
                timestamp=now,
            )

        shares = amount / sim_price if sim_price > 0 else 0
        self._paper_balance -= amount

        key = f"{market_id}_NO"
        existing = self._paper_positions.get(key, {})
        old_shares = existing.get("shares", 0)
        old_cost = existing.get("cost", 0)

        self._paper_positions[key] = {
            "market_id": market_id,
            "direction": "NO",
            "shares": old_shares + shares,
            "cost": old_cost + amount,
            "entry_price": (old_cost + amount) / (old_shares + shares) if (old_shares + shares) > 0 else sim_price,
            "title": details.title,
        }

        log.info(f"PAPER LAY on {market_id}: {shares:.2f} shares @ {sim_price:.4f} = £{amount:.2f}")
        return PredictionFill(
            platform="BETFAIR", fill_id=fill_id,
            market_id=market_id, direction="NO", side="BUY",
            price=sim_price, size_shares=shares, cost_usd=amount,
            timestamp=now,
        )

    async def _live_back(
        self, market_id: str, amount: float, max_price: Optional[float],
    ) -> PredictionFill:
        """Place a live Back bet via Betfair API."""
        if not self._client:
            return PredictionFill(
                platform="BETFAIR", fill_id="", market_id=market_id,
                direction="YES", side="BUY", price=0, size_shares=0,
                cost_usd=0, success=False,
                error="Betfair client not initialised",
            )

        try:
            # Get current best back price
            books = self._client.betting.list_market_book(
                market_ids=[market_id],
                price_projection={"priceData": ["EX_BEST_OFFERS"]},
            )
            if not books or not books[0].runners:
                return PredictionFill(
                    platform="BETFAIR", fill_id="", market_id=market_id,
                    direction="YES", side="BUY", price=0, size_shares=0,
                    cost_usd=0, success=False, error="No runners found",
                )

            runner = books[0].runners[0]
            back_offers = runner.ex.available_to_back or []
            if not back_offers:
                return PredictionFill(
                    platform="BETFAIR", fill_id="", market_id=market_id,
                    direction="YES", side="BUY", price=0, size_shares=0,
                    cost_usd=0, success=False, error="No back offers available",
                )

            odds = back_offers[0].price
            prob = odds_to_probability(odds)
            if max_price is not None and prob > max_price:
                return PredictionFill(
                    platform="BETFAIR", fill_id="", market_id=market_id,
                    direction="YES", side="BUY", price=prob, size_shares=0,
                    cost_usd=0, success=False,
                    error=f"Price {prob:.4f} exceeds max {max_price:.4f}",
                )

            import betfairlightweight.filters as bf_filters
            place_instruction = bf_filters.place_instruction(
                order_type="LIMIT",
                selection_id=runner.selection_id,
                side="BACK",
                limit_order=bf_filters.limit_order(
                    size=round(amount, 2),
                    price=odds,
                    persistence_type="LAPSE",
                ),
            )

            result = self._client.betting.place_orders(
                market_id=market_id,
                instructions=[place_instruction],
            )

            if result.status == "SUCCESS":
                instruction_report = result.place_instruction_reports[0]
                return PredictionFill(
                    platform="BETFAIR",
                    fill_id=instruction_report.bet_id or "",
                    market_id=market_id, direction="YES", side="BUY",
                    price=prob,
                    size_shares=instruction_report.size_matched or amount,
                    cost_usd=instruction_report.size_matched or amount,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            else:
                return PredictionFill(
                    platform="BETFAIR", fill_id="", market_id=market_id,
                    direction="YES", side="BUY", price=0, size_shares=0,
                    cost_usd=0, success=False,
                    error=f"Order rejected: {result.status}",
                )

        except Exception as e:
            log.error(f"Betfair live back failed: {e}")
            return PredictionFill(
                platform="BETFAIR", fill_id="", market_id=market_id,
                direction="YES", side="BUY", price=0, size_shares=0,
                cost_usd=0, success=False, error=str(e),
            )

    async def _live_lay(
        self, market_id: str, amount: float, max_price: Optional[float],
    ) -> PredictionFill:
        """Place a live Lay bet via Betfair API."""
        # Mirror of _live_back but with side="LAY"
        # Lay liability = (odds - 1) * stake
        if not self._client:
            return PredictionFill(
                platform="BETFAIR", fill_id="", market_id=market_id,
                direction="NO", side="BUY", price=0, size_shares=0,
                cost_usd=0, success=False,
                error="Betfair client not initialised",
            )

        try:
            books = self._client.betting.list_market_book(
                market_ids=[market_id],
                price_projection={"priceData": ["EX_BEST_OFFERS"]},
            )
            if not books or not books[0].runners:
                return PredictionFill(
                    platform="BETFAIR", fill_id="", market_id=market_id,
                    direction="NO", side="BUY", price=0, size_shares=0,
                    cost_usd=0, success=False, error="No runners found",
                )

            runner = books[0].runners[0]
            lay_offers = runner.ex.available_to_lay or []
            if not lay_offers:
                return PredictionFill(
                    platform="BETFAIR", fill_id="", market_id=market_id,
                    direction="NO", side="BUY", price=0, size_shares=0,
                    cost_usd=0, success=False, error="No lay offers available",
                )

            odds = lay_offers[0].price
            prob = 1.0 - odds_to_probability(odds)  # NO probability

            import betfairlightweight.filters as bf_filters
            place_instruction = bf_filters.place_instruction(
                order_type="LIMIT",
                selection_id=runner.selection_id,
                side="LAY",
                limit_order=bf_filters.limit_order(
                    size=round(amount, 2),
                    price=odds,
                    persistence_type="LAPSE",
                ),
            )

            result = self._client.betting.place_orders(
                market_id=market_id,
                instructions=[place_instruction],
            )

            if result.status == "SUCCESS":
                instruction_report = result.place_instruction_reports[0]
                return PredictionFill(
                    platform="BETFAIR",
                    fill_id=instruction_report.bet_id or "",
                    market_id=market_id, direction="NO", side="BUY",
                    price=prob,
                    size_shares=instruction_report.size_matched or amount,
                    cost_usd=instruction_report.size_matched or amount,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            else:
                return PredictionFill(
                    platform="BETFAIR", fill_id="", market_id=market_id,
                    direction="NO", side="BUY", price=0, size_shares=0,
                    cost_usd=0, success=False,
                    error=f"Order rejected: {result.status}",
                )

        except Exception as e:
            log.error(f"Betfair live lay failed: {e}")
            return PredictionFill(
                platform="BETFAIR", fill_id="", market_id=market_id,
                direction="NO", side="BUY", price=0, size_shares=0,
                cost_usd=0, success=False, error=str(e),
            )

    # ── Internal Helpers ──────────────────────────────────────────────

    def _catalogue_to_prediction_market(self, catalogue) -> PredictionMarket:
        """Convert a betfairlightweight MarketCatalogue to our PredictionMarket."""
        try:
            event_name = ""
            category = ""
            if hasattr(catalogue, "event") and catalogue.event:
                event_name = catalogue.event.name or ""
            if hasattr(catalogue, "event_type") and catalogue.event_type:
                type_id = str(catalogue.event_type.id or "")
                cat_enum = BETFAIR_EVENT_TYPE_MAP.get(type_id)
                category = cat_enum.value if cat_enum else ""

            market_name = catalogue.market_name or ""
            title = f"{event_name} - {market_name}" if event_name else market_name

            start_time = ""
            if hasattr(catalogue, "market_start_time") and catalogue.market_start_time:
                start_time = catalogue.market_start_time.isoformat()

            return PredictionMarket(
                platform="BETFAIR",
                market_id=catalogue.market_id,
                title=title,
                yes_price=0.5,
                no_price=0.5,
                resolution_date=start_time,
                category=category,
                metadata={
                    "total_matched": getattr(catalogue, "total_matched", 0),
                    "runners": len(catalogue.runners) if catalogue.runners else 0,
                },
            )
        except Exception as e:
            log.debug(f"Failed to convert catalogue: {e}")
            return PredictionMarket(
                platform="BETFAIR", market_id="", title="",
                yes_price=0.5, no_price=0.5,
            )
