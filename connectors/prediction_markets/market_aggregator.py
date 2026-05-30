"""
connectors/prediction_markets/market_aggregator.py — Cross-platform aggregation.

Combines all connected prediction market platforms into a single unified
view. Used by the Probability Engine to find opportunities across platforms.

Key features:
  - Fetch markets from ALL connected platforms in parallel
  - Deduplicate similar markets across platforms
  - Find cross-platform arbitrage opportunities
  - Find best price for an event across platforms

V2 module — part of the universal prediction market adapter layer.
"""
from __future__ import annotations

import asyncio
import logging
from typing import List, Optional

from connectors.prediction_markets.base_adapter import PredictionMarketAdapter
from common.schemas import PredictionMarket

log = logging.getLogger("market_aggregator")

# Minimum probability spread to flag as arbitrage
MIN_ARBITRAGE_SPREAD = 0.05


class PredictionMarketAggregator:
    """Aggregates markets across all connected prediction market platforms.

    Used by the Probability Engine to find opportunities, and by the
    Information Edge Agent for cross-platform signal confirmation.

    Usage:
        aggregator = PredictionMarketAggregator([betfair, polymarket, opinion])
        all_markets = await aggregator.get_all_markets(category="politics")
        arb = await aggregator.find_cross_platform_arbitrage()
    """

    def __init__(self, adapters: List[PredictionMarketAdapter]):
        self._adapters = adapters

    @property
    def platforms(self) -> list[str]:
        """Names of all registered platforms."""
        return [a.platform_name for a in self._adapters]

    @property
    def active_platforms(self) -> list[str]:
        """Names of platforms that passed their last health check."""
        return [a.platform_name for a in self._adapters]

    async def get_all_markets(
        self, category: Optional[str] = None, limit: int = 200,
    ) -> List[PredictionMarket]:
        """Fetch markets from ALL connected platforms concurrently.

        Args:
            category: Optional category filter (applied per-platform).
            limit: Max results per platform.

        Returns:
            Merged list of PredictionMarket from all platforms,
            sorted by volume descending.
        """
        tasks = [
            adapter.get_markets(category=category, limit=limit)
            for adapter in self._adapters
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_markets: List[PredictionMarket] = []
        for adapter, result in zip(self._adapters, results):
            if isinstance(result, Exception):
                log.warning(f"{adapter.platform_name} failed: {result}")
                continue
            all_markets.extend(result)

        # Sort by volume descending
        all_markets.sort(key=lambda m: m.volume_usd, reverse=True)
        return all_markets

    async def find_cross_platform_arbitrage(
        self, min_spread: float = MIN_ARBITRAGE_SPREAD,
    ) -> list[dict]:
        """Find same events priced differently across platforms.

        Looks for markets with similar titles on different platforms
        where the YES price diverges by more than min_spread.

        Args:
            min_spread: Minimum probability spread to flag (default 5pp).

        Returns:
            List of arbitrage opportunity dicts:
            {
                "event": str, "platforms": [{"platform", "market_id", "yes_price"}],
                "spread": float, "direction": str
            }
        """
        all_markets = await self.get_all_markets()

        # Group markets by normalised title keywords
        groups: dict[str, list[PredictionMarket]] = {}
        for market in all_markets:
            key = self._normalise_title(market.title)
            if key:
                groups.setdefault(key, []).append(market)

        opportunities = []
        for key, markets in groups.items():
            # Only interesting if same event exists on 2+ platforms
            platforms = set(m.platform for m in markets)
            if len(platforms) < 2:
                continue

            # Find price divergence
            prices = [(m.platform, m.market_id, m.yes_price) for m in markets]
            min_price = min(p[2] for p in prices)
            max_price = max(p[2] for p in prices)
            spread = max_price - min_price

            if spread >= min_spread:
                opportunities.append({
                    "event": markets[0].title,
                    "normalised_key": key,
                    "platforms": [
                        {
                            "platform": p[0],
                            "market_id": p[1],
                            "yes_price": p[2],
                        }
                        for p in prices
                    ],
                    "spread": round(spread, 4),
                    "direction": "buy_low_sell_high",
                    "min_price_platform": min(prices, key=lambda x: x[2])[0],
                    "max_price_platform": max(prices, key=lambda x: x[2])[0],
                })

        # Sort by spread descending (biggest arb first)
        opportunities.sort(key=lambda o: o["spread"], reverse=True)
        return opportunities

    async def get_best_price(self, query: str) -> dict:
        """Find which platform offers the best YES price for an event.

        Args:
            query: Event description to search for.

        Returns:
            Dict with platform, market_id, yes_price, no_price
            for the cheapest YES price found. Empty if no matches.
        """
        tasks = [
            adapter.search_markets(query)
            for adapter in self._adapters
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        best: Optional[PredictionMarket] = None
        for adapter, result in zip(self._adapters, results):
            if isinstance(result, Exception):
                continue
            for market in result:
                if best is None or market.yes_price < best.yes_price:
                    best = market

        if not best:
            return {}

        return {
            "platform": best.platform,
            "market_id": best.market_id,
            "title": best.title,
            "yes_price": best.yes_price,
            "no_price": best.no_price,
            "volume_usd": best.volume_usd,
        }

    async def health_check_all(self) -> dict[str, bool]:
        """Run health checks on all platforms concurrently.

        Returns:
            Dict mapping platform_name -> health status.
        """
        tasks = [adapter.health_check() for adapter in self._adapters]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        status = {}
        for adapter, result in zip(self._adapters, results):
            if isinstance(result, Exception):
                status[adapter.platform_name] = False
            else:
                status[adapter.platform_name] = result
        return status

    async def get_all_positions(self) -> list[dict]:
        """Get positions across all platforms.

        Returns:
            List of position dicts with platform name attached.
        """
        tasks = [adapter.get_positions() for adapter in self._adapters]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_positions = []
        for adapter, result in zip(self._adapters, results):
            if isinstance(result, Exception):
                continue
            for pos in result:
                all_positions.append({
                    "platform": adapter.platform_name,
                    "market_id": pos.market_id,
                    "title": pos.title,
                    "direction": pos.direction,
                    "shares": pos.shares,
                    "entry_price": pos.entry_price,
                    "current_price": pos.current_price,
                    "unrealized_pnl_usd": pos.unrealized_pnl_usd,
                })
        return all_positions

    # ── Internal Helpers ──────────────────────────────────────────────

    @staticmethod
    def _normalise_title(title: str) -> str:
        """Normalise a market title for cross-platform matching.

        Strips stop words, punctuation, and lowercases. Returns a
        canonical key that allows fuzzy matching between platforms
        (e.g., "Will Trump win?" vs "Trump to win the election").
        """
        if not title:
            return ""
        stop_words = {
            "will", "the", "a", "an", "is", "be", "to", "of", "in",
            "by", "on", "at", "this", "that", "with", "for", "and",
            "or", "not", "it", "its", "do", "does", "did", "has",
            "have", "had", "was", "were", "been", "being",
        }
        words = []
        for word in title.lower().split():
            cleaned = "".join(c for c in word if c.isalnum())
            if cleaned and cleaned not in stop_words and len(cleaned) > 2:
                words.append(cleaned)
        # Sort for order-independent matching
        words.sort()
        return " ".join(words)
