"""
connectors/polymarket/scanner.py — Polymarket market discovery and scanning.

Provides market search, trending markets, category filtering,
and detailed market information for opportunity detection.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone, timedelta
from typing import Optional

from connectors.polymarket.client import PolymarketClient, OrderbookEmptyError
from connectors.polymarket.config import SUPPORTED_CATEGORIES

log = logging.getLogger("polymarket_scanner")


class PolymarketScanner:
    """Market discovery and scanning for Polymarket.

    Usage:
        scanner = PolymarketScanner()
        trending = scanner.get_trending_markets(limit=10)
        closing = scanner.get_markets_closing_soon(hours=12)
        details = scanner.get_market_details(market_id)
    """

    def __init__(self, client: Optional[PolymarketClient] = None):
        self._client = client or PolymarketClient()

    def search_markets(self, query: str, limit: int = 50) -> list[dict]:
        """Search markets by keyword query.

        Args:
            query: Search query string.
            limit: Max results to return.

        Returns:
            List of matching market summaries.
        """
        markets = self._client.get_markets(limit=200)
        query_lower = query.lower()
        matches = []
        for m in markets:
            question = (m.get("question") or m.get("title") or "").lower()
            description = (m.get("description") or "").lower()
            if query_lower in question or query_lower in description:
                matches.append(self._summarize_market(m))
                if len(matches) >= limit:
                    break
        return matches

    def get_trending_markets(self, limit: int = 20) -> list[dict]:
        """Get top markets by 24h volume.

        Args:
            limit: Max markets to return.

        Returns:
            List of market summaries sorted by volume descending.
        """
        markets = self._client.get_markets(limit=200)
        # Sort by volume (desc)
        for m in markets:
            m["_volume"] = float(m.get("volume", 0) or m.get("volume24hr", 0) or 0)
        markets.sort(key=lambda m: m["_volume"], reverse=True)
        return [self._summarize_market(m) for m in markets[:limit]]

    def get_markets_by_category(self, category: str, limit: int = 50) -> list[dict]:
        """Get markets filtered by category.

        Args:
            category: Category name (crypto, politics, weather, sports, etc.)
            limit: Max results to return.

        Returns:
            List of matching market summaries.
        """
        category_lower = category.lower()
        if category_lower not in SUPPORTED_CATEGORIES:
            log.warning(f"Unknown category '{category}', supported: {SUPPORTED_CATEGORIES}")

        markets = self._client.get_markets(limit=200)
        matches = []
        for m in markets:
            tags = [t.lower() for t in (m.get("tags") or [])]
            market_category = (m.get("category") or "").lower()
            question = (m.get("question") or m.get("title") or "").lower()

            if (category_lower in tags
                    or category_lower == market_category
                    or category_lower in question):
                matches.append(self._summarize_market(m))
                if len(matches) >= limit:
                    break
        return matches

    def get_markets_closing_soon(self, hours: int = 24) -> list[dict]:
        """Get markets closing within N hours.

        Args:
            hours: Time horizon in hours.

        Returns:
            List of market summaries for markets about to resolve,
            sorted by closest resolution first.
        """
        cutoff = datetime.now(timezone.utc) + timedelta(hours=hours)
        markets = self._client.get_markets(limit=200)
        closing = []

        for m in markets:
            end_date_str = m.get("end_date_iso") or m.get("endDate") or ""
            if not end_date_str:
                continue
            try:
                end_date = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
                if end_date <= cutoff and end_date > datetime.now(timezone.utc):
                    summary = self._summarize_market(m)
                    summary["hours_remaining"] = max(
                        0, (end_date - datetime.now(timezone.utc)).total_seconds() / 3600
                    )
                    closing.append(summary)
            except (ValueError, TypeError):
                continue

        closing.sort(key=lambda m: m.get("hours_remaining", float("inf")))
        return closing

    def get_market_details(self, market_id: str) -> dict:
        """Get full details for a market including orderbook depth.

        Args:
            market_id: The condition_id or slug.

        Returns:
            Dict with question, description, end_date, prices,
            volume, liquidity, orderbook depth, unique traders.
        """
        market = self._client.get_market(market_id)
        if not market:
            return {}

        # Extract token IDs for orderbook lookup
        tokens = market.get("tokens") or market.get("clobTokenIds") or []
        yes_token = ""
        no_token = ""
        if isinstance(tokens, list) and len(tokens) >= 2:
            if isinstance(tokens[0], dict):
                yes_token = tokens[0].get("token_id", "")
                no_token = tokens[1].get("token_id", "")
            else:
                yes_token = str(tokens[0])
                no_token = str(tokens[1]) if len(tokens) > 1 else ""

        # Get prices
        yes_price = float(market.get("outcomePrices", [0.5, 0.5])[0]
                          if isinstance(market.get("outcomePrices"), list)
                          else market.get("bestBid", 0.5))
        no_price = round(1.0 - yes_price, 4)

        # Try to get orderbook depth
        bid_depth = 0.0
        ask_depth = 0.0
        spread = 0.0
        if yes_token:
            try:
                depth = self._client.get_orderbook_depth(yes_token)
                bid_depth = depth["bid_depth_usd"]
                ask_depth = depth["ask_depth_usd"]
                spread = depth["spread"]
            except (OrderbookEmptyError, Exception) as e:
                log.debug(f"Could not get orderbook depth for {market_id}: {e}")

        return {
            "market_id": market.get("condition_id") or market.get("id") or market_id,
            "question": market.get("question") or market.get("title") or "",
            "description": market.get("description") or "",
            "end_date": market.get("end_date_iso") or market.get("endDate") or "",
            "yes_price": yes_price,
            "no_price": no_price,
            "spread": spread,
            "volume_24h": float(market.get("volume24hr") or market.get("volume", 0) or 0),
            "total_volume": float(market.get("volumeNum") or market.get("volume", 0) or 0),
            "liquidity": float(market.get("liquidity") or 0),
            "bid_depth_usd": bid_depth,
            "ask_depth_usd": ask_depth,
            "total_depth_usd": bid_depth + ask_depth,
            "unique_traders": int(market.get("uniqueTraders") or market.get("numTraders", 0) or 0),
            "yes_token": yes_token,
            "no_token": no_token,
            "category": market.get("category") or "",
            "tags": market.get("tags") or [],
            "active": market.get("active", True),
        }

    def get_related_markets(self, market_id: str, limit: int = 10) -> list[dict]:
        """Find markets logically related to a given market.

        Extracts keywords from the source market's question and searches
        for other active markets with overlapping terms. Feeds into the
        logical arbitrage detector (Phase 3).

        Args:
            market_id: The condition_id of the source market.
            limit: Max related markets to return.

        Returns:
            List of related market summaries, sorted by keyword overlap.
        """
        source = self._client.get_market(market_id)
        if not source:
            return []

        question = (source.get("question") or source.get("title") or "").lower()

        # Extract meaningful keywords (>3 chars, skip stop words)
        stop_words = {
            "will", "the", "this", "that", "with", "from", "have", "been",
            "what", "when", "where", "which", "there", "their", "about",
            "before", "after", "above", "below", "more", "than", "other",
            "does", "than", "over", "under", "between",
        }
        words = set()
        for w in question.split():
            cleaned = "".join(c for c in w if c.isalnum())
            if len(cleaned) > 3 and cleaned not in stop_words:
                words.add(cleaned)

        if not words:
            return []

        # Score all other markets by keyword overlap
        all_markets = self._client.get_markets(limit=200)
        scored = []
        for m in all_markets:
            m_id = m.get("condition_id") or m.get("id") or ""
            if m_id == market_id:
                continue  # Skip self
            m_question = (m.get("question") or m.get("title") or "").lower()
            m_desc = (m.get("description") or "").lower()
            m_text = m_question + " " + m_desc

            overlap = sum(1 for w in words if w in m_text)
            if overlap > 0:
                summary = self._summarize_market(m)
                summary["keyword_overlap"] = overlap
                scored.append(summary)

        scored.sort(key=lambda x: x["keyword_overlap"], reverse=True)
        return scored[:limit]

    # ── Internal Helpers ─────────────────────────────────────────────

    def _summarize_market(self, market: dict) -> dict:
        """Create a compact summary dict from a raw market response."""
        # Extract prices from various API formats
        outcome_prices = market.get("outcomePrices")
        if isinstance(outcome_prices, list) and len(outcome_prices) >= 2:
            yes_price = float(outcome_prices[0])
        else:
            yes_price = float(market.get("bestBid", 0.5))

        return {
            "market_id": market.get("condition_id") or market.get("id") or "",
            "question": market.get("question") or market.get("title") or "",
            "yes_price": yes_price,
            "no_price": round(1.0 - yes_price, 4),
            "volume_24h": float(market.get("volume24hr") or market.get("volume", 0) or 0),
            "liquidity": float(market.get("liquidity") or 0),
            "end_date": market.get("end_date_iso") or market.get("endDate") or "",
            "category": market.get("category") or "",
            "active": market.get("active", True),
        }
