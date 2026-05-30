"""
connectors/prediction_markets/signal_feeds.py — Read-only probability signal feeds.

These feeds provide calibrated probability data from external platforms
but do NOT support trading. They feed into the Probability Engine and
Information Edge Agent as additional signal sources.

Platforms:
  - Metaculus: Geopolitical, science, AI, macro forecasting
  - Manifold Markets: 200K+ markets, play-money + sweepstakes
  - FinFeedAPI: Cross-platform aggregator (Polymarket, Kalshi, etc.)

V2 module — part of the universal prediction market adapter layer.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

log = logging.getLogger("signal_feeds")

# ── Configuration ─────────────────────────────────────────────────────
METACULUS_API_URL = os.getenv("METACULUS_API_URL", "https://www.metaculus.com/api2")
MANIFOLD_API_URL = os.getenv("MANIFOLD_API_URL", "https://api.manifold.markets/v0")
FINFEED_API_URL = os.getenv("FINFEED_API_URL", "")
FINFEED_API_KEY = os.getenv("FINFEED_API_KEY", "")


class MetaculusSignalFeed:
    """Free probability signals from Metaculus API.

    Strong on geopolitical, science, AI, and macro forecasting.
    No real money, but excellent calibrated probability data.

    Usage:
        feed = MetaculusSignalFeed()
        forecasts = await feed.get_forecasts(category="economics")
    """

    def __init__(self, api_url: str = METACULUS_API_URL):
        self._api_url = api_url

    @property
    def name(self) -> str:
        return "Metaculus"

    async def get_forecasts(
        self, category: Optional[str] = None, limit: int = 50,
    ) -> list[dict]:
        """Get calibrated probability estimates from Metaculus.

        Args:
            category: Filter by topic (economics, science, ai, geopolitics).
            limit: Max results.

        Returns:
            List of dicts with id, title, probability, num_forecasters,
            resolution_date, category.
        """
        try:
            import aiohttp
            params = {"limit": limit, "order_by": "-activity", "status": "open"}
            if category:
                params["search"] = category

            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{self._api_url}/questions/",
                    params=params,
                ) as resp:
                    if resp.status != 200:
                        return []
                    data = await resp.json()
                    results = data.get("results", []) if isinstance(data, dict) else data
                    return [self._parse_question(q) for q in results[:limit]]
        except ImportError:
            log.debug("aiohttp not installed — Metaculus disabled")
            return []
        except Exception as e:
            log.debug(f"Metaculus fetch failed: {e}")
            return []

    async def is_available(self) -> bool:
        """Check if Metaculus API is reachable."""
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{self._api_url}/questions/", params={"limit": 1},
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as resp:
                    return resp.status == 200
        except Exception:
            return False

    def _parse_question(self, raw: dict) -> dict:
        """Parse a Metaculus question into our signal format."""
        community_prediction = raw.get("community_prediction", {})
        prob = 0.5
        if isinstance(community_prediction, dict):
            prob = community_prediction.get("full", {}).get("q2", 0.5)
        elif isinstance(community_prediction, (int, float)):
            prob = float(community_prediction)

        return {
            "id": raw.get("id", ""),
            "title": raw.get("title", ""),
            "probability": prob,
            "num_forecasters": raw.get("number_of_forecasters", 0),
            "resolution_date": raw.get("resolve_time", ""),
            "category": raw.get("group", {}).get("name", "") if isinstance(raw.get("group"), dict) else "",
            "url": raw.get("url", ""),
            "source": "metaculus",
        }


class ManifoldSignalFeed:
    """200K+ markets from Manifold Markets for sentiment signals.

    Play-money with sweepstakes mode. Best for: sentiment signals,
    market discovery, trend detection.

    Usage:
        feed = ManifoldSignalFeed()
        markets = await feed.get_markets(query="bitcoin")
    """

    def __init__(self, api_url: str = MANIFOLD_API_URL):
        self._api_url = api_url

    @property
    def name(self) -> str:
        return "Manifold"

    async def get_markets(
        self, query: Optional[str] = None, limit: int = 50,
    ) -> list[dict]:
        """Get market probabilities and volumes from Manifold.

        Args:
            query: Search query string.
            limit: Max results.

        Returns:
            List of dicts with id, title, probability, volume,
            num_traders, close_time, source.
        """
        try:
            import aiohttp
            params = {"limit": limit}
            if query:
                params["term"] = query

            endpoint = f"{self._api_url}/search-markets" if query else f"{self._api_url}/markets"

            async with aiohttp.ClientSession() as session:
                async with session.get(endpoint, params=params) as resp:
                    if resp.status != 200:
                        return []
                    data = await resp.json()
                    markets = data if isinstance(data, list) else data.get("results", [])
                    return [self._parse_market(m) for m in markets[:limit]]
        except ImportError:
            log.debug("aiohttp not installed — Manifold disabled")
            return []
        except Exception as e:
            log.debug(f"Manifold fetch failed: {e}")
            return []

    async def get_trending(self, limit: int = 20) -> list[dict]:
        """Get trending markets by volume."""
        return await self.get_markets(limit=limit)

    async def is_available(self) -> bool:
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{self._api_url}/markets", params={"limit": 1},
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as resp:
                    return resp.status == 200
        except Exception:
            return False

    def _parse_market(self, raw: dict) -> dict:
        return {
            "id": raw.get("id", ""),
            "title": raw.get("question", raw.get("title", "")),
            "probability": raw.get("probability", 0.5),
            "volume": raw.get("volume", 0),
            "num_traders": raw.get("uniqueBettorCount", 0),
            "close_time": raw.get("closeTime", ""),
            "url": raw.get("url", ""),
            "source": "manifold",
        }


class FinFeedAggregator:
    """Cross-platform aggregation from FinFeedAPI.

    Reads from Polymarket, Kalshi, Myriad, Manifold.
    Provides cross-platform sentiment even if you can't trade directly.
    Useful for logical arbitrage detection across platforms.

    Usage:
        feed = FinFeedAggregator()
        prices = await feed.get_cross_platform_prices("Trump wins 2028")
    """

    def __init__(
        self, api_url: str = FINFEED_API_URL, api_key: str = FINFEED_API_KEY,
    ):
        self._api_url = api_url
        self._api_key = api_key

    @property
    def name(self) -> str:
        return "FinFeedAPI"

    async def get_cross_platform_prices(self, event: str) -> dict:
        """Find the same event priced on multiple platforms.

        Args:
            event: Event description to search for.

        Returns:
            Dict mapping platform_name -> {probability, volume, market_id, url}.
            Empty if API unavailable.
        """
        if not self._api_url or not self._api_key:
            return {}

        try:
            import aiohttp
            headers = {"Authorization": f"Bearer {self._api_key}"}
            async with aiohttp.ClientSession(headers=headers) as session:
                async with session.get(
                    f"{self._api_url}/v1/search",
                    params={"q": event, "limit": 20},
                ) as resp:
                    if resp.status != 200:
                        return {}
                    data = await resp.json()
                    results = data if isinstance(data, list) else data.get("results", [])

                    # Group by platform
                    by_platform: dict[str, dict] = {}
                    for item in results:
                        platform = item.get("platform", "unknown")
                        if platform not in by_platform:
                            by_platform[platform] = {
                                "probability": item.get("probability", 0.5),
                                "volume": item.get("volume", 0),
                                "market_id": item.get("market_id", ""),
                                "url": item.get("url", ""),
                            }
                    return by_platform
        except ImportError:
            log.debug("aiohttp not installed — FinFeedAPI disabled")
            return {}
        except Exception as e:
            log.debug(f"FinFeedAPI fetch failed: {e}")
            return {}

    async def get_arbitrage_opportunities(self, min_spread: float = 0.05) -> list[dict]:
        """Find events with price discrepancies across platforms.

        Args:
            min_spread: Minimum probability difference to flag.

        Returns:
            List of dicts with event, platforms, spread, suggested_trade.
        """
        if not self._api_url or not self._api_key:
            return []

        try:
            import aiohttp
            headers = {"Authorization": f"Bearer {self._api_key}"}
            async with aiohttp.ClientSession(headers=headers) as session:
                async with session.get(
                    f"{self._api_url}/v1/arbitrage",
                    params={"min_spread": min_spread},
                ) as resp:
                    if resp.status != 200:
                        return []
                    data = await resp.json()
                    return data if isinstance(data, list) else data.get("opportunities", [])
        except Exception as e:
            log.debug(f"FinFeedAPI arbitrage fetch failed: {e}")
            return []

    async def is_available(self) -> bool:
        if not self._api_url or not self._api_key:
            return False
        try:
            import aiohttp
            headers = {"Authorization": f"Bearer {self._api_key}"}
            async with aiohttp.ClientSession(headers=headers) as session:
                async with session.get(
                    f"{self._api_url}/v1/health",
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as resp:
                    return resp.status == 200
        except Exception:
            return False
