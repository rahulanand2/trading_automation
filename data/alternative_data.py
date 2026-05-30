"""
data/alternative_data.py — Base class and stubs for non-market data sources.

Each subclass represents an alternative data source that feeds into the
information edge layer. All are placeholders until their respective
connectors are built.

V2 module — feeds into brain/information_edge/.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional

log = logging.getLogger("alternative_data")


class AlternativeDataSource(ABC):
    """Base class for all alternative data sources.

    Subclasses must implement `fetch()` and `is_available()`.
    """

    @abstractmethod
    def fetch(self) -> dict:
        """Fetch the latest data from this source."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this data source is currently available."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of this data source."""
        ...


class NOAADataSource(AlternativeDataSource):
    """NOAA weather data for commodity price correlation.

    Will provide:
    - Temperature forecasts for agricultural regions (corn, wheat, soy)
    - Drought indices (Palmer Drought Severity Index)
    - Hurricane tracking data (energy commodity impact)
    - Precipitation anomalies (grain belt, coffee regions)

    Phase 4 implementation will connect to NOAA's Climate Data Online API
    and the Global Forecast System (GFS) model output.
    """

    @property
    def name(self) -> str:
        return "NOAA Weather"

    def is_available(self) -> bool:
        return False  # Not yet connected

    def fetch(self) -> dict:
        return {}

    def get_forecast(self, city: str) -> dict:
        """Get weather forecast for a city/region.

        TODO (Phase 4):
        - Call NOAA Climate Data Online API
        - Parse temperature, precipitation, wind forecasts
        - Map to commodity impact scores
        - Return: {"temperature_f": ..., "precipitation_in": ...,
                   "drought_index": ..., "commodity_impact": {...}}

        Args:
            city: City name or NOAA station ID.

        Returns:
            Empty dict (placeholder).
        """
        return {}


class NewsDataSource(AlternativeDataSource):
    """News headlines for sentiment and event detection.

    Will provide:
    - Crypto-specific news (regulatory, adoption, hacks)
    - Macro news (Fed decisions, CPI, employment)
    - Company earnings (for equity positions)
    - Geopolitical events (for forex, commodities)

    Phase 5 implementation will aggregate from multiple news APIs.
    """

    @property
    def name(self) -> str:
        return "News Feed"

    def is_available(self) -> bool:
        return False

    def fetch(self) -> dict:
        return {}

    def get_headlines(self, topic: str = "") -> list:
        """Get recent news headlines, optionally filtered by topic.

        TODO (Phase 5):
        - Aggregate from NewsAPI, CryptoCompare News, Bloomberg (if available)
        - NLP sentiment scoring per headline
        - Entity extraction for relevant tickers/markets
        - Return: [{"headline": ..., "source": ..., "sentiment": float,
                    "entities": [...], "published_at": ...}]

        Args:
            topic: Filter topic (e.g. "bitcoin", "fed", "earnings").

        Returns:
            Empty list (placeholder).
        """
        return []


class PolymarketDataSource(AlternativeDataSource):
    """Polymarket prediction market data for sentiment and probability signals.

    Provides:
    - Trending market prices as probability signals
    - Markets closing soon (high-urgency opportunities)
    - Category-filtered market data (crypto, politics, etc.)
    - Related market discovery for logical arbitrage

    Connects to the live Polymarket connector (connectors/polymarket/).
    """

    def __init__(self, scanner=None):
        self._scanner = scanner

    @property
    def name(self) -> str:
        return "Polymarket"

    def is_available(self) -> bool:
        if self._scanner is None:
            try:
                from connectors.polymarket.scanner import PolymarketScanner
                self._scanner = PolymarketScanner()
            except Exception:
                return False
        return True

    def fetch(self) -> dict:
        """Fetch trending markets and closing-soon markets."""
        if not self.is_available():
            return {}
        try:
            trending = self._scanner.get_trending_markets(limit=10)
            closing = self._scanner.get_markets_closing_soon(hours=24)
            return {
                "trending": trending,
                "closing_soon": closing,
                "source": "polymarket",
            }
        except Exception as e:
            log.warning(f"Polymarket data fetch failed: {e}")
            return {}

    def get_trending(self, limit: int = 10) -> list:
        """Get top markets by volume."""
        if not self.is_available():
            return []
        try:
            return self._scanner.get_trending_markets(limit=limit)
        except Exception as e:
            log.warning(f"Polymarket trending fetch failed: {e}")
            return []

    def get_closing_soon(self, hours: int = 24) -> list:
        """Get markets closing within N hours."""
        if not self.is_available():
            return []
        try:
            return self._scanner.get_markets_closing_soon(hours=hours)
        except Exception as e:
            log.warning(f"Polymarket closing-soon fetch failed: {e}")
            return []

    def get_by_category(self, category: str, limit: int = 20) -> list:
        """Get markets by category (crypto, politics, etc.)."""
        if not self.is_available():
            return []
        try:
            return self._scanner.get_markets_by_category(category, limit=limit)
        except Exception as e:
            log.warning(f"Polymarket category fetch failed: {e}")
            return []


class SocialDataSource(AlternativeDataSource):
    """Social media sentiment for crowd intelligence.

    Will provide:
    - Crypto Twitter/X sentiment (whale accounts, CT influencers)
    - Reddit wsb/crypto sentiment aggregation
    - Discord alpha group mentions
    - Prediction market social commentary

    Phase 5 implementation will use social listening APIs.
    """

    @property
    def name(self) -> str:
        return "Social Feed"

    def is_available(self) -> bool:
        return False

    def fetch(self) -> dict:
        return {}

    def get_sentiment(self, topic: str) -> dict:
        """Get social sentiment for a topic.

        TODO (Phase 5):
        - Aggregate mentions from Twitter, Reddit, Discord
        - Compute sentiment score (-1.0 bearish to +1.0 bullish)
        - Detect mention volume spikes (viral events)
        - Return: {"score": float, "volume": int, "trend": str,
                   "top_mentions": [...], "spike_detected": bool}

        Args:
            topic: Topic to analyze (e.g. "BTC", "SOL", "memecoins").

        Returns:
            Empty dict with neutral defaults (placeholder).
        """
        return {"score": 0.0, "volume": 0, "trend": "neutral",
                "top_mentions": [], "spike_detected": False}


class MetaculusDataSource(AlternativeDataSource):
    """Metaculus probability forecasts as alternative data signals.

    Provides calibrated probability estimates for geopolitical, science,
    AI, and macro events. Free API, no trading — signal only.

    Wraps connectors/prediction_markets/signal_feeds.MetaculusSignalFeed.
    """

    def __init__(self, feed=None):
        self._feed = feed

    @property
    def name(self) -> str:
        return "Metaculus"

    def is_available(self) -> bool:
        if self._feed is None:
            try:
                from connectors.prediction_markets.signal_feeds import MetaculusSignalFeed
                self._feed = MetaculusSignalFeed()
            except Exception:
                return False
        return True

    def fetch(self) -> dict:
        """Fetch is async — use get_forecasts() via asyncio instead."""
        return {"source": "metaculus", "note": "use async get_forecasts()"}

    def get_feed(self):
        """Return the underlying async MetaculusSignalFeed for direct use."""
        if self.is_available():
            return self._feed
        return None


class ManifoldDataSource(AlternativeDataSource):
    """Manifold Markets probability data as alternative data signals.

    200K+ markets covering broad topics. Play-money with sweepstakes.
    Useful for sentiment signals, market discovery, and trend detection.

    Wraps connectors/prediction_markets/signal_feeds.ManifoldSignalFeed.
    """

    def __init__(self, feed=None):
        self._feed = feed

    @property
    def name(self) -> str:
        return "Manifold"

    def is_available(self) -> bool:
        if self._feed is None:
            try:
                from connectors.prediction_markets.signal_feeds import ManifoldSignalFeed
                self._feed = ManifoldSignalFeed()
            except Exception:
                return False
        return True

    def fetch(self) -> dict:
        """Fetch is async — use get_markets() via asyncio instead."""
        return {"source": "manifold", "note": "use async get_markets()"}

    def get_feed(self):
        """Return the underlying async ManifoldSignalFeed for direct use."""
        if self.is_available():
            return self._feed
        return None
