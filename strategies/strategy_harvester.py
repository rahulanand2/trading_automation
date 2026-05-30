"""
Strategy Harvester — web scraper that searches for trading strategy ideas.

Runs every 72 hours in a background daemon thread. Searches Reddit
(r/algotrading, r/CryptoCurrency, r/daytrading), TradingView public ideas,
and crypto blog placeholders for posts mentioning technical indicators.

Relevant snippets are passed to a StrategyParser which attempts to convert
free-text descriptions into structured StrategySpec objects. Valid specs
are saved to the StrategyLibrary with source="harvested", status="testing".

All HTTP calls are wrapped in try/except with a 10-second timeout.
No API keys are hardcoded — sources requiring authentication are skipped
gracefully.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from typing import TYPE_CHECKING

import requests

if TYPE_CHECKING:
    pass  # StrategyLibrary and StrategyParser are duck-typed dependencies

log = logging.getLogger("strategy_harvester")

# Indicators we look for when filtering raw text for relevance.
_INDICATOR_PATTERN = re.compile(
    r"\b(rsi|macd|ema|bollinger|sma|moving\s*average|atr|adx|stochastic|"
    r"supertrend|cci|obv|vwap|ichimoku|fibonacci|renko|heikin|parabolic\s*sar|"
    r"donchian|keltner|williams\s*%r)\b",
    re.IGNORECASE,
)

_USER_AGENT = (
    "Mozilla/5.0 (compatible; StrategyHarvester/1.0; "
    "+https://github.com/coinbase-trading-bot)"
)

_REQUEST_TIMEOUT = 10  # seconds


class StrategyHarvester:
    """Background web scraper that searches for trading strategy ideas.

    Parameters
    ----------
    library
        A StrategyLibrary instance — must support ``library.add(spec, source, status)``.
    parser
        A StrategyParser instance — must support ``parser.parse(text) -> StrategySpec | None``.
    harvest_interval_h
        Hours between harvest cycles (default 72).
    """

    def __init__(
        self,
        library,
        parser,
        harvest_interval_h: float = 72.0,
    ) -> None:
        self._library = library
        self._parser = parser
        self._harvest_interval_h = harvest_interval_h

        self._running: bool = False
        self._thread: threading.Thread | None = None
        self._last_harvest: float = 0
        self.harvested_count: int = 0

        # Sources to search. Each dict has name, url_template, type.
        self._sources: list[dict] = [
            # Reddit — append .json to search URLs for JSON response
            {
                "name": "r/algotrading",
                "url_template": (
                    "https://www.reddit.com/r/algotrading/search.json"
                    "?q={query}&restrict_sr=on&sort=new&limit=5"
                ),
                "type": "reddit",
            },
            {
                "name": "r/CryptoCurrency",
                "url_template": (
                    "https://www.reddit.com/r/CryptoCurrency/search.json"
                    "?q={query}&restrict_sr=on&sort=new&limit=5"
                ),
                "type": "reddit",
            },
            {
                "name": "r/daytrading",
                "url_template": (
                    "https://www.reddit.com/r/daytrading/search.json"
                    "?q={query}&restrict_sr=on&sort=new&limit=5"
                ),
                "type": "reddit",
            },
            # TradingView — requires API key; skipped gracefully if unavailable
            {
                "name": "TradingView Ideas",
                "url_template": "",
                "type": "tradingview",
            },
            # Crypto blog placeholders
            {
                "name": "CryptoStrategyBlog",
                "url_template": "https://example.com/crypto-strategies?q={query}",
                "type": "blog",
            },
            {
                "name": "AlgoInsights",
                "url_template": "https://example.com/algo-insights?q={query}",
                "type": "blog",
            },
        ]

    # ── Public API ─────────────────────────────────────────────────

    def start(self) -> None:
        """Start the background daemon thread."""
        if self._running:
            log.warning("StrategyHarvester already running")
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._harvest_loop,
            name="StrategyHarvester",
            daemon=True,
        )
        self._thread.start()
        log.info(
            "StrategyHarvester started (harvest every %.1fh)",
            self._harvest_interval_h,
        )

    def stop(self) -> None:
        """Stop the background thread."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        log.info("StrategyHarvester stopped")

    def harvest_once(self) -> int:
        """Run one harvest cycle across all sources.

        Returns the number of new strategies harvested in this cycle.
        """
        cycle_count = 0
        queries = ["strategy", "indicator"]

        for source in self._sources:
            for query in queries:
                try:
                    snippets = self._fetch_source(source, query)
                except Exception:
                    log.exception(
                        "Error fetching source %s with query '%s'",
                        source["name"],
                        query,
                    )
                    continue

                # Filter for relevance — must mention a known indicator
                relevant = [s for s in snippets if _INDICATOR_PATTERN.search(s)]

                for snippet in relevant:
                    try:
                        spec = self._parser.parse(snippet)
                    except Exception:
                        log.debug(
                            "Parser error on snippet from %s",
                            source["name"],
                            exc_info=True,
                        )
                        continue

                    if spec is not None:
                        try:
                            self._library.add(
                                spec, source="harvested", status="testing"
                            )
                            cycle_count += 1
                            log.info(
                                "Harvested strategy '%s' from %s",
                                getattr(spec, "name", "unnamed"),
                                source["name"],
                            )
                        except Exception:
                            log.exception(
                                "Error saving harvested spec from %s",
                                source["name"],
                            )

        self.harvested_count += cycle_count
        self._last_harvest = time.time()
        log.info(
            "Harvest cycle complete: %d new strategies (%d total)",
            cycle_count,
            self.harvested_count,
        )
        return cycle_count

    def stats(self) -> dict:
        """Return harvester statistics."""
        return {
            "harvested_count": self.harvested_count,
            "last_harvest": self._last_harvest,
            "sources_count": len(self._sources),
            "sources": [s["name"] for s in self._sources],
            "running": self._running,
            "interval_hours": self._harvest_interval_h,
        }

    # ── Background loop ────────────────────────────────────────────

    def _harvest_loop(self) -> None:
        """Background loop — calls harvest_once() every harvest_interval_h."""
        interval_s = self._harvest_interval_h * 3600.0

        while self._running:
            try:
                self.harvest_once()
            except Exception:
                log.exception("StrategyHarvester cycle error")

            # Sleep in small increments so stop() is responsive
            deadline = time.monotonic() + interval_s
            while self._running and time.monotonic() < deadline:
                time.sleep(min(5.0, deadline - time.monotonic()))

    # ── Source fetchers ────────────────────────────────────────────

    def _fetch_source(self, source: dict, query: str) -> list[str]:
        """Fetch raw text snippets from a single source.

        Returns a list of up to 5 text snippets. Never raises — returns
        an empty list on any failure.
        """
        source_type = source["type"]

        if source_type == "reddit":
            return self._fetch_reddit(source, query)
        elif source_type == "tradingview":
            return self._fetch_tradingview(source, query)
        elif source_type == "blog":
            return self._fetch_blog(source, query)
        else:
            log.warning("Unknown source type: %s", source_type)
            return []

    def _fetch_reddit(self, source: dict, query: str) -> list[str]:
        """Fetch top 5 Reddit search results as text snippets."""
        url = source["url_template"].format(query=query)
        headers = {"User-Agent": _USER_AGENT}

        try:
            resp = requests.get(url, headers=headers, timeout=_REQUEST_TIMEOUT)
            resp.raise_for_status()
        except requests.RequestException as exc:
            log.debug(
                "Reddit fetch failed for %s: %s", source["name"], exc
            )
            return []

        try:
            data = resp.json()
        except (ValueError, KeyError):
            log.debug("Failed to parse Reddit JSON from %s", source["name"])
            return []

        snippets: list[str] = []
        children = data.get("data", {}).get("children", [])

        for child in children[:5]:
            post_data = child.get("data", {})
            title = post_data.get("title", "")
            selftext = post_data.get("selftext", "")
            # Combine title and body, truncate to keep reasonable size
            text = f"{title}\n{selftext}".strip()
            if text:
                snippets.append(text[:2000])

        log.debug(
            "Reddit %s: fetched %d snippets for query '%s'",
            source["name"],
            len(snippets),
            query,
        )
        return snippets

    def _fetch_tradingview(self, source: dict, query: str) -> list[str]:
        """Fetch TradingView public ideas.

        TradingView requires an API key for programmatic access.
        Returns empty list if no key is available (never hardcode keys).
        """
        # Conservative choice: TradingView has no stable public JSON API for
        # ideas. Rather than scraping HTML (fragile) or hardcoding an API key,
        # we skip this source gracefully until proper API access is configured.
        log.debug(
            "TradingView source skipped — no public API key configured"
        )
        return []

    def _fetch_blog(self, source: dict, query: str) -> list[str]:
        """Fetch from crypto blog sources (placeholder).

        Blog sources are placeholders — logs intent and returns empty.
        Real implementation would require per-blog HTML parsing which is
        fragile and outside the scope of automated harvesting.
        """
        log.debug(
            "Would search blog '%s' for query '%s' — placeholder, skipping",
            source["name"],
            query,
        )
        return []
