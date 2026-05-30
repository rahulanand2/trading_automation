"""
brain/information_edge/news_pipeline.py — News ingestion pipeline.

Aggregates news from multiple tiers of sources, scores each item for
novelty, reliability, and impact, then feeds scored items to the
InformationEdge agent for analysis.

Tiers:
  1 (60s):  Government feeds, central bank announcements (BoE, Fed, ECB, ONS)
  2 (5min): Reuters, Bloomberg, AP, BBC, FT (via NewsAPI)
  3 (2min): Social (X/Twitter curated, Reddit) — placeholder

V2 module — part of the Information Edge layer.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import aiohttp

log = logging.getLogger("news_pipeline")

# ── Source configuration ──────────────────────────────────────────────
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")
NEWSAPI_BASE = "https://newsapi.org/v2"

# Tier 1: Official sources (RSS-based, polled every 60s)
TIER1_FEEDS: dict[str, str] = {
    "boe": "https://www.bankofengland.co.uk/rss/news",
    "fed": "https://www.federalreserve.gov/feeds/press_all.xml",
    "ecb": "https://www.ecb.europa.eu/rss/press.html",
    "ons": "https://www.ons.gov.uk/rss",
}

# Tier 2: Major news (via NewsAPI, polled every 5min)
TIER2_DOMAINS = "reuters.com,bbc.co.uk,ft.com,bloomberg.com,apnews.com"

# Source reliability scores (0.0-1.0)
SOURCE_RELIABILITY: dict[str, float] = {
    "boe": 1.0,
    "fed": 1.0,
    "ecb": 1.0,
    "ons": 1.0,
    "reuters.com": 0.95,
    "bloomberg.com": 0.95,
    "ft.com": 0.90,
    "bbc.co.uk": 0.85,
    "apnews.com": 0.85,
    "newsapi": 0.75,
    "reddit": 0.40,
    "twitter": 0.35,
}

# Impact keyword scoring
IMPACT_KEYWORDS: dict[str, float] = {
    "rate cut": 0.9, "rate hike": 0.9, "interest rate": 0.8,
    "inflation": 0.8, "cpi": 0.8, "employment": 0.7,
    "recession": 0.9, "gdp": 0.7, "trade war": 0.8,
    "tariff": 0.7, "sanctions": 0.7, "election": 0.8,
    "resign": 0.8, "prime minister": 0.7, "president": 0.7,
    "emergency": 0.9, "crisis": 0.8, "war": 0.9,
    "default": 0.9, "bankruptcy": 0.8, "regulation": 0.6,
    "bitcoin": 0.5, "crypto": 0.5, "etf approval": 0.7,
    "fed meeting": 0.8, "fomc": 0.8, "boe meeting": 0.8,
    "quantitative easing": 0.7, "quantitative tightening": 0.7,
}

DB_PATH = "data/news_cache.db"


class NewsPipeline:
    """Multi-tier news ingestion with deduplication and scoring.

    Usage:
        pipeline = NewsPipeline()
        await pipeline.refresh()  # Fetch from all tiers
        news = pipeline.get_latest_news(limit=20)
        event_news = pipeline.get_news_for_event("BoE rate decision")
    """

    def __init__(self, db_path: str = DB_PATH):
        self._db_path = db_path
        self._session: Optional[aiohttp.ClientSession] = None
        self._last_tier1_fetch = 0.0
        self._last_tier2_fetch = 0.0
        self._last_tier3_fetch = 0.0
        self._init_db()

    def _init_db(self) -> None:
        """Initialize SQLite database for deduplication and history."""
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS news_items (
                content_hash TEXT PRIMARY KEY,
                headline TEXT NOT NULL,
                source TEXT NOT NULL,
                tier INTEGER NOT NULL,
                url TEXT DEFAULT '',
                published_at TEXT DEFAULT '',
                fetched_at TEXT NOT NULL,
                reliability_score REAL DEFAULT 0.0,
                impact_score REAL DEFAULT 0.0,
                novelty_score REAL DEFAULT 1.0,
                categories TEXT DEFAULT '[]'
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_news_fetched
            ON news_items(fetched_at DESC)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_news_impact
            ON news_items(impact_score DESC)
        """)
        conn.commit()
        conn.close()

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def close(self) -> None:
        if self._session:
            await self._session.close()

    def _content_hash(self, headline: str, source: str) -> str:
        """Generate deduplication hash."""
        content = f"{headline.lower().strip()}|{source.lower()}"
        return hashlib.sha256(content.encode()).hexdigest()[:32]

    def _score_impact(self, headline: str) -> float:
        """Score headline for market impact (0.0-1.0)."""
        headline_lower = headline.lower()
        max_score = 0.0
        for keyword, score in IMPACT_KEYWORDS.items():
            if keyword in headline_lower:
                max_score = max(max_score, score)
        return max_score

    def _score_reliability(self, source: str) -> float:
        """Score source reliability."""
        source_lower = source.lower()
        for key, score in SOURCE_RELIABILITY.items():
            if key in source_lower:
                return score
        return 0.50  # Unknown source default

    def _store_item(
        self,
        headline: str,
        source: str,
        tier: int,
        url: str = "",
        published_at: str = "",
        categories: Optional[list[str]] = None,
    ) -> bool:
        """Store a news item with deduplication. Returns True if new."""
        content_hash = self._content_hash(headline, source)
        conn = sqlite3.connect(self._db_path)
        try:
            existing = conn.execute(
                "SELECT 1 FROM news_items WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
            if existing:
                return False  # Duplicate

            conn.execute(
                """INSERT INTO news_items
                   (content_hash, headline, source, tier, url, published_at,
                    fetched_at, reliability_score, impact_score, categories)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    content_hash, headline, source, tier, url, published_at,
                    datetime.now(timezone.utc).isoformat(),
                    self._score_reliability(source),
                    self._score_impact(headline),
                    json.dumps(categories or []),
                ),
            )
            conn.commit()
            return True
        finally:
            conn.close()

    async def _fetch_tier1_rss(self) -> int:
        """Fetch Tier 1 RSS feeds (government/central bank)."""
        count = 0
        session = await self._get_session()

        for source_name, feed_url in TIER1_FEEDS.items():
            try:
                async with session.get(
                    feed_url, timeout=aiohttp.ClientTimeout(total=10)
                ) as resp:
                    if resp.status != 200:
                        continue
                    text = await resp.text()

                # Simple XML headline extraction (avoid feedparser dependency)
                items = _extract_rss_items(text)
                for item in items[:20]:
                    if self._store_item(
                        headline=item["title"],
                        source=source_name,
                        tier=1,
                        url=item.get("link", ""),
                        published_at=item.get("pubDate", ""),
                    ):
                        count += 1
            except Exception as e:
                log.debug(f"Tier 1 fetch failed for {source_name}: {e}")

        return count

    async def _fetch_tier2_newsapi(self) -> int:
        """Fetch Tier 2 headlines via NewsAPI."""
        if not NEWSAPI_KEY:
            log.debug("NewsAPI key not set, skipping Tier 2")
            return 0

        count = 0
        session = await self._get_session()

        url = (
            f"{NEWSAPI_BASE}/everything?"
            f"domains={TIER2_DOMAINS}&"
            f"language=en&sortBy=publishedAt&pageSize=50&"
            f"apiKey={NEWSAPI_KEY}"
        )

        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status != 200:
                    log.warning(f"NewsAPI returned {resp.status}")
                    return 0
                data = await resp.json()

            for article in data.get("articles", []):
                headline = article.get("title", "")
                source = article.get("source", {}).get("name", "newsapi")
                if headline and headline != "[Removed]":
                    if self._store_item(
                        headline=headline,
                        source=source,
                        tier=2,
                        url=article.get("url", ""),
                        published_at=article.get("publishedAt", ""),
                    ):
                        count += 1
        except Exception as e:
            log.warning(f"Tier 2 NewsAPI fetch failed: {e}")

        return count

    async def refresh(self) -> dict[str, int]:
        """Fetch news from all tiers based on their polling intervals.

        Returns:
            Dict of {tier: new_items_count}.
        """
        now = time.monotonic()
        result = {"tier1": 0, "tier2": 0, "tier3": 0}

        # Tier 1: every 60 seconds
        if now - self._last_tier1_fetch >= 60:
            result["tier1"] = await self._fetch_tier1_rss()
            self._last_tier1_fetch = now

        # Tier 2: every 5 minutes
        if now - self._last_tier2_fetch >= 300:
            result["tier2"] = await self._fetch_tier2_newsapi()
            self._last_tier2_fetch = now

        # Tier 3: placeholder (social media — requires API access)
        # TODO: Implement X/Twitter and Reddit feeds

        total = sum(result.values())
        if total > 0:
            log.info(f"News refresh: {total} new items ({result})")
        return result

    def get_latest_news(
        self,
        limit: int = 20,
        min_impact: float = 0.0,
        categories: Optional[list[str]] = None,
    ) -> list[dict]:
        """Get latest news items from the cache.

        Args:
            limit: Maximum items to return.
            min_impact: Minimum impact score filter.
            categories: Optional category filter.

        Returns:
            List of news dicts sorted by fetched_at DESC.
        """
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            query = """
                SELECT headline, source, tier, url, published_at,
                       fetched_at, reliability_score, impact_score, categories
                FROM news_items
                WHERE impact_score >= ?
                ORDER BY fetched_at DESC
                LIMIT ?
            """
            rows = conn.execute(query, (min_impact, limit * 3)).fetchall()

            results = []
            for row in rows:
                item = dict(row)
                item_cats = json.loads(item.get("categories", "[]"))
                if categories:
                    if not any(c in item_cats for c in categories):
                        continue
                results.append(item)
                if len(results) >= limit:
                    break

            return results
        finally:
            conn.close()

    def get_news_for_event(
        self,
        event_description: str,
        limit: int = 10,
    ) -> list[dict]:
        """Find news relevant to a specific event.

        Searches headlines for keyword overlap with the event description.

        Args:
            event_description: Description of the event/market.
            limit: Max results.

        Returns:
            Relevant news items sorted by impact score.
        """
        keywords = _extract_search_keywords(event_description)
        if not keywords:
            return []

        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            # Fetch recent items and score by keyword relevance
            rows = conn.execute("""
                SELECT headline, source, tier, url, published_at,
                       fetched_at, reliability_score, impact_score
                FROM news_items
                ORDER BY fetched_at DESC
                LIMIT 500
            """).fetchall()

            scored = []
            for row in rows:
                headline_lower = row["headline"].lower()
                match_count = sum(1 for kw in keywords if kw in headline_lower)
                if match_count > 0:
                    relevance = match_count / len(keywords)
                    scored.append((relevance, dict(row)))

            scored.sort(key=lambda x: (x[0], x[1]["impact_score"]), reverse=True)
            return [item for _, item in scored[:limit]]
        finally:
            conn.close()

    def get_item_count(self) -> int:
        """Total items in the cache."""
        conn = sqlite3.connect(self._db_path)
        try:
            row = conn.execute("SELECT COUNT(*) FROM news_items").fetchone()
            return row[0] if row else 0
        finally:
            conn.close()

    def cleanup_old(self, days: int = 7) -> int:
        """Remove items older than N days."""
        cutoff = datetime.now(timezone.utc).isoformat()[:10]  # Simplified
        conn = sqlite3.connect(self._db_path)
        try:
            cursor = conn.execute(
                "DELETE FROM news_items WHERE fetched_at < ?",
                (cutoff,),
            )
            conn.commit()
            return cursor.rowcount
        finally:
            conn.close()


def _extract_rss_items(xml_text: str) -> list[dict]:
    """Simple RSS/XML title+link extraction without feedparser."""
    items = []
    # Split by <item> tags
    parts = xml_text.split("<item>")[1:]  # Skip before first <item>
    for part in parts[:30]:
        title = _extract_tag(part, "title")
        link = _extract_tag(part, "link")
        pub_date = _extract_tag(part, "pubDate")
        if title:
            items.append({
                "title": title,
                "link": link or "",
                "pubDate": pub_date or "",
            })
    return items


def _extract_tag(text: str, tag: str) -> str:
    """Extract content of an XML tag."""
    start_tag = f"<{tag}>"
    end_tag = f"</{tag}>"
    start = text.find(start_tag)
    end = text.find(end_tag)
    if start >= 0 and end > start:
        content = text[start + len(start_tag):end]
        # Strip CDATA
        content = content.replace("<![CDATA[", "").replace("]]>", "")
        return content.strip()
    return ""


def _extract_search_keywords(text: str) -> list[str]:
    """Extract meaningful keywords for news search."""
    stop_words = {
        "the", "a", "an", "is", "be", "to", "of", "in", "by", "on",
        "at", "for", "and", "or", "not", "will", "with", "this", "that",
        "it", "its", "do", "does", "did", "has", "have", "had", "was",
        "were", "been", "what", "when", "where", "which", "above", "below",
    }
    words = []
    for word in text.lower().split():
        cleaned = "".join(c for c in word if c.isalnum())
        if cleaned and cleaned not in stop_words and len(cleaned) > 2:
            words.append(cleaned)
    return words
