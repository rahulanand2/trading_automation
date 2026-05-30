"""
connectors/fmp/client.py — Financial Modeling Prep API connector.

Provides access to economic calendar, earnings data, stock quotes,
financials, institutional holders, and historical prices.

Free tier: 250 requests/day. Set FMP_API_KEY environment variable.
Docs: https://site.financialmodelingprep.com/developer/docs
"""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta
from typing import Optional

log = logging.getLogger("fmp_client")

BASE_URL = "https://financialmodelingprep.com/api/v3"

# Rate limiting for free tier
_DAILY_LIMIT = 250
_MIN_INTERVAL_SECONDS = 0.5


class FMPClient:
    """Async-capable FMP API client with caching and rate limiting.

    Usage:
        client = FMPClient()
        calendar = await client.get_economic_calendar()
        earnings = await client.get_earnings_calendar()
        quote = await client.get_quote("AAPL")
    """

    def __init__(self, api_key: Optional[str] = None):
        self._api_key = api_key or os.environ.get("FMP_API_KEY", "")
        self._session = None
        self._request_count = 0
        self._last_request_time = 0.0
        self._cache: dict[str, tuple[float, any]] = {}
        self._cache_ttl = 300  # 5 minutes

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    @property
    def requests_remaining(self) -> int:
        return max(0, _DAILY_LIMIT - self._request_count)

    async def _get_session(self):
        if self._session is None:
            try:
                import aiohttp
                self._session = aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=30)
                )
            except ImportError:
                raise ImportError("aiohttp required: pip install aiohttp")
        return self._session

    async def _request(self, endpoint: str, params: Optional[dict] = None) -> dict | list:
        """Make a rate-limited, cached API request.

        Args:
            endpoint: API endpoint path (e.g., '/economic_calendar').
            params: Additional query parameters.

        Returns:
            Parsed JSON response.
        """
        if not self._api_key:
            log.warning("FMP_API_KEY not set — returning empty response")
            return {}

        # Cache check
        cache_key = f"{endpoint}:{params}"
        now = time.time()
        if cache_key in self._cache:
            cached_time, cached_data = self._cache[cache_key]
            if now - cached_time < self._cache_ttl:
                return cached_data

        # Rate limit
        elapsed = now - self._last_request_time
        if elapsed < _MIN_INTERVAL_SECONDS:
            import asyncio
            await asyncio.sleep(_MIN_INTERVAL_SECONDS - elapsed)

        if self._request_count >= _DAILY_LIMIT:
            log.warning("FMP daily request limit reached")
            return {}

        session = await self._get_session()
        url = f"{BASE_URL}{endpoint}"
        query = {"apikey": self._api_key}
        if params:
            query.update(params)

        try:
            async with session.get(url, params=query) as resp:
                self._request_count += 1
                self._last_request_time = time.time()

                if resp.status == 200:
                    data = await resp.json()
                    self._cache[cache_key] = (time.time(), data)
                    return data
                elif resp.status == 429:
                    log.warning("FMP rate limit hit (429)")
                    return {}
                else:
                    log.warning(f"FMP API error {resp.status}: {endpoint}")
                    return {}
        except Exception as e:
            log.error(f"FMP request failed: {e}")
            return {}

    # ── Economic Calendar ─────────────────────────────────────────────

    async def get_economic_calendar(
        self,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> list:
        """Fetch upcoming economic events.

        Args:
            from_date: Start date (YYYY-MM-DD). Defaults to today.
            to_date: End date (YYYY-MM-DD). Defaults to +7 days.

        Returns:
            List of economic events with date, event, country, impact, etc.
        """
        if not from_date:
            from_date = datetime.now().strftime("%Y-%m-%d")
        if not to_date:
            to_date = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")

        result = await self._request(
            "/economic_calendar",
            {"from": from_date, "to": to_date},
        )
        return result if isinstance(result, list) else []

    # ── Earnings Calendar ─────────────────────────────────────────────

    async def get_earnings_calendar(
        self,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> list:
        """Fetch upcoming earnings announcements.

        Args:
            from_date: Start date (YYYY-MM-DD). Defaults to today.
            to_date: End date (YYYY-MM-DD). Defaults to +7 days.

        Returns:
            List of earnings events.
        """
        if not from_date:
            from_date = datetime.now().strftime("%Y-%m-%d")
        if not to_date:
            to_date = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")

        result = await self._request(
            "/earning_calendar",
            {"from": from_date, "to": to_date},
        )
        return result if isinstance(result, list) else []

    # ── Stock Quotes ──────────────────────────────────────────────────

    async def get_quote(self, symbol: str) -> dict:
        """Get real-time stock quote.

        Args:
            symbol: Stock ticker (e.g., 'AAPL').

        Returns:
            Dict with price, change, volume, etc.
        """
        result = await self._request(f"/quote/{symbol.upper()}")
        if isinstance(result, list) and result:
            return result[0]
        return {}

    async def get_batch_quotes(self, symbols: list[str]) -> list:
        """Get quotes for multiple symbols.

        Args:
            symbols: List of tickers (e.g., ['AAPL', 'MSFT']).

        Returns:
            List of quote dicts.
        """
        joined = ",".join(s.upper() for s in symbols[:50])
        result = await self._request(f"/quote/{joined}")
        return result if isinstance(result, list) else []

    # ── Financial Statements ──────────────────────────────────────────

    async def get_income_statement(
        self, symbol: str, period: str = "annual", limit: int = 5,
    ) -> list:
        """Get income statements.

        Args:
            symbol: Stock ticker.
            period: 'annual' or 'quarter'.
            limit: Number of periods.

        Returns:
            List of income statement dicts.
        """
        result = await self._request(
            f"/income-statement/{symbol.upper()}",
            {"period": period, "limit": str(limit)},
        )
        return result if isinstance(result, list) else []

    async def get_balance_sheet(
        self, symbol: str, period: str = "annual", limit: int = 5,
    ) -> list:
        result = await self._request(
            f"/balance-sheet-statement/{symbol.upper()}",
            {"period": period, "limit": str(limit)},
        )
        return result if isinstance(result, list) else []

    # ── Institutional Holders ─────────────────────────────────────────

    async def get_institutional_holders(self, symbol: str) -> list:
        """Get institutional holders for a stock.

        Args:
            symbol: Stock ticker.

        Returns:
            List of institutional holder dicts.
        """
        result = await self._request(
            f"/institutional-holder/{symbol.upper()}"
        )
        return result if isinstance(result, list) else []

    # ── Historical Prices ─────────────────────────────────────────────

    async def get_historical_prices(
        self,
        symbol: str,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> list:
        """Get historical daily prices.

        Args:
            symbol: Stock ticker.
            from_date: Start date (YYYY-MM-DD).
            to_date: End date (YYYY-MM-DD).

        Returns:
            List of OHLCV dicts.
        """
        params = {}
        if from_date:
            params["from"] = from_date
        if to_date:
            params["to"] = to_date

        result = await self._request(
            f"/historical-price-full/{symbol.upper()}",
            params or None,
        )
        if isinstance(result, dict):
            return result.get("historical", [])
        return []

    # ── Key Metrics ───────────────────────────────────────────────────

    async def get_key_metrics(
        self, symbol: str, period: str = "annual", limit: int = 5,
    ) -> list:
        """Get key financial metrics (PE, PB, ROE, etc.).

        Args:
            symbol: Stock ticker.
            period: 'annual' or 'quarter'.
            limit: Number of periods.

        Returns:
            List of metrics dicts.
        """
        result = await self._request(
            f"/key-metrics/{symbol.upper()}",
            {"period": period, "limit": str(limit)},
        )
        return result if isinstance(result, list) else []

    # ── Health Check ──────────────────────────────────────────────────

    async def health_check(self) -> bool:
        """Check if FMP API is accessible and key is valid."""
        if not self._api_key:
            return False
        try:
            result = await self._request("/quote/AAPL")
            if isinstance(result, list) and result:
                return True
            return isinstance(result, dict) and bool(result)
        except Exception:
            return False

    async def close(self):
        """Close the HTTP session."""
        if self._session:
            await self._session.close()
            self._session = None
