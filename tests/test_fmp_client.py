"""
tests/test_fmp_client.py — Tests for the FMP API connector.

Tests client initialization, rate limiting, caching, endpoint URL
construction, error handling, and response parsing.
All tests use mocked HTTP responses — no real API calls.
"""
from __future__ import annotations

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from connectors.fmp.client import FMPClient, BASE_URL, _DAILY_LIMIT


def run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ── Mock Response Helper ──────────────────────────────────────────────

class MockResponse:
    """Mock aiohttp response."""

    def __init__(self, data, status=200):
        self._data = data
        self.status = status

    async def json(self):
        return self._data

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass


class MockSession:
    """Mock aiohttp session."""

    def __init__(self, responses: dict = None):
        self._responses = responses or {}
        self._default = MockResponse({})
        self.calls = []

    def get(self, url, params=None):
        self.calls.append((url, params))
        for pattern, response in self._responses.items():
            if pattern in url:
                return response
        return self._default

    async def close(self):
        pass


# ═══════════════════════════════════════════════════════════════════════
# TEST: Client Configuration
# ═══════════════════════════════════════════════════════════════════════

class TestClientConfiguration:
    """Test FMP client initialization and configuration."""

    def test_default_init(self):
        client = FMPClient(api_key="test_key_123")
        assert client.is_configured is True
        assert client.requests_remaining == _DAILY_LIMIT

    def test_no_api_key(self):
        with patch.dict("os.environ", {}, clear=True):
            client = FMPClient(api_key="")
            assert client.is_configured is False

    def test_env_var_key(self):
        with patch.dict("os.environ", {"FMP_API_KEY": "env_key_456"}):
            client = FMPClient()
            assert client.is_configured is True

    def test_explicit_key_overrides_env(self):
        with patch.dict("os.environ", {"FMP_API_KEY": "env_key"}):
            client = FMPClient(api_key="explicit_key")
            assert client._api_key == "explicit_key"


# ═══════════════════════════════════════════════════════════════════════
# TEST: Economic Calendar
# ═══════════════════════════════════════════════════════════════════════

class TestEconomicCalendar:
    """Test economic calendar endpoint."""

    def test_returns_list(self):
        mock_data = [
            {"event": "FOMC Meeting", "date": "2026-03-26", "country": "US"},
            {"event": "UK CPI", "date": "2026-03-27", "country": "GB"},
        ]
        session = MockSession({"/economic_calendar": MockResponse(mock_data)})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.get_economic_calendar())
        assert len(result) == 2
        assert result[0]["event"] == "FOMC Meeting"

    def test_empty_response(self):
        session = MockSession({"/economic_calendar": MockResponse({})})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.get_economic_calendar())
        assert result == []

    def test_custom_date_range(self):
        session = MockSession({"/economic_calendar": MockResponse([])})

        client = FMPClient(api_key="test")
        client._session = session

        run(client.get_economic_calendar(from_date="2026-01-01", to_date="2026-01-31"))
        assert len(session.calls) == 1
        _, params = session.calls[0]
        assert params["from"] == "2026-01-01"
        assert params["to"] == "2026-01-31"


# ═══════════════════════════════════════════════════════════════════════
# TEST: Earnings Calendar
# ═══════════════════════════════════════════════════════════════════════

class TestEarningsCalendar:
    """Test earnings calendar endpoint."""

    def test_returns_list(self):
        mock_data = [
            {"symbol": "AAPL", "date": "2026-04-01", "eps": 2.10},
        ]
        session = MockSession({"/earning_calendar": MockResponse(mock_data)})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.get_earnings_calendar())
        assert len(result) == 1
        assert result[0]["symbol"] == "AAPL"


# ═══════════════════════════════════════════════════════════════════════
# TEST: Stock Quotes
# ═══════════════════════════════════════════════════════════════════════

class TestStockQuotes:
    """Test quote endpoints."""

    def test_single_quote(self):
        mock_data = [{"symbol": "AAPL", "price": 185.50, "change": 2.3}]
        session = MockSession({"/quote/AAPL": MockResponse(mock_data)})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.get_quote("AAPL"))
        assert result["symbol"] == "AAPL"
        assert result["price"] == 185.50

    def test_empty_quote(self):
        session = MockSession({"/quote/XYZ": MockResponse([])})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.get_quote("XYZ"))
        assert result == {}

    def test_batch_quotes(self):
        mock_data = [
            {"symbol": "AAPL", "price": 185.50},
            {"symbol": "MSFT", "price": 410.20},
        ]
        session = MockSession({"/quote/AAPL,MSFT": MockResponse(mock_data)})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.get_batch_quotes(["AAPL", "MSFT"]))
        assert len(result) == 2

    def test_symbol_uppercased(self):
        session = MockSession({"/quote/AAPL": MockResponse([{"symbol": "AAPL"}])})

        client = FMPClient(api_key="test")
        client._session = session

        run(client.get_quote("aapl"))
        url, _ = session.calls[0]
        assert "AAPL" in url


# ═══════════════════════════════════════════════════════════════════════
# TEST: Financial Statements
# ═══════════════════════════════════════════════════════════════════════

class TestFinancialStatements:
    """Test income statement and balance sheet endpoints."""

    def test_income_statement(self):
        mock_data = [{"revenue": 100_000_000, "period": "2025"}]
        session = MockSession({"/income-statement/AAPL": MockResponse(mock_data)})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.get_income_statement("AAPL"))
        assert len(result) == 1
        assert result[0]["revenue"] == 100_000_000

    def test_balance_sheet(self):
        mock_data = [{"totalAssets": 500_000_000}]
        session = MockSession({"/balance-sheet-statement/AAPL": MockResponse(mock_data)})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.get_balance_sheet("AAPL"))
        assert len(result) == 1


# ═══════════════════════════════════════════════════════════════════════
# TEST: Institutional Holders
# ═══════════════════════════════════════════════════════════════════════

class TestInstitutionalHolders:
    """Test institutional holder endpoint."""

    def test_returns_list(self):
        mock_data = [
            {"holder": "Vanguard", "shares": 1_000_000},
            {"holder": "BlackRock", "shares": 900_000},
        ]
        session = MockSession({"/institutional-holder/AAPL": MockResponse(mock_data)})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.get_institutional_holders("AAPL"))
        assert len(result) == 2
        assert result[0]["holder"] == "Vanguard"


# ═══════════════════════════════════════════════════════════════════════
# TEST: Historical Prices
# ═══════════════════════════════════════════════════════════════════════

class TestHistoricalPrices:
    """Test historical price endpoint."""

    def test_returns_ohlcv(self):
        mock_data = {
            "symbol": "AAPL",
            "historical": [
                {"date": "2026-03-24", "open": 184, "high": 186, "low": 183, "close": 185, "volume": 50000},
                {"date": "2026-03-23", "open": 183, "high": 185, "low": 182, "close": 184, "volume": 45000},
            ],
        }
        session = MockSession({"/historical-price-full/AAPL": MockResponse(mock_data)})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.get_historical_prices("AAPL"))
        assert len(result) == 2
        assert result[0]["close"] == 185

    def test_empty_historical(self):
        session = MockSession({"/historical-price-full/XYZ": MockResponse({})})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.get_historical_prices("XYZ"))
        assert result == []


# ═══════════════════════════════════════════════════════════════════════
# TEST: Error Handling
# ═══════════════════════════════════════════════════════════════════════

class TestErrorHandling:
    """Test error cases and rate limiting."""

    def test_no_api_key_returns_empty(self):
        client = FMPClient(api_key="")
        result = run(client.get_economic_calendar())
        assert result == []

    def test_http_429_returns_empty(self):
        session = MockSession({"/economic_calendar": MockResponse({}, status=429)})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.get_economic_calendar())
        assert result == []

    def test_http_500_returns_empty(self):
        session = MockSession({"/quote/AAPL": MockResponse({}, status=500)})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.get_quote("AAPL"))
        assert result == {}

    def test_request_count_increments(self):
        session = MockSession({"/quote/AAPL": MockResponse([{"symbol": "AAPL"}])})

        client = FMPClient(api_key="test")
        client._session = session

        assert client._request_count == 0
        run(client.get_quote("AAPL"))
        assert client._request_count == 1

    def test_daily_limit_blocks_requests(self):
        client = FMPClient(api_key="test")
        client._request_count = _DAILY_LIMIT
        client._session = MockSession()

        result = run(client.get_quote("AAPL"))
        assert result == {}
        # Session should not have been called
        assert len(client._session.calls) == 0


# ═══════════════════════════════════════════════════════════════════════
# TEST: Caching
# ═══════════════════════════════════════════════════════════════════════

class TestCaching:
    """Test response caching."""

    def test_cache_hit(self):
        mock_data = [{"event": "Test"}]
        session = MockSession({"/economic_calendar": MockResponse(mock_data)})

        client = FMPClient(api_key="test")
        client._session = session

        # First call
        result1 = run(client.get_economic_calendar())
        assert len(result1) == 1

        # Second call should use cache
        result2 = run(client.get_economic_calendar())
        assert len(result2) == 1

        # Only one actual HTTP request
        assert len(session.calls) == 1


# ═══════════════════════════════════════════════════════════════════════
# TEST: Health Check
# ═══════════════════════════════════════════════════════════════════════

class TestHealthCheck:
    """Test API health check."""

    def test_healthy(self):
        session = MockSession({"/quote/AAPL": MockResponse([{"symbol": "AAPL"}])})

        client = FMPClient(api_key="test")
        client._session = session

        result = run(client.health_check())
        assert result is True

    def test_unhealthy_no_key(self):
        client = FMPClient(api_key="")
        result = run(client.health_check())
        assert result is False

    def test_close_session(self):
        client = FMPClient(api_key="test")
        client._session = MockSession()
        run(client.close())
        assert client._session is None
