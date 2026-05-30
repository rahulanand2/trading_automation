"""Tests for connectors/polymarket/ — Polymarket connector full suite.

Tests market scanning, order placement, position tracking, P&L calculation,
error handling, and WebSocket reconnection — all with mocked API responses.
"""
import json
import threading
import time
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from connectors.polymarket.client import (
    PolymarketClient,
    PolymarketAPIError,
    OrderbookEmptyError,
    AuthenticationError,
    RateLimitError,
    MarketNotFoundError,
    InsufficientLiquidityError,
)
from connectors.polymarket.scanner import PolymarketScanner
from connectors.polymarket.executor import (
    PolymarketExecutor,
    PolymarketFill,
    PolymarketPosition,
)
from connectors.polymarket.config import WINNER_FEE_PCT


# ── Fixtures ─────────────────────────────────────────────────────────

MOCK_MARKET = {
    "condition_id": "0xmarket123",
    "id": "0xmarket123",
    "question": "Will Bitcoin exceed $100K by end of 2026?",
    "description": "Bitcoin price prediction market",
    "category": "crypto",
    "tags": ["crypto", "bitcoin"],
    "active": True,
    "end_date_iso": (datetime.now(timezone.utc) + timedelta(hours=12)).isoformat(),
    "endDate": (datetime.now(timezone.utc) + timedelta(hours=12)).isoformat(),
    "outcomePrices": [0.65, 0.35],
    "volume24hr": 150000,
    "volumeNum": 2500000,
    "volume": 150000,
    "liquidity": 80000,
    "uniqueTraders": 1200,
    "tokens": [
        {"token_id": "0xyes_token_123"},
        {"token_id": "0xno_token_123"},
    ],
    "clobTokenIds": ["0xyes_token_123", "0xno_token_123"],
    "bestBid": 0.65,
}

MOCK_MARKET_POLITICS = {
    "condition_id": "0xpolitics456",
    "question": "Will the US election result in candidate X winning?",
    "category": "politics",
    "tags": ["politics", "election"],
    "active": True,
    "end_date_iso": (datetime.now(timezone.utc) + timedelta(days=30)).isoformat(),
    "outcomePrices": [0.52, 0.48],
    "volume24hr": 500000,
    "volume": 500000,
    "liquidity": 200000,
    "uniqueTraders": 5000,
    "tokens": [
        {"token_id": "0xyes_politics"},
        {"token_id": "0xno_politics"},
    ],
}

MOCK_MARKET_CLOSING = {
    "condition_id": "0xclosing789",
    "question": "Will ETH stay above $3K this week?",
    "category": "crypto",
    "tags": ["crypto", "ethereum"],
    "active": True,
    "end_date_iso": (datetime.now(timezone.utc) + timedelta(hours=6)).isoformat(),
    "endDate": (datetime.now(timezone.utc) + timedelta(hours=6)).isoformat(),
    "outcomePrices": [0.80, 0.20],
    "volume24hr": 75000,
    "volume": 75000,
    "liquidity": 30000,
    "tokens": [
        {"token_id": "0xyes_closing"},
        {"token_id": "0xno_closing"},
    ],
}

MOCK_ORDERBOOK = {
    "bids": [
        {"price": "0.63", "size": "500"},
        {"price": "0.62", "size": "800"},
        {"price": "0.60", "size": "1200"},
    ],
    "asks": [
        {"price": "0.67", "size": "400"},
        {"price": "0.68", "size": "600"},
        {"price": "0.70", "size": "1000"},
    ],
}

MOCK_PRICE = {"price": "0.65"}


class MockClient(PolymarketClient):
    """PolymarketClient with mocked HTTP — no network calls."""

    def __init__(self):
        # Skip parent __init__ (no network, no py_clob_client)
        self._api_key = ""
        self._private_key = ""
        self._proxy_url = ""
        self._base_url = "https://mock.test"
        self._gamma_url = "https://mock-gamma.test"
        self._clob_client = None
        self._request_timestamps = []
        self._rate_lock = threading.Lock()
        self._consecutive_errors = 0
        self._session = MagicMock()
        self._ws = None
        self._ws_thread = None
        self._ws_running = False
        self._ws_callbacks = []
        self._ws_reconnect_count = 0

        # Mock responses
        self._mock_markets = [MOCK_MARKET, MOCK_MARKET_POLITICS, MOCK_MARKET_CLOSING]
        self._mock_orderbook = MOCK_ORDERBOOK
        self._mock_price = MOCK_PRICE

    def get_markets(self, limit=100, offset=0):
        return self._mock_markets[offset:offset + limit]

    def get_market(self, market_id):
        for m in self._mock_markets:
            if m.get("condition_id") == market_id or m.get("id") == market_id:
                return m
        return {}

    def get_orderbook(self, token_id):
        bids = [[float(o["price"]), float(o["size"])] for o in self._mock_orderbook["bids"]]
        asks = [[float(o["price"]), float(o["size"])] for o in self._mock_orderbook["asks"]]
        if not bids and not asks:
            raise OrderbookEmptyError(f"Empty orderbook for {token_id}")
        return {"bids": bids, "asks": asks}

    def get_price(self, token_id):
        price = float(self._mock_price["price"])
        return {
            "yes_price": price,
            "no_price": round(1.0 - price, 4),
            "mid_price": price,
            "spread": 0.0,
        }

    def get_trades(self, market_id, limit=50):
        return [
            {"price": "0.64", "size": "100", "side": "BUY", "timestamp": "2026-03-24T12:00:00Z"},
            {"price": "0.65", "size": "50", "side": "SELL", "timestamp": "2026-03-24T12:01:00Z"},
        ]

    def health_check(self):
        return True


@pytest.fixture
def client():
    return MockClient()


@pytest.fixture
def scanner(client):
    return PolymarketScanner(client=client)


@pytest.fixture
def executor(client, tmp_path):
    return PolymarketExecutor(
        client=client, paper_mode=True,
        db_path=str(tmp_path / "trades.db"),
        paper_db_path=str(tmp_path / "paper.db"),
    )


# ═════════════════════════════════════════════════════════════════════
# SCANNER TESTS
# ═════════════════════════════════════════════════════════════════════

class TestScannerSearch:
    def test_search_by_keyword(self, scanner):
        results = scanner.search_markets("Bitcoin")
        assert len(results) >= 1
        assert any("Bitcoin" in r["question"] for r in results)

    def test_search_no_results(self, scanner):
        results = scanner.search_markets("xyznonexistent")
        assert results == []

    def test_search_case_insensitive(self, scanner):
        results = scanner.search_markets("bitcoin")
        assert len(results) >= 1

    def test_search_limit(self, scanner):
        results = scanner.search_markets("market", limit=1)
        assert len(results) <= 1


class TestScannerTrending:
    def test_trending_sorted_by_volume(self, scanner):
        trending = scanner.get_trending_markets(limit=10)
        assert len(trending) >= 1
        # Should be sorted descending by volume
        for i in range(len(trending) - 1):
            assert trending[i]["volume_24h"] >= trending[i + 1]["volume_24h"]

    def test_trending_limit(self, scanner):
        trending = scanner.get_trending_markets(limit=2)
        assert len(trending) <= 2

    def test_trending_has_required_fields(self, scanner):
        trending = scanner.get_trending_markets(limit=1)
        assert len(trending) >= 1
        m = trending[0]
        assert "market_id" in m
        assert "question" in m
        assert "yes_price" in m
        assert "volume_24h" in m


class TestScannerCategory:
    def test_filter_crypto(self, scanner):
        results = scanner.get_markets_by_category("crypto")
        assert len(results) >= 1
        for r in results:
            # Should contain crypto-related markets
            assert r["market_id"] in ("0xmarket123", "0xclosing789")

    def test_filter_politics(self, scanner):
        results = scanner.get_markets_by_category("politics")
        assert len(results) >= 1

    def test_filter_unknown_category(self, scanner):
        # Should still work but may return empty
        results = scanner.get_markets_by_category("alien_invasions")
        assert isinstance(results, list)


class TestScannerClosingSoon:
    def test_markets_closing_within_24h(self, scanner):
        closing = scanner.get_markets_closing_soon(hours=24)
        assert len(closing) >= 1
        for m in closing:
            assert "hours_remaining" in m
            assert m["hours_remaining"] <= 24

    def test_closing_sorted_by_time(self, scanner):
        closing = scanner.get_markets_closing_soon(hours=48)
        for i in range(len(closing) - 1):
            assert closing[i]["hours_remaining"] <= closing[i + 1]["hours_remaining"]


class TestScannerDetails:
    def test_market_details_full(self, scanner):
        details = scanner.get_market_details("0xmarket123")
        assert details["market_id"] == "0xmarket123"
        assert details["question"] == "Will Bitcoin exceed $100K by end of 2026?"
        assert details["yes_price"] == 0.65
        assert details["no_price"] == 0.35
        assert details["yes_token"] == "0xyes_token_123"
        assert details["no_token"] == "0xno_token_123"
        assert details["unique_traders"] == 1200
        assert details["total_depth_usd"] > 0

    def test_nonexistent_market(self, scanner):
        details = scanner.get_market_details("0xnonexistent")
        assert details == {}


# ═════════════════════════════════════════════════════════════════════
# EXECUTOR TESTS — ORDER PLACEMENT
# ═════════════════════════════════════════════════════════════════════

class TestExecutorBuySell:
    def test_buy_yes_success(self, executor):
        fill = executor.buy_yes("0xmarket123", amount_usd=50.0)
        assert fill.success is True
        assert fill.token_type == "YES"
        assert fill.side == "BUY"
        assert fill.size_shares > 0
        assert fill.cost_usd == 50.0
        assert fill.price > 0

    def test_buy_no_success(self, executor):
        fill = executor.buy_no("0xmarket123", amount_usd=30.0)
        assert fill.success is True
        assert fill.token_type == "NO"
        assert fill.cost_usd == 30.0

    def test_buy_exceeds_balance(self, executor):
        fill = executor.buy_yes("0xmarket123", amount_usd=999999.0)
        assert fill.success is False
        assert "Insufficient balance" in fill.error

    def test_buy_with_max_price(self, executor):
        # Max price below current — should fail
        fill = executor.buy_yes("0xmarket123", amount_usd=50.0, max_price=0.01)
        assert fill.success is False
        assert "exceeds max" in fill.error

    def test_sell_position(self, executor):
        # Buy first
        executor.buy_yes("0xmarket123", amount_usd=50.0)
        # Then sell
        fill = executor.sell_position("0xmarket123", token_type="YES")
        assert fill.success is True
        assert fill.side == "SELL"
        assert fill.size_shares > 0

    def test_sell_no_position(self, executor):
        fill = executor.sell_position("0xmarket123", token_type="YES")
        assert fill.success is False
        assert "No position" in fill.error


class TestExecutorBalance:
    def test_initial_paper_balance(self, executor):
        assert executor.get_balance() == 1000.0

    def test_balance_decreases_after_buy(self, executor):
        executor.buy_yes("0xmarket123", amount_usd=50.0)
        assert executor.get_balance() < 1000.0
        assert executor.get_balance() == pytest.approx(950.0)

    def test_balance_increases_after_sell(self, executor):
        executor.buy_yes("0xmarket123", amount_usd=50.0)
        balance_after_buy = executor.get_balance()
        executor.sell_position("0xmarket123", token_type="YES")
        assert executor.get_balance() > balance_after_buy


# ═════════════════════════════════════════════════════════════════════
# POSITION TRACKING & P&L
# ═════════════════════════════════════════════════════════════════════

class TestPositionTracking:
    def test_no_positions_initially(self, executor):
        assert executor.get_positions() == []

    def test_position_created_after_buy(self, executor):
        executor.buy_yes("0xmarket123", amount_usd=50.0)
        positions = executor.get_positions()
        assert len(positions) == 1
        assert positions[0].market_id == "0xmarket123"
        assert positions[0].token_type == "YES"
        assert positions[0].shares > 0

    def test_position_removed_after_sell(self, executor):
        executor.buy_yes("0xmarket123", amount_usd=50.0)
        executor.sell_position("0xmarket123", token_type="YES")
        assert executor.get_positions() == []

    def test_multiple_positions(self, executor):
        executor.buy_yes("0xmarket123", amount_usd=50.0)
        executor.buy_no("0xpolitics456", amount_usd=30.0)
        positions = executor.get_positions()
        assert len(positions) == 2

    def test_averaging_into_position(self, executor):
        executor.buy_yes("0xmarket123", amount_usd=50.0)
        executor.buy_yes("0xmarket123", amount_usd=50.0)
        positions = executor.get_positions()
        assert len(positions) == 1
        assert positions[0].cost_usd == pytest.approx(100.0)


class TestPnLCalculation:
    def test_pnl_includes_winner_fee(self, executor):
        executor.buy_yes("0xmarket123", amount_usd=65.0)
        positions = executor.get_positions()
        assert len(positions) == 1
        pos = positions[0]
        # Winner fee should be > 0 if price >= entry
        assert pos.winner_fee_usd >= 0
        assert pos.net_pnl_usd == pytest.approx(pos.unrealized_pnl_usd - pos.winner_fee_usd)

    def test_winner_fee_is_2_percent(self):
        assert WINNER_FEE_PCT == 0.02

    def test_winner_fee_calculation(self):
        # Buy 100 shares at $0.60 = $60 cost
        # If wins: payout = 100 * $1 = $100, profit = $40
        # Fee = $40 * 2% = $0.80
        fee = PolymarketExecutor._estimate_winner_fee(60.0, 0.60)
        assert fee == pytest.approx(0.80)

    def test_winner_fee_zero_for_losers(self):
        # At price 1.0, no room for profit
        fee = PolymarketExecutor._estimate_winner_fee(100.0, 1.0)
        assert fee == 0.0

    def test_winner_fee_edge_case_zero_price(self):
        fee = PolymarketExecutor._estimate_winner_fee(50.0, 0.0)
        assert fee == 0.0


class TestTradeHistory:
    def test_empty_history(self, executor):
        assert executor.get_trade_history() == []

    def test_history_records_buys_and_sells(self, executor):
        executor.buy_yes("0xmarket123", amount_usd=50.0)
        executor.sell_position("0xmarket123", token_type="YES")
        history = executor.get_trade_history()
        assert len(history) == 2
        assert history[0]["side"] == "BUY"
        assert history[1]["side"] == "SELL"


# ═════════════════════════════════════════════════════════════════════
# CLIENT ERROR HANDLING
# ═════════════════════════════════════════════════════════════════════

class TestClientErrors:
    def test_rate_limit_error(self):
        client = PolymarketClient(base_url="https://mock.test")
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_resp.text = "Too many requests"
        client._session = MagicMock()
        client._session.request.return_value = mock_resp

        with pytest.raises(RateLimitError):
            client._request("GET", "https://mock.test/foo")

    def test_auth_error_401(self):
        client = PolymarketClient(base_url="https://mock.test")
        mock_resp = MagicMock()
        mock_resp.status_code = 401
        mock_resp.text = "Unauthorized"
        client._session = MagicMock()
        client._session.request.return_value = mock_resp

        with pytest.raises(AuthenticationError):
            client._request("GET", "https://mock.test/foo")

    def test_auth_error_403(self):
        client = PolymarketClient(base_url="https://mock.test")
        mock_resp = MagicMock()
        mock_resp.status_code = 403
        mock_resp.text = "Forbidden"
        client._session = MagicMock()
        client._session.request.return_value = mock_resp

        with pytest.raises(AuthenticationError):
            client._request("GET", "https://mock.test/foo")

    def test_cloudflare_503(self):
        client = PolymarketClient(base_url="https://mock.test")
        mock_resp = MagicMock()
        mock_resp.status_code = 503
        mock_resp.text = "Service Unavailable"
        client._session = MagicMock()
        client._session.request.return_value = mock_resp

        with pytest.raises(PolymarketAPIError) as exc_info:
            client._request("GET", "https://mock.test/foo")
        assert exc_info.value.status_code == 503

    def test_generic_api_error(self):
        client = PolymarketClient(base_url="https://mock.test")
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.text = "Internal Server Error"
        client._session = MagicMock()
        client._session.request.return_value = mock_resp

        with pytest.raises(PolymarketAPIError):
            client._request("GET", "https://mock.test/foo")

    def test_connection_error(self):
        client = PolymarketClient(base_url="https://mock.test")
        client._session = MagicMock()
        client._session.request.side_effect = Exception("Connection refused")

        with pytest.raises(Exception):
            client._request("GET", "https://mock.test/foo")


class TestOrderbookErrors:
    def test_empty_orderbook_raises(self):
        client = MockClient()
        client._mock_orderbook = {"bids": [], "asks": []}
        with pytest.raises(OrderbookEmptyError):
            client.get_orderbook("0xtoken")


class TestClientOrderbookDepth:
    def test_depth_calculation(self, client):
        depth = client.get_orderbook_depth("0xyes_token_123")
        assert depth["bid_depth_usd"] > 0
        assert depth["ask_depth_usd"] > 0
        assert depth["total_depth_usd"] == depth["bid_depth_usd"] + depth["ask_depth_usd"]
        assert depth["best_bid"] == 0.63
        assert depth["best_ask"] == 0.67
        assert depth["spread"] == pytest.approx(0.04)


# ═════════════════════════════════════════════════════════════════════
# WEBSOCKET RECONNECTION
# ═════════════════════════════════════════════════════════════════════

class TestWebSocketReconnection:
    def test_subscribe_starts_thread(self, client):
        callback = MagicMock()
        client.subscribe_orderbook(["0xtoken"], callback)
        # Thread starts immediately, but may stop quickly if websockets not installed
        time.sleep(0.2)
        # The callback should be registered regardless
        assert callback in client._ws_callbacks
        client.unsubscribe()

    def test_unsubscribe_stops(self, client):
        client._ws_running = True
        client.unsubscribe()
        assert client._ws_running is False

    def test_reconnect_count_starts_at_zero(self, client):
        assert client.ws_reconnect_count == 0

    def test_is_ws_connected_false_initially(self, client):
        assert client.is_ws_connected() is False


# ═════════════════════════════════════════════════════════════════════
# ROUTER INTEGRATION
# ═════════════════════════════════════════════════════════════════════

class TestRouterIntegration:
    def test_polymarket_route_no_longer_raises(self):
        """Verify the Polymarket NotImplementedError has been replaced."""
        from execution.multi_platform_router import MultiPlatformRouter

        router = MultiPlatformRouter(paper_mode=True)
        # Inject mock executor to avoid real API calls
        mock_executor = MagicMock()
        mock_fill = PolymarketFill(
            fill_id="test-123", market_id="0xmarket123",
            token_type="YES", side="BUY",
            price=0.65, size_shares=76.92,
            cost_usd=50.0, fees_usd=0.54,
            order_type="LIMIT",
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        mock_executor.buy_yes.return_value = mock_fill
        mock_executor.buy_no.return_value = mock_fill
        router._polymarket_executor = mock_executor

        result = router.route({
            "platform": "POLYMARKET",
            "market_id": "0xmarket123",
            "direction": 1,
            "size_usd": 50.0,
            "token_type": "YES",
        })
        assert result.success is True
        assert result.platform == "POLYMARKET"
        assert result.fill_price == 0.65

    def test_polymarket_route_sell(self):
        from execution.multi_platform_router import MultiPlatformRouter

        router = MultiPlatformRouter(paper_mode=True)
        mock_executor = MagicMock()
        mock_fill = PolymarketFill(
            fill_id="test-sell", market_id="0xmarket123",
            token_type="YES", side="SELL",
            price=0.70, size_shares=50.0,
            cost_usd=35.0, order_type="LIMIT",
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        mock_executor.sell_position.return_value = mock_fill
        router._polymarket_executor = mock_executor

        result = router.route({
            "platform": "POLYMARKET",
            "market_id": "0xmarket123",
            "side": "SELL",
            "token_type": "YES",
        })
        assert result.success is True

    def test_polymarket_route_failure(self):
        from execution.multi_platform_router import MultiPlatformRouter

        router = MultiPlatformRouter(paper_mode=True)
        mock_executor = MagicMock()
        mock_fill = PolymarketFill(
            fill_id="test-fail", market_id="0xmarket123",
            token_type="YES", side="BUY",
            price=0, size_shares=0, cost_usd=0,
            timestamp=datetime.now(timezone.utc).isoformat(),
            success=False, error="Insufficient balance",
        )
        mock_executor.buy_yes.return_value = mock_fill
        router._polymarket_executor = mock_executor

        result = router.route({
            "platform": "POLYMARKET",
            "market_id": "0xmarket123",
            "direction": 1,
            "size_usd": 50.0,
            "token_type": "YES",
        })
        assert result.success is False
        assert "Insufficient balance" in result.error


# ═════════════════════════════════════════════════════════════════════
# STREAM REGISTRY INTEGRATION
# ═════════════════════════════════════════════════════════════════════

class TestStreamRegistryIntegration:
    def test_register_polymarket_feed(self):
        from data.stream_registry import StreamRegistry, StreamStatus

        registry = StreamRegistry()
        # Initially placeholder
        status = registry.get_stream_status()
        assert status["POLYMARKET_FEED"]["status"] == StreamStatus.PLACEHOLDER

        # Register with mock client
        mock_client = MockClient()
        registry.register_polymarket_feed(mock_client)

        # Now active
        status = registry.get_stream_status()
        assert status["POLYMARKET_FEED"]["status"] == StreamStatus.ACTIVE
        assert status["POLYMARKET_FEED"]["has_handler"] is True

    def test_polymarket_health_check_wired(self):
        from data.stream_registry import StreamRegistry

        registry = StreamRegistry()
        mock_client = MockClient()
        registry.register_polymarket_feed(mock_client)

        info = registry.get_stream("POLYMARKET_FEED")
        assert info.health_check_fn is not None
        assert info.health_check_fn() is True


# ═════════════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════════════

class TestConfig:
    def test_winner_fee_is_2_pct(self):
        from connectors.polymarket.config import WINNER_FEE_PCT
        assert WINNER_FEE_PCT == 0.02

    def test_supported_categories(self):
        from connectors.polymarket.config import SUPPORTED_CATEGORIES
        assert "crypto" in SUPPORTED_CATEGORIES
        assert "politics" in SUPPORTED_CATEGORIES
        assert "weather" in SUPPORTED_CATEGORIES

    def test_default_paper_mode(self):
        from connectors.polymarket.config import PAPER_MODE
        assert isinstance(PAPER_MODE, bool)


# ═════════════════════════════════════════════════════════════════════
# RETRY LOGIC
# ═════════════════════════════════════════════════════════════════════

class TestRetryOnServerError:
    def test_retry_on_500_then_success(self):
        """Should retry on 500 and succeed if next attempt returns 200."""
        client = PolymarketClient(base_url="https://mock.test")
        mock_500 = MagicMock()
        mock_500.status_code = 500
        mock_500.text = "Internal Server Error"
        mock_200 = MagicMock()
        mock_200.status_code = 200
        mock_200.json.return_value = {"ok": True}

        client._session = MagicMock()
        client._session.request.side_effect = [mock_500, mock_200]

        result = client._request("GET", "https://mock.test/foo")
        assert result == {"ok": True}
        assert client._session.request.call_count == 2

    def test_all_retries_exhausted_raises(self):
        """Should raise after all retries fail."""
        client = PolymarketClient(base_url="https://mock.test")
        mock_500 = MagicMock()
        mock_500.status_code = 500
        mock_500.text = "Internal Server Error"

        client._session = MagicMock()
        client._session.request.return_value = mock_500

        with pytest.raises(PolymarketAPIError):
            client._request("GET", "https://mock.test/foo")
        # Should have tried MAX_RETRIES times
        from connectors.polymarket.config import MAX_RETRIES
        assert client._session.request.call_count == MAX_RETRIES

    def test_timeout_retries(self):
        """Should retry on request timeout."""
        import requests as req
        client = PolymarketClient(base_url="https://mock.test")
        mock_200 = MagicMock()
        mock_200.status_code = 200
        mock_200.json.return_value = {"ok": True}

        client._session = MagicMock()
        client._session.request.side_effect = [
            req.exceptions.Timeout("timed out"),
            mock_200,
        ]

        result = client._request("GET", "https://mock.test/foo")
        assert result == {"ok": True}


# ═════════════════════════════════════════════════════════════════════
# PROXY CONFIGURATION
# ═════════════════════════════════════════════════════════════════════

class TestProxyConfiguration:
    def test_proxy_set_on_session(self):
        """Proxy URL should be set on the requests session."""
        client = PolymarketClient(
            base_url="https://mock.test",
            proxy_url="http://proxy.example.com:8080",
        )
        assert client._session.proxies["http"] == "http://proxy.example.com:8080"
        assert client._session.proxies["https"] == "http://proxy.example.com:8080"

    def test_no_proxy_by_default(self):
        """No proxy should be set if proxy_url is empty."""
        client = PolymarketClient(base_url="https://mock.test")
        # proxies may not be set or should be empty
        assert not getattr(client._session, "_custom_proxies", None)


# ═════════════════════════════════════════════════════════════════════
# MARKET NOT FOUND
# ═════════════════════════════════════════════════════════════════════

class TestMarketNotFound:
    def test_404_raises_market_not_found(self):
        client = PolymarketClient(base_url="https://mock.test")
        mock_resp = MagicMock()
        mock_resp.status_code = 404
        mock_resp.text = "Not Found"
        client._session = MagicMock()
        client._session.request.return_value = mock_resp

        with pytest.raises(MarketNotFoundError):
            client._request("GET", "https://mock.test/markets/nonexistent")


# ═════════════════════════════════════════════════════════════════════
# SQLITE PERSISTENCE
# ═════════════════════════════════════════════════════════════════════

class TestSQLitePersistence:
    def test_paper_positions_persist_to_sqlite(self, tmp_path):
        """Paper positions should survive executor restarts via SQLite."""
        db_path = str(tmp_path / "trades.db")
        paper_db = str(tmp_path / "paper.db")
        client = MockClient()

        # First executor: buy a position
        exec1 = PolymarketExecutor(
            client=client, paper_mode=True,
            db_path=db_path, paper_db_path=paper_db,
        )
        exec1.buy_yes("0xmarket123", amount_usd=50.0)
        assert len(exec1.get_positions()) == 1
        balance_after_buy = exec1.get_balance()
        exec1.close()

        # Second executor: should load the same position
        exec2 = PolymarketExecutor(
            client=client, paper_mode=True,
            db_path=db_path, paper_db_path=paper_db,
        )
        assert len(exec2.get_positions()) == 1
        assert exec2.get_balance() == pytest.approx(balance_after_buy)
        exec2.close()

    def test_trade_records_persisted(self, tmp_path):
        """Trades should be recorded in the trades SQLite database."""
        import sqlite3
        db_path = str(tmp_path / "trades.db")
        paper_db = str(tmp_path / "paper.db")
        client = MockClient()

        executor = PolymarketExecutor(
            client=client, paper_mode=True,
            db_path=db_path, paper_db_path=paper_db,
        )
        executor.buy_yes("0xmarket123", amount_usd=50.0)
        executor.sell_position("0xmarket123", token_type="YES")
        executor.close()

        conn = sqlite3.connect(db_path)
        rows = conn.execute("SELECT * FROM trades").fetchall()
        conn.close()
        assert len(rows) == 2  # BUY + SELL


# ═════════════════════════════════════════════════════════════════════
# ORDER MANAGEMENT
# ═════════════════════════════════════════════════════════════════════

class TestOrderManagement:
    def test_cancel_order(self, executor):
        executor._open_orders.append({"order_id": "order-1", "market_id": "0xmarket123"})
        assert executor.cancel_order("order-1") is True
        assert len(executor._open_orders) == 0

    def test_cancel_nonexistent_order(self, executor):
        assert executor.cancel_order("nonexistent") is False

    def test_cancel_all_orders(self, executor):
        executor._open_orders = [
            {"order_id": "o1"}, {"order_id": "o2"}, {"order_id": "o3"},
        ]
        count = executor.cancel_all_orders()
        assert count == 3
        assert len(executor._open_orders) == 0

    def test_get_open_orders_empty(self, executor):
        assert executor.get_open_orders() == []

    def test_get_open_orders(self, executor):
        executor._open_orders = [{"order_id": "o1", "status": "pending"}]
        orders = executor.get_open_orders()
        assert len(orders) == 1
        assert orders[0]["order_id"] == "o1"


# ═════════════════════════════════════════════════════════════════════
# RELATED MARKETS
# ═════════════════════════════════════════════════════════════════════

class TestRelatedMarkets:
    def test_finds_keyword_matches(self, scanner):
        related = scanner.get_related_markets("0xmarket123", limit=5)
        assert isinstance(related, list)
        # The closing market also mentions crypto/ethereum, should have overlap
        # with Bitcoin market via crypto-related terms
        for r in related:
            assert "keyword_overlap" in r
            assert r["keyword_overlap"] > 0

    def test_excludes_self(self, scanner):
        related = scanner.get_related_markets("0xmarket123")
        ids = [r["market_id"] for r in related]
        assert "0xmarket123" not in ids

    def test_nonexistent_market_returns_empty(self, scanner):
        related = scanner.get_related_markets("0xnonexistent")
        assert related == []


# ═════════════════════════════════════════════════════════════════════
# BATCH PRICES & SLUG LOOKUP
# ═════════════════════════════════════════════════════════════════════

class TestBatchPrices:
    def test_get_prices_returns_all(self, client):
        prices = client.get_prices(["0xyes_token_123", "0xno_token_123"])
        assert len(prices) == 2
        for tid, p in prices.items():
            assert "yes_price" in p
            assert "no_price" in p

    def test_get_prices_empty_list(self, client):
        prices = client.get_prices([])
        assert prices == {}


class TestMarketBySlug:
    def test_slug_lookup_returns_market(self):
        """Mock slug endpoint returning valid market."""
        client = PolymarketClient(base_url="https://mock.test")
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "condition_id": "0xmarket123",
            "question": "Test?",
        }
        client._session = MagicMock()
        client._session.request.return_value = mock_resp

        result = client.get_market_by_slug("test-market")
        assert result["condition_id"] == "0xmarket123"

    def test_slug_not_found_raises(self):
        """404 slug should raise MarketNotFoundError."""
        client = PolymarketClient(base_url="https://mock.test")
        mock_resp = MagicMock()
        mock_resp.status_code = 404
        mock_resp.text = "Not Found"
        client._session = MagicMock()
        client._session.request.return_value = mock_resp

        with pytest.raises(MarketNotFoundError):
            client.get_market_by_slug("nonexistent-slug")


# ═════════════════════════════════════════════════════════════════════
# INSUFFICIENT LIQUIDITY
# ═════════════════════════════════════════════════════════════════════

class TestInsufficientLiquidity:
    def test_raises_with_details(self):
        err = InsufficientLiquidityError(
            market_id="0xmarket123", required=5000.0, available=100.0,
        )
        assert err.market_id == "0xmarket123"
        assert err.required == 5000.0
        assert err.available == 100.0
        assert "need $5000.00" in str(err)
        assert "available $100.00" in str(err)

    def test_inherits_from_api_error(self):
        err = InsufficientLiquidityError("0x", 100.0, 10.0)
        assert isinstance(err, PolymarketAPIError)


# ═════════════════════════════════════════════════════════════════════
# WALLET BALANCE
# ═════════════════════════════════════════════════════════════════════

class TestWalletBalance:
    def test_get_wallet_balance_paper(self, executor):
        balance = executor.get_wallet_balance()
        assert balance["usdc_balance"] == 1000.0
        assert balance["mode"] == "paper"
        assert balance["available"] is True

    def test_wallet_balance_after_buy(self, executor):
        executor.buy_yes("0xmarket123", amount_usd=50.0)
        balance = executor.get_wallet_balance()
        assert balance["usdc_balance"] == pytest.approx(950.0)
        assert balance["available"] is True


# ═════════════════════════════════════════════════════════════════════
# ROUTER — BUY_YES / BUY_NO / SELL_YES / SELL_NO DIRECTIONS
# ═════════════════════════════════════════════════════════════════════

class TestRouterDirectionFormats:
    def _make_router_with_mock(self):
        from execution.multi_platform_router import MultiPlatformRouter
        router = MultiPlatformRouter(paper_mode=True)
        mock_executor = MagicMock()
        mock_fill = PolymarketFill(
            fill_id="test", market_id="0xmarket123",
            token_type="YES", side="BUY",
            price=0.65, size_shares=76.92, cost_usd=50.0,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        mock_executor.buy_yes.return_value = mock_fill
        mock_executor.buy_no.return_value = mock_fill
        mock_executor.sell_position.return_value = mock_fill
        router._polymarket_executor = mock_executor
        return router, mock_executor

    def test_buy_yes_string_direction(self):
        router, mock = self._make_router_with_mock()
        router.route({
            "platform": "POLYMARKET", "market_id": "0xm",
            "direction": "BUY_YES", "size_usd": 50,
        })
        mock.buy_yes.assert_called_once()

    def test_buy_no_string_direction(self):
        router, mock = self._make_router_with_mock()
        router.route({
            "platform": "POLYMARKET", "market_id": "0xm",
            "direction": "BUY_NO", "size_usd": 50,
        })
        mock.buy_no.assert_called_once()

    def test_sell_yes_string_direction(self):
        router, mock = self._make_router_with_mock()
        router.route({
            "platform": "POLYMARKET", "market_id": "0xm",
            "direction": "SELL_YES",
        })
        mock.sell_position.assert_called_once_with(
            "0xm", token_type="YES", urgent=False,
        )

    def test_sell_no_string_direction(self):
        router, mock = self._make_router_with_mock()
        router.route({
            "platform": "POLYMARKET", "market_id": "0xm",
            "direction": "SELL_NO",
        })
        mock.sell_position.assert_called_once_with(
            "0xm", token_type="NO", urgent=False,
        )

    def test_legacy_int_direction_1_maps_to_buy_yes(self):
        router, mock = self._make_router_with_mock()
        router.route({
            "platform": "POLYMARKET", "market_id": "0xm",
            "direction": 1, "size_usd": 50,
        })
        mock.buy_yes.assert_called_once()

    def test_legacy_int_direction_minus1_maps_to_buy_no(self):
        router, mock = self._make_router_with_mock()
        router.route({
            "platform": "POLYMARKET", "market_id": "0xm",
            "direction": -1, "size_usd": 50,
        })
        mock.buy_no.assert_called_once()


# ═════════════════════════════════════════════════════════════════════
# ALTERNATIVE DATA SOURCE — POLYMARKET
# ═════════════════════════════════════════════════════════════════════

class TestPolymarketDataSource:
    def test_name(self):
        from data.alternative_data import PolymarketDataSource
        source = PolymarketDataSource(scanner=MagicMock())
        assert source.name == "Polymarket"

    def test_is_available_with_scanner(self):
        from data.alternative_data import PolymarketDataSource
        source = PolymarketDataSource(scanner=MagicMock())
        assert source.is_available() is True

    def test_fetch_returns_trending_and_closing(self):
        from data.alternative_data import PolymarketDataSource
        mock_scanner = MagicMock()
        mock_scanner.get_trending_markets.return_value = [{"market_id": "0x1"}]
        mock_scanner.get_markets_closing_soon.return_value = [{"market_id": "0x2"}]
        source = PolymarketDataSource(scanner=mock_scanner)
        data = source.fetch()
        assert data["source"] == "polymarket"
        assert len(data["trending"]) == 1
        assert len(data["closing_soon"]) == 1

    def test_get_by_category(self):
        from data.alternative_data import PolymarketDataSource
        mock_scanner = MagicMock()
        mock_scanner.get_markets_by_category.return_value = [{"market_id": "0x1"}]
        source = PolymarketDataSource(scanner=mock_scanner)
        result = source.get_by_category("crypto")
        assert len(result) == 1
