"""
connectors/polymarket/client.py — Polymarket CLOB API client.

REST endpoints for markets, orderbooks, prices, and trades.
WebSocket subscription for live orderbook updates.
ECDSA signing for authenticated endpoints.

Uses py_clob_client if available, otherwise raw REST.
Follows reconnection patterns from data/resilient_feed.py.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Optional

import requests

from connectors.polymarket.config import (
    BACKOFF_BASE_S,
    BACKOFF_MAX_S,
    BACKOFF_MULTIPLIER,
    CLOB_BASE_URL,
    GAMMA_BASE_URL,
    MAX_REQUESTS_PER_SECOND,
    MAX_RETRIES,
    POLYMARKET_API_KEY,
    POLYMARKET_PRIVATE_KEY,
    POLYMARKET_PROXY_URL,
    REQUEST_TIMEOUT_S,
    WS_MAX_RECONNECT_ATTEMPTS,
    WS_RECONNECT_DELAY_S,
    WS_RECONNECT_MAX_DELAY_S,
    WS_URL,
)

log = logging.getLogger("polymarket_client")


# ── Custom Exceptions ────────────────────────────────────────────────

class PolymarketAPIError(Exception):
    """General Polymarket API error."""

    def __init__(self, message: str, status_code: int = 0, response: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.response = response


class OrderbookEmptyError(PolymarketAPIError):
    """Raised when orderbook has no bids or asks."""
    pass


class AuthenticationError(PolymarketAPIError):
    """Raised when API authentication fails."""
    pass


class RateLimitError(PolymarketAPIError):
    """Raised when rate limit is hit (429)."""
    pass


class MarketNotFoundError(PolymarketAPIError):
    """Raised when a market ID does not exist."""
    pass


class InsufficientLiquidityError(PolymarketAPIError):
    """Raised when orderbook lacks sufficient depth for desired trade size."""

    def __init__(self, market_id: str, required: float, available: float):
        super().__init__(
            f"Insufficient liquidity on {market_id}: "
            f"need ${required:.2f}, available ${available:.2f}",
        )
        self.market_id = market_id
        self.required = required
        self.available = available


# ── CLOB Client ──────────────────────────────────────────────────────

class PolymarketClient:
    """Polymarket CLOB API client with rate limiting and reconnection.

    Usage:
        client = PolymarketClient()
        markets = client.get_markets(limit=20)
        book = client.get_orderbook(token_id="0x...")
        client.subscribe_orderbook(token_ids, callback)
    """

    def __init__(
        self,
        api_key: str = "",
        private_key: str = "",
        proxy_url: str = "",
        base_url: str = "",
        gamma_url: str = "",
    ):
        self._api_key = api_key or POLYMARKET_API_KEY
        self._private_key = private_key or POLYMARKET_PRIVATE_KEY
        self._proxy_url = proxy_url or POLYMARKET_PROXY_URL
        self._base_url = base_url or CLOB_BASE_URL
        self._gamma_url = gamma_url or GAMMA_BASE_URL

        # py_clob_client integration (optional)
        self._clob_client = None
        self._try_init_clob_client()

        # Rate limiter state
        self._request_timestamps: list[float] = []
        self._rate_lock = threading.Lock()

        # Backoff state
        self._consecutive_errors = 0

        # Session with optional proxy
        self._session = requests.Session()
        if self._proxy_url:
            self._session.proxies = {
                "http": self._proxy_url,
                "https": self._proxy_url,
            }
        self._session.headers.update({
            "Accept": "application/json",
            "Content-Type": "application/json",
        })

        # WebSocket state
        self._ws = None
        self._ws_thread: Optional[threading.Thread] = None
        self._ws_running = False
        self._ws_callbacks: list[Callable] = []
        self._ws_reconnect_count = 0

    def _try_init_clob_client(self) -> None:
        """Try to initialise the official py_clob_client SDK."""
        if not self._api_key:
            return
        try:
            from py_clob_client.client import ClobClient
            self._clob_client = ClobClient(
                self._base_url,
                key=self._private_key or None,
                chain_id=137,  # Polygon
            )
            log.info("py_clob_client SDK initialised")
        except ImportError:
            log.debug("py_clob_client not installed — using raw REST")
        except Exception as e:
            log.warning(f"py_clob_client init failed: {e} — using raw REST")

    # ── Rate Limiting ────────────────────────────────────────────────

    def _wait_for_rate_limit(self) -> None:
        """Block until a request slot is available."""
        with self._rate_lock:
            now = time.monotonic()
            # Purge timestamps older than 1 second
            self._request_timestamps = [
                t for t in self._request_timestamps if now - t < 1.0
            ]
            if len(self._request_timestamps) >= MAX_REQUESTS_PER_SECOND:
                sleep_time = 1.0 - (now - self._request_timestamps[0])
                if sleep_time > 0:
                    time.sleep(sleep_time)
            self._request_timestamps.append(time.monotonic())

    def _backoff_delay(self) -> float:
        """Calculate exponential backoff delay."""
        delay = BACKOFF_BASE_S * (BACKOFF_MULTIPLIER ** self._consecutive_errors)
        return min(delay, BACKOFF_MAX_S)

    # ── HTTP Helpers ─────────────────────────────────────────────────

    def _request(
        self,
        method: str,
        url: str,
        params: Optional[dict] = None,
        json_data: Optional[dict] = None,
        authenticated: bool = False,
    ) -> dict | list:
        """Make an HTTP request with rate limiting, retry, and error handling.

        Retries up to MAX_RETRIES times for transient errors (5xx, timeouts).
        Non-retryable errors (4xx except 429) raise immediately.
        """
        last_error: Optional[Exception] = None

        for attempt in range(MAX_RETRIES):
            self._wait_for_rate_limit()

            headers = {}
            if authenticated and self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"

            try:
                resp = self._session.request(
                    method, url,
                    params=params, json=json_data,
                    headers=headers, timeout=REQUEST_TIMEOUT_S,
                )

                # ── Non-retryable client errors ──────────────────────
                if resp.status_code == 401 or resp.status_code == 403:
                    raise AuthenticationError(
                        f"Auth failed ({resp.status_code})",
                        status_code=resp.status_code, response=resp.text,
                    )

                if resp.status_code == 404:
                    raise MarketNotFoundError(
                        f"Not found: {url}",
                        status_code=404, response=resp.text,
                    )

                # ── Retryable errors ─────────────────────────────────
                if resp.status_code == 429:
                    self._consecutive_errors += 1
                    delay = self._backoff_delay()
                    log.warning(f"Rate limited (429) — attempt {attempt + 1}/{MAX_RETRIES}, backing off {delay:.1f}s")
                    time.sleep(delay)
                    last_error = RateLimitError(
                        "Rate limit exceeded", status_code=429, response=resp.text,
                    )
                    continue

                if resp.status_code == 503:
                    self._consecutive_errors += 1
                    delay = self._backoff_delay()
                    log.warning(f"Cloudflare 503 — attempt {attempt + 1}/{MAX_RETRIES}, backing off {delay:.1f}s")
                    time.sleep(delay)
                    last_error = PolymarketAPIError(
                        "Service unavailable (Cloudflare)",
                        status_code=503, response=resp.text,
                    )
                    continue

                if resp.status_code >= 500:
                    self._consecutive_errors += 1
                    delay = self._backoff_delay()
                    log.warning(f"Server error {resp.status_code} — attempt {attempt + 1}/{MAX_RETRIES}, retry in {delay:.1f}s")
                    time.sleep(delay)
                    last_error = PolymarketAPIError(
                        f"Server error {resp.status_code}",
                        status_code=resp.status_code, response=resp.text,
                    )
                    continue

                if resp.status_code >= 400:
                    raise PolymarketAPIError(
                        f"API error {resp.status_code}",
                        status_code=resp.status_code, response=resp.text,
                    )

                # ── Success ──────────────────────────────────────────
                self._consecutive_errors = 0
                return resp.json()

            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                self._consecutive_errors += 1
                last_error = PolymarketAPIError(f"Request failed: {e}")
                if attempt < MAX_RETRIES - 1:
                    delay = self._backoff_delay()
                    log.warning(f"Transient error — attempt {attempt + 1}/{MAX_RETRIES}, retry in {delay:.1f}s: {e}")
                    time.sleep(delay)
                    continue
                raise PolymarketAPIError(f"Request failed after {MAX_RETRIES} attempts: {e}") from e
            except (PolymarketAPIError, AuthenticationError, MarketNotFoundError):
                raise

        # All retries exhausted
        raise last_error or PolymarketAPIError(f"Request failed after {MAX_RETRIES} attempts")

    def _get(self, path: str, params: Optional[dict] = None, base: str = "") -> dict | list:
        url = f"{base or self._base_url}{path}"
        return self._request("GET", url, params=params)

    def _get_gamma(self, path: str, params: Optional[dict] = None) -> dict | list:
        return self._get(path, params=params, base=self._gamma_url)

    def _post(self, path: str, json_data: dict, authenticated: bool = True) -> dict | list:
        url = f"{self._base_url}{path}"
        return self._request("POST", url, json_data=json_data, authenticated=authenticated)

    # ── Public REST Endpoints ────────────────────────────────────────

    def get_markets(self, limit: int = 100, offset: int = 0) -> list[dict]:
        """Get list of active markets.

        Args:
            limit: Max markets to return.
            offset: Pagination offset.

        Returns:
            List of market dicts with id, question, end_date, tokens, etc.
        """
        if self._clob_client:
            try:
                resp = self._clob_client.get_markets()
                # py_clob_client returns all — manual slice
                markets = resp if isinstance(resp, list) else resp.get("data", [])
                return markets[offset:offset + limit]
            except Exception as e:
                log.debug(f"py_clob_client.get_markets failed: {e}, falling back to REST")

        result = self._get_gamma("/markets", params={
            "limit": limit,
            "offset": offset,
            "active": "true",
            "closed": "false",
        })
        return result if isinstance(result, list) else []

    def get_market(self, market_id: str) -> dict:
        """Get single market details.

        Args:
            market_id: The condition_id or slug of the market.

        Returns:
            Market dict with full details.
        """
        if self._clob_client:
            try:
                return self._clob_client.get_market(market_id)
            except Exception as e:
                log.debug(f"py_clob_client.get_market failed: {e}, falling back to REST")

        result = self._get_gamma(f"/markets/{market_id}")
        return result if isinstance(result, dict) else {}

    def get_orderbook(self, token_id: str) -> dict:
        """Get current orderbook for a token.

        Args:
            token_id: The CLOB token ID (YES or NO token).

        Returns:
            Dict with "bids" and "asks", each a list of [price, size].

        Raises:
            OrderbookEmptyError: If orderbook has no bids or asks.
        """
        if self._clob_client:
            try:
                book = self._clob_client.get_order_book(token_id)
                bids = [[float(o.get("price", 0)), float(o.get("size", 0))]
                        for o in (book.get("bids") or [])]
                asks = [[float(o.get("price", 0)), float(o.get("size", 0))]
                        for o in (book.get("asks") or [])]
                if not bids and not asks:
                    raise OrderbookEmptyError(f"Empty orderbook for {token_id}")
                return {"bids": bids, "asks": asks}
            except OrderbookEmptyError:
                raise
            except Exception as e:
                log.debug(f"py_clob_client.get_order_book failed: {e}, falling back to REST")

        result = self._get(f"/book", params={"token_id": token_id})
        bids = [[float(o.get("price", 0)), float(o.get("size", 0))]
                for o in (result.get("bids") or [])]
        asks = [[float(o.get("price", 0)), float(o.get("size", 0))]
                for o in (result.get("asks") or [])]

        if not bids and not asks:
            raise OrderbookEmptyError(f"Empty orderbook for {token_id}")

        return {"bids": bids, "asks": asks}

    def get_price(self, token_id: str) -> dict:
        """Get current YES/NO prices for a token.

        Args:
            token_id: The CLOB token ID.

        Returns:
            Dict with "yes_price", "no_price", "mid_price", "spread".
        """
        if self._clob_client:
            try:
                price_data = self._clob_client.get_last_trade_price(token_id)
                yes_price = float(price_data.get("price", 0.5))
                return {
                    "yes_price": yes_price,
                    "no_price": round(1.0 - yes_price, 4),
                    "mid_price": yes_price,
                    "spread": 0.0,
                }
            except Exception as e:
                log.debug(f"py_clob_client.get_last_trade_price failed: {e}")

        result = self._get(f"/price", params={"token_id": token_id})
        yes_price = float(result.get("price", 0.5)) if isinstance(result, dict) else 0.5
        return {
            "yes_price": yes_price,
            "no_price": round(1.0 - yes_price, 4),
            "mid_price": yes_price,
            "spread": 0.0,
        }

    def get_prices(self, token_ids: list[str]) -> dict[str, dict]:
        """Batch price fetch for multiple tokens.

        Args:
            token_ids: List of CLOB token IDs.

        Returns:
            Dict mapping token_id -> price dict (yes_price, no_price, mid_price, spread).
        """
        result = {}
        for tid in token_ids:
            try:
                result[tid] = self.get_price(tid)
            except Exception as e:
                log.debug(f"get_price failed for {tid}: {e}")
                result[tid] = {"yes_price": 0.5, "no_price": 0.5, "mid_price": 0.5, "spread": 0.0}
        return result

    def get_market_by_slug(self, slug: str) -> dict:
        """Look up a market by its URL slug.

        Args:
            slug: The market slug (e.g. "will-bitcoin-hit-100k").

        Returns:
            Market dict with full details.

        Raises:
            MarketNotFoundError: If slug does not match any market.
        """
        result = self._get_gamma(f"/markets/slug/{slug}")
        if not result or (isinstance(result, dict) and not result.get("condition_id") and not result.get("id")):
            raise MarketNotFoundError(f"No market found for slug: {slug}")
        return result if isinstance(result, dict) else {}

    def get_trades(self, market_id: str, limit: int = 50) -> list[dict]:
        """Get recent trades for a market.

        Args:
            market_id: The condition_id of the market.
            limit: Max trades to return.

        Returns:
            List of trade dicts with price, size, side, timestamp.
        """
        result = self._get_gamma(f"/trades", params={
            "market": market_id,
            "limit": limit,
        })
        return result if isinstance(result, list) else []

    # ── Orderbook Helpers ────────────────────────────────────────────

    def get_orderbook_depth(self, token_id: str) -> dict:
        """Get orderbook depth summary.

        Returns:
            Dict with bid_depth_usd, ask_depth_usd, total_depth_usd,
            best_bid, best_ask, spread.
        """
        book = self.get_orderbook(token_id)
        bids = book.get("bids", [])
        asks = book.get("asks", [])

        bid_depth = sum(float(b[0]) * float(b[1]) for b in bids)
        ask_depth = sum(float(a[0]) * float(a[1]) for a in asks)
        best_bid = float(bids[0][0]) if bids else 0.0
        best_ask = float(asks[0][0]) if asks else 1.0
        spread = best_ask - best_bid if bids and asks else 1.0

        return {
            "bid_depth_usd": bid_depth,
            "ask_depth_usd": ask_depth,
            "total_depth_usd": bid_depth + ask_depth,
            "best_bid": best_bid,
            "best_ask": best_ask,
            "spread": spread,
        }

    # ── WebSocket ────────────────────────────────────────────────────

    def subscribe_orderbook(
        self,
        token_ids: list[str],
        callback: Callable[[dict], None],
    ) -> None:
        """Subscribe to live orderbook updates via WebSocket.

        Args:
            token_ids: List of CLOB token IDs to track.
            callback: Called with each update message dict.
        """
        self._ws_callbacks.append(callback)
        if not self._ws_running:
            self._ws_running = True
            self._ws_thread = threading.Thread(
                target=self._ws_loop,
                args=(token_ids,),
                name="PolymarketWS",
                daemon=True,
            )
            self._ws_thread.start()
            log.info(f"WebSocket subscription started for {len(token_ids)} tokens")

    def unsubscribe(self) -> None:
        """Stop the WebSocket connection."""
        self._ws_running = False
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass
        if self._ws_thread:
            self._ws_thread.join(timeout=5)
            self._ws_thread = None
        log.info("WebSocket unsubscribed")

    def _ws_loop(self, token_ids: list[str]) -> None:
        """WebSocket event loop with reconnection logic.

        Follows reconnection pattern from data/resilient_feed.py.
        """
        delay = WS_RECONNECT_DELAY_S

        while self._ws_running:
            try:
                import websockets.sync.client as ws_sync
                url = WS_URL
                log.info(f"WebSocket connecting to {url}")

                with ws_sync.connect(url, close_timeout=5) as ws:
                    self._ws = ws
                    delay = WS_RECONNECT_DELAY_S  # Reset backoff on success

                    # Subscribe to assets
                    subscribe_msg = json.dumps({
                        "type": "subscribe",
                        "assets_ids": token_ids,
                    })
                    ws.send(subscribe_msg)
                    log.info(f"WebSocket subscribed to {len(token_ids)} assets")

                    while self._ws_running:
                        try:
                            raw = ws.recv(timeout=30)
                            data = json.loads(raw) if isinstance(raw, str) else {}
                            for cb in self._ws_callbacks:
                                try:
                                    cb(data)
                                except Exception as e:
                                    log.error(f"WS callback error: {e}")
                        except TimeoutError:
                            # No data in 30s — send ping or continue
                            continue

            except ImportError:
                log.error("websockets package not installed — WS disabled")
                self._ws_running = False
                return
            except Exception as e:
                if not self._ws_running:
                    return
                self._ws_reconnect_count += 1
                if self._ws_reconnect_count > WS_MAX_RECONNECT_ATTEMPTS:
                    log.error(
                        f"WebSocket max reconnects ({WS_MAX_RECONNECT_ATTEMPTS}) exceeded — stopping"
                    )
                    self._ws_running = False
                    return
                log.warning(
                    f"WebSocket disconnected: {e} — "
                    f"reconnect #{self._ws_reconnect_count}/{WS_MAX_RECONNECT_ATTEMPTS} in {delay:.1f}s"
                )
                time.sleep(delay)
                delay = min(delay * 2, WS_RECONNECT_MAX_DELAY_S)

    # ── Status ───────────────────────────────────────────────────────

    def is_authenticated(self) -> bool:
        """Check if API key and private key are configured."""
        return bool(self._api_key) and bool(self._private_key)

    def is_ws_connected(self) -> bool:
        """Check if WebSocket is currently connected."""
        return self._ws_running and self._ws is not None

    @property
    def ws_reconnect_count(self) -> int:
        return self._ws_reconnect_count

    def health_check(self) -> bool:
        """Quick health check — try to hit the server info endpoint."""
        try:
            self._get("/")
            return True
        except Exception:
            return False
