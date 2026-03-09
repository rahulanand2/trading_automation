"""
Coinbase Advanced Trade WebSocket feed.
Fires registered callbacks on EVERY price tick — zero polling.
READ-ONLY. No order placement. No write API calls possible.

Architecture:
  WSClient._on_message()
    → parse ticker event
    → for each callback: callback(pair, price, bid, ask, volume, ts)

Callbacks registered via: feed.add_tick_callback(fn)
All callbacks run synchronously in the WebSocket thread.
Keep callbacks fast — heavy work should be done in a thread pool.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger("live_feed")


def _get_ws_credentials() -> tuple[str, str]:
    """Resolve Coinbase API credentials for WebSocket auth.

    Tries (in order):
    1. CDP JSON key file (CDP_KEY_FILE env var)
    2. CDP env vars (CDP_API_KEY_NAME + CDP_API_KEY_PRIVATE_KEY)
    3. Legacy env vars (COINBASE_API_KEY + COINBASE_API_SECRET)
    """
    # Mode 1: JSON key file
    key_file = os.getenv("CDP_KEY_FILE", "")
    if key_file and Path(key_file).exists():
        with open(key_file) as f:
            kf = json.load(f)
        api_key = kf.get("name", kf.get("id", ""))
        api_secret = kf.get("privateKey", "")
        if api_key and api_secret:
            return api_key, api_secret

    # Mode 2: CDP env vars
    cdp_name = os.getenv("CDP_API_KEY_NAME", "")
    cdp_private = os.getenv("CDP_API_KEY_PRIVATE_KEY", "")
    if cdp_name and cdp_private:
        return cdp_name, cdp_private

    # Mode 3: Legacy env vars
    api_key = os.getenv("COINBASE_API_KEY", "")
    api_secret = os.getenv("COINBASE_API_SECRET", "")
    return api_key, api_secret


class LiveFeed:
    """
    Streams real-time Coinbase price ticks and immediately fires
    registered callbacks. Thread-safe. Auto-reconnects on disconnect.

    Public API:
        feed = LiveFeed(["ETH-USD", "SOL-USD"])
        feed.add_tick_callback(fn)   # fn(pair, price, bid, ask, vol, ts)
        feed.start()                 # blocks until connected
        feed.get_latest(pair)        # → {price, bid, ask, spread_bps, ts}
        feed.is_healthy(pair)        # → True if updated within 30s
        feed.stop()
    """

    def __init__(self, pairs: list[str],
                 api_key: str = "", api_secret: str = ""):
        if api_key and api_secret:
            self._api_key = api_key
            self._api_secret = api_secret
        else:
            self._api_key, self._api_secret = _get_ws_credentials()

        self._pairs = list(pairs)
        self._lock = threading.Lock()
        self._connected = threading.Event()
        self._client = None
        self._stop_flag = threading.Event()

        # Tick callbacks — all called on every WebSocket message
        self._callbacks: list[Callable] = []

        # Latest price snapshot per pair
        self._latest: dict = defaultdict(lambda: {
            "price": None, "bid": None, "ask": None,
            "spread_bps": None, "volume_24h": None, "ts": None
        })

        # Rolling spread history for slippage estimation
        self._spreads: dict = defaultdict(lambda: deque(maxlen=100))

        # Tick counter for health monitoring
        self._tick_count: dict = defaultdict(int)

    # ── Public: register a callback ──────────────────────────────────

    def add_tick_callback(self, fn: Callable):
        """
        Register a function called on every tick.
        Signature: fn(pair: str, price: float, bid: float,
                      ask: float, volume: float, ts: datetime)
        All callbacks run in the WebSocket receive thread.
        Must be non-blocking. Use threading for heavy work.
        """
        self._callbacks.append(fn)
        log.debug(f"Registered tick callback: {fn.__name__}")

    # ── Public: data access ──────────────────────────────────────────

    def get_latest(self, pair: str) -> dict:
        with self._lock:
            return dict(self._latest[pair])

    def get_price(self, pair: str) -> Optional[float]:
        with self._lock:
            return self._latest[pair]["price"]

    def get_spread_bps(self, pair: str) -> float:
        """Average spread over last 100 ticks. Returns 10bps if insufficient data."""
        with self._lock:
            hist = list(self._spreads[pair])
        return sum(hist) / len(hist) if len(hist) >= 5 else 10.0

    def is_healthy(self, pair: str, max_stale_s: int = 30) -> bool:
        with self._lock:
            ts = self._latest[pair]["ts"]
        if ts is None:
            return False
        return (datetime.now(timezone.utc) - ts).total_seconds() < max_stale_s

    def tick_count(self, pair: str) -> int:
        return self._tick_count[pair]

    # ── WebSocket internals ───────────────────────────────────────────

    def _dispatch_tick(self, pair: str, price: float, bid: float,
                       ask: float, volume: float, ts: datetime):
        """
        Called on every parsed ticker message.
        Updates price cache, then fires ALL registered callbacks immediately.
        """
        spread_bps = ((ask - bid) / ((ask + bid) / 2)) * 10000 if (bid and ask and ask != bid) else 0.0
        with self._lock:
            self._latest[pair].update({
                "price": price, "bid": bid, "ask": ask,
                "spread_bps": spread_bps, "volume_24h": volume, "ts": ts
            })
            if spread_bps > 0:
                self._spreads[pair].append(spread_bps)
            self._tick_count[pair] += 1

        # Fire ALL callbacks immediately — this is the event-driven core
        for fn in self._callbacks:
            try:
                fn(pair, price, bid or price, ask or price, volume or 0.0, ts)
            except Exception as e:
                log.error(f"Callback {fn.__name__} error on {pair} tick: {e}")

    def _on_message(self, raw: str):
        """Parse every WebSocket message and dispatch ticks."""
        try:
            import json as _json
            data = _json.loads(raw) if isinstance(raw, str) else raw

            # Handle dict-format messages (coinbase SDK may pre-parse)
            if isinstance(data, dict):
                events = data.get("events", [])
                for event in events:
                    tickers = event.get("tickers", [])
                    for t in tickers:
                        price_str = t.get("price")
                        if not price_str:
                            continue
                        pair = t.get("product_id", "")
                        price = float(price_str)
                        bid = float(t["best_bid"]) if t.get("best_bid") else price
                        ask = float(t["best_ask"]) if t.get("best_ask") else price
                        volume = float(t["volume_24_h"]) if t.get("volume_24_h") else 0.0
                        ts = datetime.now(timezone.utc)
                        self._dispatch_tick(pair, price, bid, ask, volume, ts)
                return

            # Handle WebsocketResponse object
            from coinbase.websocket import WebsocketResponse
            resp = WebsocketResponse(raw) if isinstance(raw, str) else raw
            if not hasattr(resp, "events"):
                return
            for event in resp.events:
                if not hasattr(event, "tickers"):
                    continue
                for t in event.tickers:
                    if not t.price:
                        continue
                    pair = t.product_id
                    price = float(t.price)
                    bid = float(t.best_bid) if getattr(t, "best_bid", None) else price
                    ask = float(t.best_ask) if getattr(t, "best_ask", None) else price
                    volume = float(t.volume_24_h) if getattr(t, "volume_24_h", None) else 0.0
                    ts = datetime.now(timezone.utc)
                    self._dispatch_tick(pair, price, bid, ask, volume, ts)
        except Exception as e:
            log.debug(f"Message parse error (non-fatal): {e}")

    def _on_open(self):
        self._connected.set()
        log.info("Coinbase WebSocket connected")

    def _on_close(self):
        if self._stop_flag.is_set():
            return
        log.warning("WebSocket closed — reconnecting in 3s")
        self._connected.clear()
        time.sleep(3)
        if not self._stop_flag.is_set():
            threading.Thread(target=self._run_ws, daemon=True).start()

    def _run_ws(self):
        """Connect, subscribe, and run WebSocket in a thread."""
        try:
            from coinbase.websocket import WSClient
            # Apply Ed25519 patch before creating client
            from data.fetcher import _patch_jwt_for_ed25519
            _patch_jwt_for_ed25519()

            self._client = WSClient(
                api_key=self._api_key,
                api_secret=self._api_secret,
                on_message=self._on_message,
                on_open=self._on_open,
                on_close=self._on_close,
                timeout=30,
            )
            self._client.open()
            self._client.subscribe(self._pairs, ["ticker"])
            self._client.subscribe(self._pairs, ["ticker_batch"])
            self._client.run_forever_with_exception_check()
        except Exception as e:
            log.error(f"WebSocket error: {e}")
            if not self._stop_flag.is_set():
                self._on_close()

    def start(self, timeout_s: int = 15) -> bool:
        """Start feed. Returns True when first tick received within timeout_s."""
        self._stop_flag.clear()
        threading.Thread(target=self._run_ws, daemon=True).start()
        connected = self._connected.wait(timeout=timeout_s)
        if not connected:
            raise ConnectionError(
                "WebSocket did not connect within 15 seconds. "
                "Check API credentials in .env"
            )
        # Wait for first tick from all pairs (up to 20s)
        deadline = time.time() + 20
        while time.time() < deadline:
            if all(self._latest[p]["price"] is not None for p in self._pairs):
                break
            time.sleep(0.5)
        log.info(f"Live feed active: {', '.join(self._pairs)}")
        return True

    def subscribe_pair(self, symbol: str):
        """Dynamically add a new pair to the WebSocket subscription."""
        if symbol in self._pairs:
            return
        with self._lock:
            self._pairs.append(symbol)
        if self._client and self._connected.is_set():
            try:
                self._client.subscribe([symbol], ["ticker", "ticker_batch"])
                log.info(f"Subscribed to {symbol}")
            except Exception as e:
                log.error(f"Failed to subscribe {symbol}: {e}")

    def unsubscribe_pair(self, symbol: str):
        """Dynamically remove a pair from the WebSocket subscription."""
        if symbol not in self._pairs:
            return
        with self._lock:
            self._pairs = [p for p in self._pairs if p != symbol]
        if self._client and self._connected.is_set():
            try:
                self._client.unsubscribe([symbol], ["ticker", "ticker_batch"])
                log.info(f"Unsubscribed from {symbol}")
            except Exception as e:
                log.error(f"Failed to unsubscribe {symbol}: {e}")

    def stop(self):
        self._stop_flag.set()
        if self._client:
            try:
                self._client.close()
            except Exception:
                pass
