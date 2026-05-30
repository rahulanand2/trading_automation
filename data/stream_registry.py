"""
data/stream_registry.py — Central registry of all data streams.

Tracks the health and status of every data stream in the system
(existing V1 + new V2 feeds). Provides unified health monitoring.

V2 module — registers existing data/live_feed.py alongside new feeds.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

log = logging.getLogger("stream_registry")

# ── Health check constants ────────────────────────────────────────────
HEALTH_CHECK_INTERVAL_S = 30   # Ping every 30 seconds
STALE_THRESHOLD_S = 30         # Mark stale if no data for 30 seconds


class StreamStatus:
    ACTIVE = "ACTIVE"
    PLACEHOLDER = "PLACEHOLDER"
    STALE = "STALE"
    ERROR = "ERROR"
    DISCONNECTED = "DISCONNECTED"


@dataclass
class StreamInfo:
    """Metadata for a registered data stream."""
    name: str
    handler: object = None          # The stream handler/client object
    health_check_fn: Optional[Callable] = None  # Returns True if healthy
    status: str = StreamStatus.PLACEHOLDER
    last_data_ts: float = 0.0       # Monotonic timestamp of last data
    error_count: int = 0
    description: str = ""


# ── Default stream definitions ────────────────────────────────────────
DEFAULT_STREAMS = {
    "COINBASE_FEED": {"status": StreamStatus.ACTIVE, "description": "Coinbase WebSocket price feed (data/live_feed.py)"},
    "POLYMARKET_FEED": {"status": StreamStatus.PLACEHOLDER, "description": "Polymarket CLOB orderbook feed (connectors/polymarket/client.py)"},
    "BETFAIR_FEED": {"status": StreamStatus.PLACEHOLDER, "description": "Betfair Exchange Stream API (connectors/prediction_markets/betfair_adapter.py)"},
    "OPINION_FEED": {"status": StreamStatus.PLACEHOLDER, "description": "Opinion.Trade on-chain CLOB feed (connectors/prediction_markets/opinion_adapter.py)"},
    "METACULUS_FEED": {"status": StreamStatus.PLACEHOLDER, "description": "Metaculus probability signals (connectors/prediction_markets/signal_feeds.py)"},
    "MANIFOLD_FEED": {"status": StreamStatus.PLACEHOLDER, "description": "Manifold Markets probability signals (connectors/prediction_markets/signal_feeds.py)"},
    "BINANCE_FEED": {"status": StreamStatus.PLACEHOLDER, "description": "Binance cross-exchange comparison (future)"},
    "NOAA_WEATHER": {"status": StreamStatus.PLACEHOLDER, "description": "NOAA weather data for commodity edge (Phase 4)"},
    "NEWS_FEED": {"status": StreamStatus.PLACEHOLDER, "description": "News headlines feed (Phase 5)"},
    "SOCIAL_FEED": {"status": StreamStatus.PLACEHOLDER, "description": "Social sentiment feed (Phase 5)"},
    "ALPACA_FEED": {"status": StreamStatus.PLACEHOLDER, "description": "Alpaca equities market data (future)"},
    "OANDA_FEED": {"status": StreamStatus.PLACEHOLDER, "description": "OANDA forex market data (future)"},
}


class StreamRegistry:
    """Central registry and health monitor for all data streams.

    Usage:
        registry = StreamRegistry()
        registry.register_stream("COINBASE_FEED", feed, health_check_fn=feed.is_healthy)
        status = registry.get_stream_status()
        active = registry.get_active_streams()
    """

    def __init__(self):
        self._streams: dict[str, StreamInfo] = {}
        self._lock = threading.Lock()
        self._monitor_thread: Optional[threading.Thread] = None
        self._running = False

        # Register default streams
        for name, info in DEFAULT_STREAMS.items():
            self._streams[name] = StreamInfo(
                name=name,
                status=info["status"],
                description=info["description"],
            )

    def register_stream(
        self,
        name: str,
        handler: object,
        health_check_fn: Optional[Callable] = None,
        description: str = "",
    ) -> None:
        """Register or update a data stream.

        Args:
            name: Stream identifier (e.g. "COINBASE_FEED").
            handler: The stream handler/client object.
            health_check_fn: Callable returning True if stream is healthy.
            description: Human-readable description.
        """
        with self._lock:
            existing = self._streams.get(name)
            self._streams[name] = StreamInfo(
                name=name,
                handler=handler,
                health_check_fn=health_check_fn,
                status=StreamStatus.ACTIVE,
                last_data_ts=time.monotonic(),
                description=description or (existing.description if existing else ""),
            )
        log.info(f"Registered stream: {name}")

    def record_data(self, name: str) -> None:
        """Record that data was received from a stream (updates last_data_ts)."""
        with self._lock:
            if name in self._streams:
                self._streams[name].last_data_ts = time.monotonic()
                if self._streams[name].status == StreamStatus.STALE:
                    self._streams[name].status = StreamStatus.ACTIVE

    def get_stream_status(self) -> dict:
        """Get health status of all registered streams.

        Returns:
            Dict mapping stream name to status dict.
        """
        with self._lock:
            result = {}
            now = time.monotonic()
            for name, info in self._streams.items():
                age_s = now - info.last_data_ts if info.last_data_ts > 0 else -1
                result[name] = {
                    "status": info.status,
                    "description": info.description,
                    "age_s": round(age_s, 1) if age_s >= 0 else None,
                    "error_count": info.error_count,
                    "has_handler": info.handler is not None,
                }
            return result

    def get_active_streams(self) -> list[str]:
        """Get names of all currently active (non-placeholder, non-stale) streams."""
        with self._lock:
            return [
                name for name, info in self._streams.items()
                if info.status == StreamStatus.ACTIVE
            ]

    def get_stream(self, name: str) -> Optional[StreamInfo]:
        """Get info for a specific stream."""
        with self._lock:
            return self._streams.get(name)

    def start_monitoring(self) -> None:
        """Start background health monitoring thread."""
        if self._running:
            return
        self._running = True
        self._monitor_thread = threading.Thread(
            target=self._health_check_loop,
            name="StreamHealthMonitor",
            daemon=True,
        )
        self._monitor_thread.start()
        log.info("Stream health monitoring started")

    def stop_monitoring(self) -> None:
        """Stop the health monitoring thread."""
        self._running = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
            self._monitor_thread = None

    def _health_check_loop(self) -> None:
        """Background loop: check stream health every HEALTH_CHECK_INTERVAL_S."""
        while self._running:
            try:
                self._check_all_streams()
            except Exception:
                log.exception("Stream health check error")
            time.sleep(HEALTH_CHECK_INTERVAL_S)

    def _check_all_streams(self) -> None:
        """Run health checks on all active streams."""
        now = time.monotonic()
        with self._lock:
            for name, info in self._streams.items():
                if info.status == StreamStatus.PLACEHOLDER:
                    continue

                # Check staleness
                if info.last_data_ts > 0:
                    age = now - info.last_data_ts
                    if age > STALE_THRESHOLD_S and info.status == StreamStatus.ACTIVE:
                        info.status = StreamStatus.STALE
                        log.warning(f"Stream {name} STALE (no data for {age:.0f}s)")

                # Run custom health check if available
                if info.health_check_fn:
                    try:
                        if not info.health_check_fn():
                            if info.status == StreamStatus.ACTIVE:
                                info.status = StreamStatus.STALE
                    except Exception:
                        info.error_count += 1

    def register_betfair_feed(self, adapter) -> None:
        """Register the Betfair Exchange adapter as a stream.

        Args:
            adapter: A BetfairAdapter instance.
        """
        self.register_stream(
            "BETFAIR_FEED",
            handler=adapter,
            description="Betfair Exchange Stream API (connectors/prediction_markets/betfair_adapter.py)",
        )

    def register_opinion_feed(self, adapter) -> None:
        """Register the Opinion.Trade adapter as a stream.

        Args:
            adapter: An OpinionTradeAdapter instance.
        """
        self.register_stream(
            "OPINION_FEED",
            handler=adapter,
            description="Opinion.Trade on-chain CLOB feed (connectors/prediction_markets/opinion_adapter.py)",
        )

    def register_polymarket_feed(self, client) -> None:
        """Convenience method to register the Polymarket CLOB client as a stream.

        Args:
            client: A PolymarketClient instance (from connectors.polymarket.client).
        """
        self.register_stream(
            "POLYMARKET_FEED",
            handler=client,
            health_check_fn=client.health_check if hasattr(client, "health_check") else None,
            description="Polymarket CLOB orderbook feed (connectors/polymarket/client.py)",
        )
