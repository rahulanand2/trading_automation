"""
Resilient WebSocket feed — drop-in replacement for LiveFeed.
Same public API, adds:
  1. Sequence gap detection (detects dropped messages)
  2. Heartbeat subscription (Coinbase heartbeats channel)
  3. Spread percentile tracking (rolling spread distribution)
  4. gap_rate() metric — fraction of ticks with sequence gaps
  5. market_trades channel support (for microstructure OFI)

Inherits from LiveFeed to preserve all existing behavior.
All new features are additive — if they fail, the base feed still works.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Callable, Optional

from data.live_feed import LiveFeed

log = logging.getLogger("resilient_feed")


class ResilientFeed(LiveFeed):
    """
    Drop-in LiveFeed replacement with resilience features.

    Extra public API:
        feed.gap_rate(pair)         → fraction of ticks with gaps (0.0 – 1.0)
        feed.spread_percentile(pair, pct) → spread at given percentile
        feed.heartbeat_age()        → seconds since last heartbeat
        feed.add_trade_callback(fn) → register market trade callback
        feed.connectivity_score()   → 0.0 (degraded) to 1.0 (perfect)
    """

    HEARTBEAT_STALE_S = 30   # Heartbeat older than this = degraded
    SPREAD_HISTORY_LEN = 500  # Rolling spread samples for percentiles
    GAP_WINDOW = 1000        # Track gaps over last 1000 sequence events

    def __init__(self, pairs: list[str],
                 api_key: str = "", api_secret: str = ""):
        super().__init__(pairs, api_key=api_key, api_secret=api_secret)

        self._res_lock = threading.Lock()

        # Sequence tracking — GLOBAL (Coinbase uses a single sequence
        # counter per WebSocket connection, not per pair)
        self._global_seq: int = 0
        self._gap_events_global: deque = deque(maxlen=self.GAP_WINDOW)

        # Heartbeat tracking
        self._last_heartbeat: Optional[datetime] = None

        # Spread percentile tracking (more detailed than base class)
        self._spread_history: dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self.SPREAD_HISTORY_LEN)
        )

        # Market trade callbacks (for microstructure OFI)
        self._trade_callbacks: list[Callable] = []

        # Reconnection counter
        self.reconnect_count = 0

    # ── Extended public API ────────────────────────────────────────────

    def add_trade_callback(self, fn: Callable):
        """
        Register a callback for market trades (not our trades).
        Signature: fn(pair: str, side: str, price: float, size: float, ts: datetime)
        """
        self._trade_callbacks.append(fn)
        log.debug(f"Registered trade callback: {fn.__name__}")

    def gap_rate(self, pair: Optional[str] = None) -> float:
        """
        Fraction of sequence events that had gaps (0.0 = perfect, 1.0 = all gaps).
        Pair parameter is accepted for API compatibility but ignored —
        sequence is global on Coinbase WebSocket.
        """
        with self._res_lock:
            events = list(self._gap_events_global)
        if not events:
            return 0.0
        return sum(events) / len(events)

    def spread_percentile(self, pair: str, pct: float = 0.5) -> float:
        """
        Get spread at given percentile (0.0–1.0).
        pct=0.5 → median spread. pct=0.95 → 95th percentile.
        Returns 10.0 bps if insufficient data.
        """
        with self._res_lock:
            spreads = sorted(self._spread_history[pair])
        if len(spreads) < 10:
            return 10.0
        idx = int(len(spreads) * pct)
        idx = min(idx, len(spreads) - 1)
        return spreads[idx]

    def heartbeat_age(self) -> float:
        """Seconds since last heartbeat. Returns inf if never received."""
        with self._res_lock:
            hb = self._last_heartbeat
        if hb is None:
            return float("inf")
        return (datetime.now(timezone.utc) - hb).total_seconds()

    def connectivity_score(self) -> float:
        """
        Overall connectivity health: 0.0 (degraded) to 1.0 (perfect).
        Based on: heartbeat freshness, gap rate, tick staleness.
        Weights tuned for large watchlists (16+ pairs) where sequence gaps
        are normal multiplexing behavior, not connectivity problems.
        """
        # Heartbeat factor (0 or 1)
        hb_age = self.heartbeat_age()
        hb_factor = 1.0 if hb_age < self.HEARTBEAT_STALE_S else 0.5

        # Gap factor — lenient for large watchlists
        # With 16+ pairs on one WebSocket, 80%+ gap rate is normal muxing.
        # Only penalize when gap rate exceeds 95% (near-total message loss).
        gap = self.gap_rate()
        gap_factor = max(0.0, 1.0 - max(0.0, gap - 0.8) * 5)  # 80% gaps → 1.0, 100% → 0.0

        # Staleness factor — are all pairs getting ticks?
        stale_count = 0
        total = len(self._pairs)
        for pair in self._pairs:
            if not self.is_healthy(pair, max_stale_s=30):
                stale_count += 1
        stale_factor = 1.0 - (stale_count / max(total, 1))

        # Staleness is the strongest signal of real connectivity loss
        return hb_factor * 0.3 + gap_factor * 0.2 + stale_factor * 0.5

    # ── Override _dispatch_tick to add tracking ────────────────────────

    def _dispatch_tick(self, pair: str, price: float, bid: float,
                       ask: float, volume: float, ts: datetime):
        """Extended dispatch: track spreads for percentile analysis."""
        # Track spread in our extended history
        if bid and ask and ask > bid:
            spread_bps = ((ask - bid) / ((ask + bid) / 2)) * 10000
            with self._res_lock:
                self._spread_history[pair].append(spread_bps)

        # Call parent dispatch (fires all callbacks, updates base state)
        super()._dispatch_tick(pair, price, bid, ask, volume, ts)

    # ── Override _on_message to add sequence/heartbeat/trade handling ──

    def _on_message(self, raw: str):
        """Extended message handler: sequence gaps, heartbeats, market trades."""
        try:
            import json as _json
            data = _json.loads(raw) if isinstance(raw, str) else raw

            if isinstance(data, dict):
                channel = data.get("channel", "")

                # ── Heartbeat handling ─────────────────────────────
                if channel == "heartbeats":
                    with self._res_lock:
                        self._last_heartbeat = datetime.now(timezone.utc)
                    return

                # ── Sequence gap detection (global, not per-pair) ────
                seq_num = data.get("sequence_num")
                if seq_num is not None:
                    self._check_sequence_global(int(seq_num))

                # ── Market trades (for microstructure) ─────────────
                if channel == "market_trades":
                    self._handle_market_trades(data)
                    return

        except Exception:
            pass

        # Always call parent handler for ticker processing
        super()._on_message(raw)

    def _check_sequence_global(self, seq_num: int):
        """Detect sequence gaps at connection level (not per-pair)."""
        with self._res_lock:
            prev = self._global_seq
            if prev > 0 and seq_num > prev + 1:
                gap_size = seq_num - prev - 1
                self._gap_events_global.append(1)
                # Only log significant gaps (>10 messages), not normal jitter
                if gap_size > 10:
                    log.warning(f"Sequence gap: {prev} -> {seq_num} "
                                f"(missed {gap_size} messages)")
            else:
                self._gap_events_global.append(0)
            self._global_seq = seq_num

    def _handle_market_trades(self, data: dict):
        """Parse market_trades channel and fire trade callbacks."""
        if not self._trade_callbacks:
            return
        events = data.get("events", [])
        for event in events:
            trades = event.get("trades", [])
            for trade in trades:
                pair = trade.get("product_id", "")
                side = trade.get("side", "").upper()
                price = float(trade.get("price", 0))
                size = float(trade.get("size", 0))
                ts = datetime.now(timezone.utc)
                if pair and price > 0:
                    for fn in self._trade_callbacks:
                        try:
                            fn(pair, side, price, size, ts)
                        except Exception as e:
                            log.error(f"Trade callback {fn.__name__} error: {e}")

    # ── Override _on_close for reconnect counting ──────────────────────

    def _on_close(self):
        if self._stop_flag.is_set():
            return
        self.reconnect_count += 1
        log.warning(f"WebSocket closed — reconnect #{self.reconnect_count} in 3s")
        super()._on_close()

    # ── Override _run_ws to add heartbeats + market_trades subscription ─

    def _run_ws(self):
        """Connect with heartbeats and market_trades channels."""
        try:
            from coinbase.websocket import WSClient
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
            # Standard channels
            self._client.subscribe(self._pairs, ["ticker"])
            self._client.subscribe(self._pairs, ["ticker_batch"])
            # Resilience channels
            self._client.subscribe(self._pairs, ["heartbeats"])
            # Market trades for microstructure (OFI)
            if self._trade_callbacks or True:  # Always subscribe for future use
                self._client.subscribe(self._pairs, ["market_trades"])
            self._client.run_forever_with_exception_check()
        except Exception as e:
            log.error(f"WebSocket error: {e}")
            if not self._stop_flag.is_set():
                self._on_close()

    # ── Stats ──────────────────────────────────────────────────────────

    def resilience_stats(self) -> dict:
        """Summary of resilience metrics."""
        return {
            "connectivity_score": self.connectivity_score(),
            "heartbeat_age_s": self.heartbeat_age(),
            "gap_rate": self.gap_rate(),
            "reconnect_count": self.reconnect_count,
            "per_pair": {
                pair: {
                    "spread_median_bps": self.spread_percentile(pair, 0.5),
                    "spread_p95_bps": self.spread_percentile(pair, 0.95),
                    "ticks": self.tick_count(pair),
                    "healthy": self.is_healthy(pair),
                }
                for pair in self._pairs
            },
        }
