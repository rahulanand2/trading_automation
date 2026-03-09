"""
Dynamic Per-Coin Candle Manager — independent evaluation triggers per coin.

Replaces fixed-interval CandleBuilder for autonomous bot usage.
Each coin gets its own CoinCandleTracker that accumulates OHLCV and fires
evaluations based on 4 independent triggers:

  CANDLE_CLOSE    — candle duration elapsed (same as CandleBuilder)
  PRICE_BREAKOUT  — price moved >threshold% from candle open
  VOLUME_SPIKE    — tick volume exceeds N× rolling average
  MOMENTUM_BURST  — rapid directional move in short window

Cooldown prevents the same coin from spamming evaluations.
Adaptive thresholds scale with per-coin volatility when vol_estimator available.

ZERO real orders. Paper simulation only.
"""
from __future__ import annotations

import logging
import math
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, Optional

import pandas as pd

log = logging.getLogger("dynamic_candle")


class TriggerType(Enum):
    CANDLE_CLOSE = "CANDLE_CLOSE"
    PRICE_BREAKOUT = "PRICE_BREAKOUT"
    VOLUME_SPIKE = "VOLUME_SPIKE"
    MOMENTUM_BURST = "MOMENTUM_BURST"


@dataclass
class DynamicCandleConfig:
    candle_duration_s: int = 3600
    min_candle_age_s: int = 120
    breakout_threshold: float = 0.012
    volume_spike_mult: float = 3.0
    momentum_pct: float = 0.008
    momentum_window_ticks: int = 30
    evaluation_cooldown_s: int = 90
    adaptive_thresholds: bool = True
    min_ticks_for_trigger: int = 20


# Default breakout_pct from VolThresholds when vol data is insufficient
_VOL_DEFAULT_BREAKOUT = 0.007
_ADAPTIVE_BREAKOUT_MIN = 0.005
_ADAPTIVE_BREAKOUT_MAX = 0.03
_ADAPTIVE_MOMENTUM_MIN = 0.003
_ADAPTIVE_MOMENTUM_MAX = 0.02


class CoinCandleTracker:
    """Per-coin candle accumulator with 4 evaluation triggers."""

    def __init__(self, pair: str, candle_duration_s: int = 3600):
        self.pair = pair
        self._candle_duration_s = candle_duration_s

        # Candle storage — same format as CandleBuilder
        self._closed: list[dict] = []
        self._current: dict = {}

        # Rolling buffers for trigger detection
        self._price_buffer: deque = deque(maxlen=200)
        self._volume_buffer: deque = deque(maxlen=100)

        # Cooldown + stats
        self._last_eval_ts: float = 0.0
        self._candle_open_ts: float = 0.0
        self._tick_count: int = 0
        self._eval_count: int = 0
        self._last_trigger_type: Optional[TriggerType] = None
        self._last_trigger_time: Optional[datetime] = None

        # Per-trigger counters
        self._trigger_counts: dict[TriggerType, int] = {t: 0 for t in TriggerType}

    def seed(self, candles: list[dict]):
        """Bulk load historical candles."""
        self._closed = list(candles)

    def candle_count(self) -> int:
        return len(self._closed)

    def get_current_candle(self) -> dict:
        return dict(self._current) if self._current else {}

    def to_dataframe(self) -> pd.DataFrame:
        """Convert closed candles to OHLCV DataFrame — same format as CandleBuilder."""
        if not self._closed:
            return pd.DataFrame()
        df = pd.DataFrame(self._closed)
        df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
        df = df.set_index("open_time").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return df[["open", "high", "low", "close", "volume"]]

    def on_tick(self, price: float, volume: float, ts: datetime,
                cfg: DynamicCandleConfig, vol_estimator=None,
                ) -> tuple[Optional[TriggerType], Optional[dict]]:
        """
        Process a tick. Returns (trigger_type, candle_snapshot) if a trigger
        fires, else (None, None).
        """
        candle_open = self._floor_ts(ts)
        ts_epoch = ts.timestamp()

        # ── Candle boundary crossed → close old, open new ──────────────
        if self._current and self._current.get("open_time") != candle_open:
            closed = dict(self._current)
            self._closed.append(closed)
            self._current = {}
            self._tick_count = 0
            self._candle_open_ts = ts_epoch

            # Update current candle with this tick
            self._update_current(price, volume, candle_open)
            self._price_buffer.append(price)
            self._volume_buffer.append(volume)

            # Record trigger
            self._last_eval_ts = ts_epoch
            self._last_trigger_type = TriggerType.CANDLE_CLOSE
            self._last_trigger_time = ts
            self._eval_count += 1
            self._trigger_counts[TriggerType.CANDLE_CLOSE] += 1

            return TriggerType.CANDLE_CLOSE, closed

        # ── Update or open current candle ──────────────────────────────
        self._update_current(price, volume, candle_open)
        self._price_buffer.append(price)
        self._volume_buffer.append(volume)

        # ── Intra-candle trigger checks ────────────────────────────────
        # Skip if in cooldown
        if ts_epoch - self._last_eval_ts < cfg.evaluation_cooldown_s:
            return None, None

        # Skip if not enough ticks
        if self._tick_count < cfg.min_ticks_for_trigger:
            return None, None

        # Skip if candle too young
        if self._candle_open_ts > 0 and ts_epoch - self._candle_open_ts < cfg.min_candle_age_s:
            return None, None

        # Compute adaptive thresholds
        eff_breakout = cfg.breakout_threshold
        eff_momentum = cfg.momentum_pct
        if cfg.adaptive_thresholds and vol_estimator is not None:
            try:
                if vol_estimator.is_ready(self.pair):
                    vol_bo = vol_estimator.get_thresholds(self.pair).breakout_pct
                    scale = vol_bo / _VOL_DEFAULT_BREAKOUT
                    eff_breakout = max(_ADAPTIVE_BREAKOUT_MIN,
                                      min(_ADAPTIVE_BREAKOUT_MAX,
                                          cfg.breakout_threshold * scale))
                    eff_momentum = max(_ADAPTIVE_MOMENTUM_MIN,
                                      min(_ADAPTIVE_MOMENTUM_MAX,
                                          cfg.momentum_pct * scale))
            except Exception:
                pass  # Fall back to config defaults

        # Store effective threshold for stats
        self._effective_threshold = eff_breakout

        candle_open_price = self._current.get("open", 0)
        if candle_open_price <= 0:
            return None, None

        # ── TRIGGER 1: PRICE_BREAKOUT ──────────────────────────────────
        move_pct = abs(price - candle_open_price) / candle_open_price
        if move_pct > eff_breakout:
            return self._fire_trigger(TriggerType.PRICE_BREAKOUT, ts, ts_epoch)

        # ── TRIGGER 2: VOLUME_SPIKE ────────────────────────────────────
        avg_vol = self._avg_volume()
        if avg_vol < float("inf") and volume > cfg.volume_spike_mult * avg_vol:
            return self._fire_trigger(TriggerType.VOLUME_SPIKE, ts, ts_epoch)

        # ── TRIGGER 3: MOMENTUM_BURST ─────────────────────────────────
        if len(self._price_buffer) >= cfg.momentum_window_ticks:
            old_price = self._price_buffer[-cfg.momentum_window_ticks]
            if old_price > 0:
                momentum = abs(price - old_price) / old_price
                if momentum > eff_momentum:
                    return self._fire_trigger(TriggerType.MOMENTUM_BURST, ts, ts_epoch)

        return None, None

    def _fire_trigger(self, trigger: TriggerType, ts: datetime,
                      ts_epoch: float) -> tuple[TriggerType, dict]:
        """Record trigger and return current candle snapshot."""
        self._last_eval_ts = ts_epoch
        self._last_trigger_type = trigger
        self._last_trigger_time = ts
        self._eval_count += 1
        self._trigger_counts[trigger] += 1
        return trigger, dict(self._current)

    def _update_current(self, price: float, volume: float,
                        candle_open: datetime):
        """Update or create current partial candle."""
        cur = self._current
        if not cur:
            self._current = {
                "open_time": candle_open,
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "volume": volume,
                "tick_count": 1,
                "source": "live",
            }
            self._candle_open_ts = candle_open.timestamp()
            self._tick_count = 1
        else:
            cur["high"] = max(cur["high"], price)
            cur["low"] = min(cur["low"], price)
            cur["close"] = price
            cur["volume"] += volume
            cur["tick_count"] += 1
            self._tick_count += 1

    def _avg_volume(self) -> float:
        """Rolling average tick volume. Returns inf if insufficient data."""
        if len(self._volume_buffer) < 10:
            return float("inf")
        return sum(self._volume_buffer) / len(self._volume_buffer)

    def _floor_ts(self, ts: datetime) -> datetime:
        """Floor timestamp to candle boundary."""
        t = ts.timestamp()
        return datetime.fromtimestamp(
            t - (t % self._candle_duration_s), tz=timezone.utc
        )

    def stats(self) -> dict:
        """Stats for dashboard display."""
        cur = self._current
        candle_progress = 0.0
        body_pct = 0.0
        if cur and self._candle_open_ts > 0:
            now = datetime.now(timezone.utc).timestamp()
            elapsed = now - self._candle_open_ts
            candle_progress = min(1.0, elapsed / self._candle_duration_s)
            open_p = cur.get("open", 0)
            close_p = cur.get("close", 0)
            if open_p > 0:
                body_pct = (close_p - open_p) / open_p * 100

        return {
            "pair": self.pair,
            "tick_count": self._tick_count,
            "eval_count": self._eval_count,
            "candle_progress_pct": candle_progress * 100,
            "body_pct": body_pct,
            "current_threshold": getattr(self, "_effective_threshold",
                                         _VOL_DEFAULT_BREAKOUT),
            "last_trigger_type": (self._last_trigger_type.value
                                  if self._last_trigger_type else None),
            "last_trigger_time": (self._last_trigger_time.strftime("%H:%M")
                                  if self._last_trigger_time else None),
            "trigger_counts": {t.value: c for t, c in self._trigger_counts.items()},
            "candle_count": len(self._closed),
        }


class DynamicCandleManager:
    """
    Manages per-coin candle trackers with independent evaluation triggers.
    Drop-in replacement for CandleBuilder in run_autonomous_bot.py.

    Usage:
        mgr = DynamicCandleManager(config=DynamicCandleConfig())
        mgr.on_evaluate = my_callback  # fn(pair, candle, trigger_type, history_df)
        feed.add_tick_callback(mgr.on_tick)
        mgr.seed_history("ETH-USD", historical_df)
    """

    def __init__(self, config: Optional[DynamicCandleConfig] = None,
                 vol_estimator=None, timeframe_minutes: int = 60):
        self._config = config or DynamicCandleConfig()
        # Backward compat: timeframe_minutes overrides config
        if config is None:
            self._config.candle_duration_s = timeframe_minutes * 60
        self._vol_estimator = vol_estimator
        self._lock = threading.Lock()
        self._trackers: dict[str, CoinCandleTracker] = {}

        # Callback: fn(pair, candle, trigger_type, history_df)
        self.on_evaluate: Optional[Callable] = None

    def add_pair(self, pair: str):
        """Add a pair for tracking. Safe to call mid-session."""
        with self._lock:
            if pair not in self._trackers:
                self._trackers[pair] = CoinCandleTracker(
                    pair, self._config.candle_duration_s
                )
                log.debug(f"Added tracker for {pair}")

    def remove_pair(self, pair: str):
        """Remove a pair from tracking. Safe to call mid-session."""
        with self._lock:
            self._trackers.pop(pair, None)
            log.debug(f"Removed tracker for {pair}")

    def seed_history(self, pair: str, df: pd.DataFrame):
        """
        Pre-load historical candles for warm-up.
        Same API as CandleBuilder.seed_history().
        """
        with self._lock:
            if pair not in self._trackers:
                self._trackers[pair] = CoinCandleTracker(
                    pair, self._config.candle_duration_s
                )
            candles = []
            for ts, row in df.iterrows():
                candles.append({
                    "open_time": ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts,
                    "open": float(row.get("open", row.get("o", 0))),
                    "high": float(row.get("high", row.get("h", 0))),
                    "low": float(row.get("low", row.get("l", 0))),
                    "close": float(row.get("close", row.get("c", 0))),
                    "volume": float(row.get("volume", row.get("v", 0))),
                    "tick_count": 0,
                    "source": "historical",
                })
            self._trackers[pair].seed(candles)
        log.info(f"Seeded {len(df)} historical candles for {pair}")

    def on_tick(self, pair: str, price: float, bid: float,
                ask: float, volume: float, ts: datetime):
        """
        Tick callback — same signature as CandleBuilder.on_tick.
        Routes to per-coin tracker and fires evaluation callback on trigger.
        """
        with self._lock:
            tracker = self._trackers.get(pair)
            if not tracker:
                return

            trigger_type, candle = tracker.on_tick(
                price, volume, ts, self._config, self._vol_estimator
            )

            if trigger_type is None:
                return

            # Only fire callback if enough warmup candles
            if tracker.candle_count() < 50:
                return

            history_df = tracker.to_dataframe()
            cb = self.on_evaluate

            if not cb:
                return

            # Release lock before firing callback (same pattern as CandleBuilder)
            self._lock.release()
            try:
                threading.Thread(
                    target=cb,
                    args=(pair, candle, trigger_type, history_df),
                    daemon=True,
                ).start()
            finally:
                self._lock.acquire()

    # ── Public accessors ─────────────────────────────────────────────

    def get_history_df(self, pair: str) -> pd.DataFrame:
        with self._lock:
            tracker = self._trackers.get(pair)
            return tracker.to_dataframe() if tracker else pd.DataFrame()

    def get_current_candle(self, pair: str) -> dict:
        with self._lock:
            tracker = self._trackers.get(pair)
            return tracker.get_current_candle() if tracker else {}

    def candle_count(self, pair: str) -> int:
        with self._lock:
            tracker = self._trackers.get(pair)
            return tracker.candle_count() if tracker else 0

    def get_all_stats(self) -> dict[str, dict]:
        """Aggregate stats from all trackers for dashboard."""
        with self._lock:
            return {
                pair: tracker.stats()
                for pair, tracker in self._trackers.items()
            }

    def get_trigger_totals(self) -> dict[str, int]:
        """Aggregate trigger counts across all pairs."""
        totals = {t.value: 0 for t in TriggerType}
        with self._lock:
            for tracker in self._trackers.values():
                for t, count in tracker._trigger_counts.items():
                    totals[t.value] += count
        return totals
