"""
Builds real-time OHLCV candles from WebSocket tick stream.
Registered as a tick callback on LiveFeed — receives every tick immediately.
Fires on_candle_close(pair, closed_candle_dict, history_df) on candle close.
Thread-safe. Supports historical data seeding for indicator warm-up.
"""
from __future__ import annotations

import logging
import threading
from collections import defaultdict
from datetime import datetime, timezone

import pandas as pd

log = logging.getLogger("candle_builder")


class CandleBuilder:
    """
    Usage:
        builder = CandleBuilder(timeframe_minutes=60)
        builder.on_candle_close = my_signal_fn
        feed.add_tick_callback(builder.on_tick)   # wire to feed
        builder.seed_history(pair, historical_df)  # warm up with REST data
    """

    def __init__(self, timeframe_minutes: int = 60):
        self.tf_min = timeframe_minutes
        self.tf_sec = timeframe_minutes * 60
        self._lock = threading.Lock()

        # Closed candles per pair — seeded with historical data + live data
        self._closed: dict = defaultdict(list)

        # Current in-progress candle per pair
        self._current: dict = defaultdict(dict)

        # Callback fired on each candle close
        # fn(pair: str, candle: dict, history: pd.DataFrame)
        self.on_candle_close = None

    def seed_history(self, pair: str, df: pd.DataFrame):
        """
        Pre-load historical candles so indicators have enough data
        immediately when the session starts. df must have OHLCV columns
        and a DatetimeIndex. Call BEFORE feed.start().
        """
        with self._lock:
            self._closed[pair] = []
            for ts, row in df.iterrows():
                self._closed[pair].append({
                    "open_time": ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts,
                    "open": float(row.get("open", row.get("o", 0))),
                    "high": float(row.get("high", row.get("h", 0))),
                    "low": float(row.get("low", row.get("l", 0))),
                    "close": float(row.get("close", row.get("c", 0))),
                    "volume": float(row.get("volume", row.get("v", 0))),
                    "tick_count": 0,
                    "source": "historical",
                })
        log.info(f"Seeded {len(df)} historical candles for {pair}")

    def on_tick(self, pair: str, price: float, bid: float,
                ask: float, volume: float, ts: datetime):
        """
        Tick callback — called by LiveFeed on every WebSocket message.
        Updates current candle. Closes candle when period boundary crossed.
        """
        candle_open = self._floor_ts(ts)

        with self._lock:
            cur = self._current.get(pair, {})

            # ── Candle boundary crossed → close old, open new ──────────
            if cur and cur.get("open_time") != candle_open:
                # Finalise and store closed candle
                closed = dict(cur)
                self._closed[pair].append(closed)
                log.debug(
                    f"Candle closed: {pair} {closed['open_time'].strftime('%H:%M')} "
                    f"O={closed['open']:.2f} H={closed['high']:.2f} "
                    f"L={closed['low']:.2f} C={closed['close']:.2f} "
                    f"ticks={closed['tick_count']}"
                )

                # Build history snapshot for callback
                history_df = self._to_dataframe(pair)
                cb = self.on_candle_close

                # Reset current candle
                self._current[pair] = {}

                # Fire callback outside lock (release lock first)
                if cb and len(self._closed[pair]) >= 50:
                    # Release lock before firing callback
                    self._lock.release()
                    try:
                        threading.Thread(
                            target=cb,
                            args=(pair, closed, history_df),
                            daemon=True
                        ).start()
                    finally:
                        self._lock.acquire()

                cur = self._current.get(pair, {})

            # ── Update or open current candle ──────────────────────────
            if not cur:
                self._current[pair] = {
                    "open_time": candle_open,
                    "open": price, "high": price,
                    "low": price, "close": price,
                    "volume": volume, "tick_count": 1,
                    "source": "live",
                }
            else:
                cur["high"] = max(cur["high"], price)
                cur["low"] = min(cur["low"], price)
                cur["close"] = price
                cur["volume"] += volume
                cur["tick_count"] += 1

    def get_current_candle(self, pair: str) -> dict:
        with self._lock:
            return dict(self._current.get(pair, {}))

    def get_history_df(self, pair: str) -> pd.DataFrame:
        with self._lock:
            return self._to_dataframe(pair)

    def candle_count(self, pair: str) -> int:
        with self._lock:
            return len(self._closed.get(pair, []))

    def _floor_ts(self, ts: datetime) -> datetime:
        """Floor timestamp to candle boundary."""
        t = ts.timestamp()
        return datetime.fromtimestamp(t - (t % self.tf_sec), tz=timezone.utc)

    def _to_dataframe(self, pair: str) -> pd.DataFrame:
        candles = self._closed.get(pair, [])
        if not candles:
            return pd.DataFrame()
        df = pd.DataFrame(candles)
        df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
        df = df.set_index("open_time").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return df[["open", "high", "low", "close", "volume"]]
