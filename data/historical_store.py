"""
SQLite candle store for all trading pairs.

SCHEMA:
  Table: candles_{granularity}   (one per granularity: ONE_HOUR, FIFTEEN_MINUTE, ONE_DAY)
  Columns: pair TEXT, ts INTEGER (Unix epoch), open REAL, high REAL,
           low REAL, close REAL, volume REAL
  Primary key: (pair, ts)
  Index: (pair, ts DESC) for fast recent-candle queries

RESUME LOGIC:
  On bot startup, for each active pair:
    1. Query DB: SELECT MAX(ts) FROM candles_ONE_HOUR WHERE pair = ?
    2. If NULL: download last 365 days of 1h candles from Coinbase REST
    3. If gap > 1 candle interval: download from (last_ts + interval) to now
    4. Insert downloaded candles into DB (ignore duplicates via INSERT OR IGNORE)
    5. Return last N candles for model warm-up

CAPACITY:
  1h candles, 1 year, 50 pairs: 50 x 8760 = 438,000 rows ~ 45MB SQLite
  15m candles, 90 days, 50 pairs: 50 x 8640 = 432,000 rows ~ 44MB
"""

import sqlite3
import time
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger("historical_store")

DB_PATH = Path("data/candles.db")

GRANULARITY_SECONDS = {
    "ONE_HOUR":        3600,
    "FIFTEEN_MINUTE":   900,
    "FIVE_MINUTE":      300,
    "ONE_DAY":        86400,
}


class HistoricalStore:
    """
    SQLite candle store. Thread-safe (connection-per-thread via threading.local).
    """

    def __init__(self, db_path: Path = DB_PATH):
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_schema()

    # -- Connection management --

    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            conn = sqlite3.connect(str(self._db_path))
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA cache_size=-32768")
            self._local.conn = conn
        return self._local.conn

    def _init_schema(self):
        conn = self._conn()
        for gran in GRANULARITY_SECONDS:
            table = f"candles_{gran}"
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {table} (
                    pair    TEXT    NOT NULL,
                    ts      INTEGER NOT NULL,
                    open    REAL    NOT NULL,
                    high    REAL    NOT NULL,
                    low     REAL    NOT NULL,
                    close   REAL    NOT NULL,
                    volume  REAL    NOT NULL DEFAULT 0,
                    PRIMARY KEY (pair, ts)
                )
            """)
            conn.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_{gran}_pair_ts
                ON {table} (pair, ts DESC)
            """)
        # Model performance tracking table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS model_performance (
                model_name  TEXT    NOT NULL,
                pair        TEXT    NOT NULL,
                evaluated_at INTEGER NOT NULL,
                direction_correct INTEGER,
                mae         REAL,
                PRIMARY KEY (model_name, pair, evaluated_at)
            )
        """)
        conn.commit()
        log.info(f"HistoricalStore schema initialised at {self._db_path}")

    # -- Write --

    def insert_candles(self, pair: str, candles: list, granularity: str = "ONE_HOUR") -> int:
        """
        Insert candles into DB. Silently ignores duplicates (INSERT OR IGNORE).
        candles: list of dicts with keys ts/open/high/low/close/volume
                 OR list of dicts with keys start/open/high/low/close/volume
        """
        if not candles:
            return 0

        table = f"candles_{granularity}"
        conn = self._conn()
        rows = []

        for c in candles:
            ts = c.get("ts") or c.get("start")
            if isinstance(ts, str):
                ts = int(datetime.fromisoformat(ts.rstrip("Z")).replace(
                    tzinfo=timezone.utc).timestamp())
            elif isinstance(ts, float):
                ts = int(ts)
            elif isinstance(ts, datetime):
                ts = int(ts.timestamp())
            rows.append((
                pair,
                int(ts),
                float(c["open"]),
                float(c["high"]),
                float(c["low"]),
                float(c["close"]),
                float(c.get("volume", 0)),
            ))

        conn.executemany(
            f"INSERT OR IGNORE INTO {table} (pair,ts,open,high,low,close,volume) "
            f"VALUES (?,?,?,?,?,?,?)",
            rows
        )
        conn.commit()
        inserted = len(rows)
        log.debug(f"Inserted up to {inserted} candles for {pair} ({granularity})")
        return inserted

    # -- Read --

    def get_candles(self, pair: str, granularity: str = "ONE_HOUR",
                    limit: int = 500, before_ts: int = None) -> list:
        """
        Retrieve the most recent N candles for a pair.
        Returns list of dicts, sorted OLDEST first (for model input).
        """
        table = f"candles_{granularity}"
        conn = self._conn()

        if before_ts:
            rows = conn.execute(
                f"SELECT ts,open,high,low,close,volume FROM {table} "
                f"WHERE pair=? AND ts<=? ORDER BY ts DESC LIMIT ?",
                (pair, before_ts, limit)
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT ts,open,high,low,close,volume FROM {table} "
                f"WHERE pair=? ORDER BY ts DESC LIMIT ?",
                (pair, limit)
            ).fetchall()

        rows.reverse()
        return [
            {"ts": r[0], "open": r[1], "high": r[2],
             "low": r[3], "close": r[4], "volume": r[5]}
            for r in rows
        ]

    def get_last_timestamp(self, pair: str, granularity: str = "ONE_HOUR") -> Optional[int]:
        """Return the most recent candle timestamp for a pair, or None if no data."""
        table = f"candles_{granularity}"
        row = self._conn().execute(
            f"SELECT MAX(ts) FROM {table} WHERE pair=?", (pair,)
        ).fetchone()
        return row[0] if row and row[0] else None

    def get_candle_count(self, pair: str, granularity: str = "ONE_HOUR") -> int:
        table = f"candles_{granularity}"
        row = self._conn().execute(
            f"SELECT COUNT(*) FROM {table} WHERE pair=?", (pair,)
        ).fetchone()
        return row[0] if row else 0

    def get_all_pairs(self, granularity: str = "ONE_HOUR") -> list:
        table = f"candles_{granularity}"
        rows = self._conn().execute(
            f"SELECT DISTINCT pair FROM {table}"
        ).fetchall()
        return [r[0] for r in rows]

    # -- Model performance tracking --

    def record_model_performance(self, model_name: str, pair: str,
                                 direction_correct: bool, mae: float):
        conn = self._conn()
        conn.execute(
            "INSERT OR REPLACE INTO model_performance "
            "(model_name, pair, evaluated_at, direction_correct, mae) "
            "VALUES (?,?,?,?,?)",
            (model_name, pair, int(time.time()), int(direction_correct), mae)
        )
        conn.commit()

    def get_model_accuracy(self, model_name: str, pair: str = None,
                           lookback_hours: int = 72) -> float:
        """Return recent directional accuracy for a model (0-1)."""
        cutoff = int(time.time()) - lookback_hours * 3600
        conn = self._conn()
        if pair:
            rows = conn.execute(
                "SELECT AVG(direction_correct) FROM model_performance "
                "WHERE model_name=? AND pair=? AND evaluated_at>=?",
                (model_name, pair, cutoff)
            ).fetchone()
        else:
            rows = conn.execute(
                "SELECT AVG(direction_correct) FROM model_performance "
                "WHERE model_name=? AND evaluated_at>=?",
                (model_name, cutoff)
            ).fetchone()
        return float(rows[0]) if rows and rows[0] is not None else 0.5

    def close(self):
        """Close the thread-local connection if open."""
        if hasattr(self._local, "conn") and self._local.conn is not None:
            self._local.conn.close()
            self._local.conn = None


class HistoricalResume:
    """
    On bot startup, detects gaps in the historical store and downloads
    missing candles from Coinbase REST API before starting live session.
    """

    SEED_HISTORY = {
        "ONE_DAY":        365,   # days
        "ONE_HOUR":        90,   # days
        "FIFTEEN_MINUTE":  14,   # days
    }

    def __init__(self, store: HistoricalStore, coinbase_client):
        self._store = store
        self._client = coinbase_client

    def resume_all(self, pairs: list, granularities: list = None) -> dict:
        """
        Check and fill gaps for all pairs.
        Returns summary dict: {pair: {gran: candles_downloaded}}
        """
        if granularities is None:
            granularities = ["ONE_DAY", "ONE_HOUR", "FIFTEEN_MINUTE"]

        summary = {}
        for pair in pairs:
            summary[pair] = {}
            for gran in granularities:
                try:
                    n = self._resume_pair(pair, gran)
                    summary[pair][gran] = n
                except Exception as e:
                    log.error(f"Resume failed for {pair} {gran}: {e}")
                    summary[pair][gran] = -1

        self._log_resume_summary(summary)
        return summary

    def _resume_pair(self, pair: str, granularity: str) -> int:
        interval_s = GRANULARITY_SECONDS[granularity]
        last_ts = self._store.get_last_timestamp(pair, granularity)
        now_ts = int(time.time())

        if last_ts is None:
            seed_days = self.SEED_HISTORY.get(granularity, 30)
            start_ts = now_ts - seed_days * 86400
            log.info(f"Seeding {pair} {granularity}: {seed_days} days of history")
        else:
            gap_s = now_ts - last_ts
            if gap_s <= interval_s * 1.5:
                log.debug(f"{pair} {granularity}: up to date (gap={gap_s}s)")
                return 0
            start_ts = last_ts + interval_s
            log.info(
                f"Resuming {pair} {granularity}: "
                f"gap={gap_s // 3600}h {(gap_s % 3600) // 60}m "
                f"from {datetime.fromtimestamp(start_ts, tz=timezone.utc).isoformat()}"
            )

        total_inserted = 0
        batch_start = start_ts

        while batch_start < now_ts:
            batch_end = min(batch_start + 300 * interval_s, now_ts)
            try:
                candles = self._fetch_candles(pair, granularity, batch_start, batch_end)
                if not candles:
                    break
                inserted = self._store.insert_candles(pair, candles, granularity)
                total_inserted += inserted
                batch_start = batch_end + interval_s
                time.sleep(0.15)  # Respect Coinbase rate limits
            except Exception as e:
                log.error(f"Batch download failed {pair} {granularity}: {e}")
                break

        log.info(f"Resume complete: {pair} {granularity} -> {total_inserted} new candles")
        return total_inserted

    def _fetch_candles(self, pair: str, granularity: str,
                       start_ts: int, end_ts: int) -> list:
        """Call Coinbase Advanced Trade REST API for historical candles."""
        try:
            response = self._client.get_candles(
                product_id=pair,
                start=str(start_ts),
                end=str(end_ts),
                granularity=granularity,
            )
            candles = response.get("candles", [])
            candles.reverse()
            return candles
        except AttributeError:
            import requests
            url = f"https://api.coinbase.com/api/v3/brokerage/market/products/{pair}/candles"
            params = {
                "start": str(start_ts),
                "end": str(end_ts),
                "granularity": granularity,
                "limit": 300,
            }
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            candles = resp.json().get("candles", [])
            candles.reverse()
            return candles

    def _log_resume_summary(self, summary: dict):
        total = sum(
            v for p in summary.values()
            for v in p.values()
            if isinstance(v, int) and v > 0
        )
        log.info(
            f"Historical resume complete: "
            f"{len(summary)} pairs, {total} total new candles stored"
        )
