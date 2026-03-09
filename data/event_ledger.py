"""
SQLite append-only event ledger.
Records every significant bot event for post-session analysis and learning.

Tables:
  events          — timestamped event log (trade opens/closes, signals, errors)
  learning_state  — statistical learner snapshots (regime-partitioned)
  config_snapshots — config at session start for reproducibility

Thread-safe. Uses WAL mode for concurrent reads. In-memory option for tests.
ZERO real orders. Logging infrastructure only.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Optional

log = logging.getLogger("event_ledger")

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    event_type TEXT NOT NULL,
    pair TEXT,
    data TEXT,
    session_id TEXT
);

CREATE TABLE IF NOT EXISTS learning_state (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    pair TEXT NOT NULL,
    regime TEXT NOT NULL,
    wins INTEGER NOT NULL DEFAULT 0,
    losses INTEGER NOT NULL DEFAULT 0,
    total_pnl REAL NOT NULL DEFAULT 0.0,
    wilson_lower REAL,
    ev_per_trade REAL,
    half_life_hours REAL DEFAULT 48.0,
    data TEXT
);

CREATE TABLE IF NOT EXISTS config_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    session_id TEXT NOT NULL,
    config TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
CREATE INDEX IF NOT EXISTS idx_events_pair ON events(pair);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_learning_pair_regime ON learning_state(pair, regime);
"""


class EventLedger:
    """
    Usage:
        ledger = EventLedger()                    # file-based
        ledger = EventLedger(db_path=":memory:")   # in-memory for tests
        ledger.record("trade_open", pair="ETH-USD", data={...})
        rows = ledger.query("trade_close", pair="ETH-USD", limit=50)
        ledger.save_config_snapshot(session_id, config_dict)
        ledger.close()
    """

    def __init__(self, db_path: str = "data/event_ledger.db",
                 session_id: Optional[str] = None):
        self._db_path = db_path
        self._session_id = session_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self._lock = threading.Lock()
        self._conn = self._connect()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._db_path,
            check_same_thread=False,
            timeout=10.0,
        )
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self):
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    @property
    def session_id(self) -> str:
        return self._session_id

    # ── Record events ──────────────────────────────────────────────────

    def record(self, event_type: str, pair: Optional[str] = None,
               data: Optional[dict] = None):
        """Append an event to the ledger. Thread-safe."""
        ts = datetime.now(timezone.utc).isoformat()
        data_json = json.dumps(data, default=str) if data else None
        with self._lock:
            self._conn.execute(
                "INSERT INTO events (ts, event_type, pair, data, session_id) "
                "VALUES (?, ?, ?, ?, ?)",
                (ts, event_type, pair, data_json, self._session_id),
            )
            self._conn.commit()

    # ── Query events ───────────────────────────────────────────────────

    def query(self, event_type: Optional[str] = None,
              pair: Optional[str] = None,
              limit: int = 100,
              since: Optional[str] = None) -> list[dict]:
        """Query events with optional filters. Returns list of dicts."""
        sql = "SELECT * FROM events WHERE 1=1"
        params: list = []

        if event_type:
            sql += " AND event_type = ?"
            params.append(event_type)
        if pair:
            sql += " AND pair = ?"
            params.append(pair)
        if since:
            sql += " AND ts >= ?"
            params.append(since)

        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        results = []
        for row in rows:
            d = dict(row)
            if d.get("data"):
                try:
                    d["data"] = json.loads(d["data"])
                except (json.JSONDecodeError, TypeError):
                    pass
            results.append(d)
        return results

    def count(self, event_type: Optional[str] = None,
              pair: Optional[str] = None) -> int:
        """Count events matching filters."""
        sql = "SELECT COUNT(*) FROM events WHERE 1=1"
        params: list = []
        if event_type:
            sql += " AND event_type = ?"
            params.append(event_type)
        if pair:
            sql += " AND pair = ?"
            params.append(pair)

        with self._lock:
            return self._conn.execute(sql, params).fetchone()[0]

    # ── Learning state persistence ─────────────────────────────────────

    def save_learning_state(self, pair: str, regime: str,
                            wins: int, losses: int, total_pnl: float,
                            wilson_lower: Optional[float] = None,
                            ev_per_trade: Optional[float] = None,
                            extra_data: Optional[dict] = None):
        """Save a learning state snapshot for a pair+regime."""
        ts = datetime.now(timezone.utc).isoformat()
        data_json = json.dumps(extra_data, default=str) if extra_data else None
        with self._lock:
            self._conn.execute(
                "INSERT INTO learning_state "
                "(ts, pair, regime, wins, losses, total_pnl, wilson_lower, ev_per_trade, data) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ts, pair, regime, wins, losses, total_pnl,
                 wilson_lower, ev_per_trade, data_json),
            )
            self._conn.commit()

    def get_latest_learning_state(self, pair: str, regime: str) -> Optional[dict]:
        """Get the most recent learning state for a pair+regime."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM learning_state "
                "WHERE pair = ? AND regime = ? ORDER BY id DESC LIMIT 1",
                (pair, regime),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        if d.get("data"):
            try:
                d["data"] = json.loads(d["data"])
            except (json.JSONDecodeError, TypeError):
                pass
        return d

    def get_all_learning_states(self) -> list[dict]:
        """Get the latest learning state for each pair+regime combination."""
        sql = """
            SELECT ls.* FROM learning_state ls
            INNER JOIN (
                SELECT pair, regime, MAX(id) as max_id
                FROM learning_state
                GROUP BY pair, regime
            ) latest ON ls.id = latest.max_id
            ORDER BY ls.pair, ls.regime
        """
        with self._lock:
            rows = self._conn.execute(sql).fetchall()
        results = []
        for row in rows:
            d = dict(row)
            if d.get("data"):
                try:
                    d["data"] = json.loads(d["data"])
                except (json.JSONDecodeError, TypeError):
                    pass
            results.append(d)
        return results

    # ── Config snapshots ───────────────────────────────────────────────

    def save_config_snapshot(self, config: dict):
        """Save config at session start for reproducibility."""
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                "INSERT INTO config_snapshots (ts, session_id, config) VALUES (?, ?, ?)",
                (ts, self._session_id, json.dumps(config, default=str)),
            )
            self._conn.commit()
        log.info(f"Config snapshot saved for session {self._session_id}")

    # ── Cleanup ────────────────────────────────────────────────────────

    def close(self):
        """Close the database connection."""
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
        log.info("Event ledger closed")
