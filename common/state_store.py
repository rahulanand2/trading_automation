"""
common/state_store.py — Shared state store for cross-agent coordination.

Thread-safe key-value store backed by SQLite for persistence.
Agents read/write shared state (e.g. current regime, portfolio heat,
active signals) without direct coupling.

Part of AlphaMachine V2 infrastructure.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("state_store")

_DEFAULT_DB = "data/alpha_state.db"


class StateStore:
    """Thread-safe persistent key-value state store.

    Usage:
        store = StateStore()
        store.set("portfolio.heat", 0.65, namespace="risk")
        heat = store.get("portfolio.heat", namespace="risk")  # 0.65
        store.set("regime.BTC-USD", "BULL_TREND", namespace="market", ttl_s=3600)
    """

    def __init__(self, db_path: str = _DEFAULT_DB):
        self._db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS state (
                namespace TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL,
                expires_at REAL,
                PRIMARY KEY (namespace, key)
            )
        """)
        self._conn.commit()

    def set(self, key: str, value: Any, namespace: str = "default",
            ttl_s: Optional[float] = None) -> None:
        """Set a key-value pair. Value is JSON-serialised."""
        now = time.time()
        expires = now + ttl_s if ttl_s else None
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO state (namespace, key, value, updated_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (namespace, key, json.dumps(value), now, expires),
            )
            self._conn.commit()

    def get(self, key: str, namespace: str = "default",
            default: Any = None) -> Any:
        """Get a value by key. Returns default if missing or expired."""
        with self._lock:
            row = self._conn.execute(
                "SELECT value, expires_at FROM state WHERE namespace=? AND key=?",
                (namespace, key),
            ).fetchone()
        if row is None:
            return default
        value_json, expires_at = row
        if expires_at and time.time() > expires_at:
            self.delete(key, namespace)
            return default
        return json.loads(value_json)

    def get_namespace(self, namespace: str) -> dict[str, Any]:
        """Get all non-expired key-value pairs in a namespace."""
        now = time.time()
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, value, expires_at FROM state WHERE namespace=?",
                (namespace,),
            ).fetchall()
        result = {}
        for key, value_json, expires_at in rows:
            if expires_at and now > expires_at:
                continue
            result[key] = json.loads(value_json)
        return result

    def delete(self, key: str, namespace: str = "default") -> None:
        """Delete a key."""
        with self._lock:
            self._conn.execute(
                "DELETE FROM state WHERE namespace=? AND key=?",
                (namespace, key),
            )
            self._conn.commit()

    def cleanup_expired(self) -> int:
        """Remove all expired entries. Returns count removed."""
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM state WHERE expires_at IS NOT NULL AND expires_at < ?",
                (time.time(),),
            )
            self._conn.commit()
            return cursor.rowcount

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._conn.close()
