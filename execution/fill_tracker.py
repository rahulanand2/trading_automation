"""
execution/fill_tracker.py — Unified fill tracking across all platforms.

Records every fill from every platform in a single SQLite database.
Provides slippage stats, execution quality reports, and per-platform metrics.

V2 module — follows existing .db patterns (WAL mode, thread-safe).
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger("fill_tracker")

_DEFAULT_DB = "data/execution_fills.db"


class FillTracker:
    """Unified fill tracking across all execution platforms.

    Usage:
        ft = FillTracker()
        ft.record_fill({
            "platform": "coinbase", "instrument": "BTC-USD",
            "direction": 1, "requested_price": 65000.0,
            "fill_price": 65010.0, "quantity": 0.01,
            "fees": 3.90, "execution_latency_ms": 120,
        })
        stats = ft.get_slippage_stats("coinbase")
        report = ft.get_execution_quality_report()
    """

    def __init__(self, db_path: str = _DEFAULT_DB):
        self._db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS fills (
                fill_id TEXT PRIMARY KEY,
                platform TEXT NOT NULL,
                instrument TEXT NOT NULL,
                direction INTEGER NOT NULL,
                requested_price REAL,
                fill_price REAL NOT NULL,
                slippage_bps REAL NOT NULL DEFAULT 0,
                quantity REAL NOT NULL,
                notional_usd REAL NOT NULL DEFAULT 0,
                fees REAL NOT NULL DEFAULT 0,
                gas_cost REAL NOT NULL DEFAULT 0,
                execution_latency_ms REAL NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'FILLED',
                order_type TEXT NOT NULL DEFAULT 'MARKET',
                created_at TEXT NOT NULL,
                session_date TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_fills_platform ON fills(platform);
            CREATE INDEX IF NOT EXISTS idx_fills_session ON fills(session_date);
            CREATE INDEX IF NOT EXISTS idx_fills_instrument ON fills(instrument);
        """)
        self._conn.commit()

    def record_fill(self, fill_data: dict) -> str:
        """Record an execution fill.

        Args:
            fill_data: Dict with keys:
                platform, instrument, direction, requested_price, fill_price,
                quantity, fees (opt), gas_cost (opt), execution_latency_ms (opt),
                status (opt), order_type (opt).

        Returns:
            fill_id (UUID string).
        """
        fill_id = fill_data.get("fill_id", uuid.uuid4().hex[:12])
        platform = fill_data.get("platform", "unknown")
        instrument = fill_data.get("instrument", "")
        direction = fill_data.get("direction", 1)
        requested = fill_data.get("requested_price", 0)
        fill_price = fill_data.get("fill_price", 0)
        quantity = fill_data.get("quantity", 0)
        fees = fill_data.get("fees", 0)
        gas_cost = fill_data.get("gas_cost", 0)
        latency = fill_data.get("execution_latency_ms", 0)
        status = fill_data.get("status", "FILLED")
        order_type = fill_data.get("order_type", "MARKET")

        # Compute slippage in basis points
        slippage_bps = 0.0
        if requested and requested > 0 and fill_price > 0:
            slippage_bps = abs(direction * (fill_price - requested) / requested) * 10_000

        notional = fill_price * quantity
        now = datetime.now(timezone.utc)

        with self._lock:
            self._conn.execute(
                """INSERT INTO fills
                   (fill_id, platform, instrument, direction, requested_price,
                    fill_price, slippage_bps, quantity, notional_usd, fees,
                    gas_cost, execution_latency_ms, status, order_type,
                    created_at, session_date)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (fill_id, platform, instrument, direction, requested,
                 fill_price, slippage_bps, quantity, notional, fees,
                 gas_cost, latency, status, order_type,
                 now.isoformat(), now.strftime("%Y-%m-%d")),
            )
            self._conn.commit()

        return fill_id

    def get_fills_today(self) -> list[dict]:
        """Get all fills for today."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM fills WHERE session_date=? ORDER BY created_at DESC",
                (today,),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_fills(self, platform: Optional[str] = None, limit: int = 100) -> list[dict]:
        """Get recent fills, optionally filtered by platform."""
        with self._lock:
            if platform:
                rows = self._conn.execute(
                    "SELECT * FROM fills WHERE platform=? ORDER BY created_at DESC LIMIT ?",
                    (platform, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM fills ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_slippage_stats(self, platform: str) -> dict:
        """Get slippage statistics for a platform.

        Returns:
            Dict with avg_slippage_bps, max_slippage_bps, median_slippage_bps,
            fill_count, total_fees, avg_latency_ms.
        """
        with self._lock:
            rows = self._conn.execute(
                """SELECT slippage_bps, fees, execution_latency_ms
                   FROM fills WHERE platform=? AND status='FILLED'""",
                (platform,),
            ).fetchall()

        if not rows:
            return {
                "avg_slippage_bps": 0.0, "max_slippage_bps": 0.0,
                "median_slippage_bps": 0.0, "fill_count": 0,
                "total_fees": 0.0, "avg_latency_ms": 0.0,
            }

        slippages = sorted(r[0] for r in rows)
        fees = sum(r[1] for r in rows)
        latencies = [r[2] for r in rows]

        return {
            "avg_slippage_bps": sum(slippages) / len(slippages),
            "max_slippage_bps": max(slippages),
            "median_slippage_bps": slippages[len(slippages) // 2],
            "fill_count": len(rows),
            "total_fees": fees,
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0,
        }

    def get_execution_quality_report(self) -> dict:
        """Get a full execution quality report across all platforms.

        Returns:
            Dict with per-platform stats, total fills, total fees,
            and overall slippage average.
        """
        with self._lock:
            platforms = [r[0] for r in self._conn.execute(
                "SELECT DISTINCT platform FROM fills"
            ).fetchall()]

        report = {
            "platforms": {},
            "total_fills": 0,
            "total_fees": 0.0,
            "total_notional": 0.0,
        }

        for p in platforms:
            stats = self.get_slippage_stats(p)
            report["platforms"][p] = stats
            report["total_fills"] += stats["fill_count"]
            report["total_fees"] += stats["total_fees"]

        with self._lock:
            row = self._conn.execute(
                "SELECT SUM(notional_usd) FROM fills WHERE status='FILLED'"
            ).fetchone()
            report["total_notional"] = row[0] or 0.0

        return report

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._conn.close()

    def _row_to_dict(self, row: tuple) -> dict:
        cols = [
            "fill_id", "platform", "instrument", "direction",
            "requested_price", "fill_price", "slippage_bps", "quantity",
            "notional_usd", "fees", "gas_cost", "execution_latency_ms",
            "status", "order_type", "created_at", "session_date",
        ]
        return dict(zip(cols, row))
