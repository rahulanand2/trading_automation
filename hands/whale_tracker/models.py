"""
hands/whale_tracker/models.py — SQLite models for whale tracking.

Stores tracked wallets and their trade history. Plain SQLite (no ORM)
following the project's existing .db patterns (WAL mode, thread-safe).

Database: data/whale_tracker.db
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger("whale_tracker.models")

_DEFAULT_DB = "data/whale_tracker.db"


class WalletStatus:
    ACTIVE = "ACTIVE"
    SUSPENDED = "SUSPENDED"
    RETIRED = "RETIRED"


class TradeOutcome:
    PENDING = "PENDING"
    WON = "WON"
    LOST = "LOST"


@dataclass
class TrackedWallet:
    """A whale wallet being tracked for copy trading."""
    address: str
    platform: str = "polymarket"
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    total_pnl: float = 0.0
    primary_domains: str = ""       # Comma-separated: "crypto,politics,sports"
    first_seen: str = ""            # ISO8601
    last_active: str = ""           # ISO8601
    status: str = WalletStatus.ACTIVE
    consecutive_losses: int = 0
    score: float = 0.0

    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.wins / self.total_trades


@dataclass
class WhaleTradeLog:
    """A single trade made by a tracked whale."""
    trade_id: str = ""
    wallet_address: str = ""
    market_id: str = ""
    market_title: str = ""
    direction: int = 1              # 1=YES/LONG, -1=NO/SHORT
    size_usd: float = 0.0
    price: float = 0.0              # Entry price (0-1 for prediction markets)
    timestamp: str = ""             # ISO8601
    outcome: str = TradeOutcome.PENDING
    pnl: float = 0.0
    platform: str = "polymarket"


class WhaleTrackerDB:
    """SQLite-backed storage for whale tracking data.

    Usage:
        db = WhaleTrackerDB()
        db.upsert_wallet(wallet)
        db.record_trade(trade)
        wallets = db.get_active_wallets()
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
            CREATE TABLE IF NOT EXISTS wallets (
                address TEXT PRIMARY KEY,
                platform TEXT NOT NULL DEFAULT 'polymarket',
                total_trades INTEGER NOT NULL DEFAULT 0,
                wins INTEGER NOT NULL DEFAULT 0,
                losses INTEGER NOT NULL DEFAULT 0,
                total_pnl REAL NOT NULL DEFAULT 0,
                primary_domains TEXT NOT NULL DEFAULT '',
                first_seen TEXT NOT NULL,
                last_active TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                consecutive_losses INTEGER NOT NULL DEFAULT 0,
                score REAL NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS trade_log (
                trade_id TEXT PRIMARY KEY,
                wallet_address TEXT NOT NULL,
                market_id TEXT NOT NULL DEFAULT '',
                market_title TEXT NOT NULL DEFAULT '',
                direction INTEGER NOT NULL DEFAULT 1,
                size_usd REAL NOT NULL DEFAULT 0,
                price REAL NOT NULL DEFAULT 0,
                timestamp TEXT NOT NULL,
                outcome TEXT NOT NULL DEFAULT 'PENDING',
                pnl REAL NOT NULL DEFAULT 0,
                platform TEXT NOT NULL DEFAULT 'polymarket',
                FOREIGN KEY (wallet_address) REFERENCES wallets(address)
            );

            CREATE INDEX IF NOT EXISTS idx_trades_wallet ON trade_log(wallet_address);
            CREATE INDEX IF NOT EXISTS idx_trades_outcome ON trade_log(outcome);
            CREATE INDEX IF NOT EXISTS idx_wallets_status ON wallets(status);
        """)
        self._conn.commit()

    def upsert_wallet(self, wallet: TrackedWallet) -> None:
        """Insert or update a tracked wallet."""
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO wallets
                   (address, platform, total_trades, wins, losses, total_pnl,
                    primary_domains, first_seen, last_active, status,
                    consecutive_losses, score)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (wallet.address, wallet.platform, wallet.total_trades,
                 wallet.wins, wallet.losses, wallet.total_pnl,
                 wallet.primary_domains, wallet.first_seen, wallet.last_active,
                 wallet.status, wallet.consecutive_losses, wallet.score),
            )
            self._conn.commit()

    def get_wallet(self, address: str) -> Optional[TrackedWallet]:
        """Get a single wallet by address."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM wallets WHERE address=?", (address,)
            ).fetchone()
        if row is None:
            return None
        return self._row_to_wallet(row)

    def get_active_wallets(self) -> list[TrackedWallet]:
        """Get all ACTIVE wallets."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM wallets WHERE status=? ORDER BY score DESC",
                (WalletStatus.ACTIVE,),
            ).fetchall()
        return [self._row_to_wallet(r) for r in rows]

    def get_all_wallets(self) -> list[TrackedWallet]:
        """Get all wallets regardless of status."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM wallets ORDER BY score DESC"
            ).fetchall()
        return [self._row_to_wallet(r) for r in rows]

    def record_trade(self, trade: WhaleTradeLog) -> None:
        """Record a whale trade."""
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO trade_log
                   (trade_id, wallet_address, market_id, market_title,
                    direction, size_usd, price, timestamp, outcome, pnl, platform)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (trade.trade_id, trade.wallet_address, trade.market_id,
                 trade.market_title, trade.direction, trade.size_usd,
                 trade.price, trade.timestamp, trade.outcome, trade.pnl,
                 trade.platform),
            )
            self._conn.commit()

    def get_wallet_trades(
        self, address: str, limit: int = 50,
    ) -> list[WhaleTradeLog]:
        """Get recent trades for a wallet."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM trade_log WHERE wallet_address=? ORDER BY timestamp DESC LIMIT ?",
                (address, limit),
            ).fetchall()
        return [self._row_to_trade(r) for r in rows]

    def get_pending_trades(self) -> list[WhaleTradeLog]:
        """Get all trades with PENDING outcome."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM trade_log WHERE outcome=?",
                (TradeOutcome.PENDING,),
            ).fetchall()
        return [self._row_to_trade(r) for r in rows]

    def update_trade_outcome(
        self, trade_id: str, outcome: str, pnl: float,
    ) -> None:
        """Update a trade's outcome and P&L."""
        with self._lock:
            self._conn.execute(
                "UPDATE trade_log SET outcome=?, pnl=? WHERE trade_id=?",
                (outcome, pnl, trade_id),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_wallet(self, row: tuple) -> TrackedWallet:
        return TrackedWallet(
            address=row[0], platform=row[1], total_trades=row[2],
            wins=row[3], losses=row[4], total_pnl=row[5],
            primary_domains=row[6], first_seen=row[7], last_active=row[8],
            status=row[9], consecutive_losses=row[10], score=row[11],
        )

    def _row_to_trade(self, row: tuple) -> WhaleTradeLog:
        return WhaleTradeLog(
            trade_id=row[0], wallet_address=row[1], market_id=row[2],
            market_title=row[3], direction=row[4], size_usd=row[5],
            price=row[6], timestamp=row[7], outcome=row[8], pnl=row[9],
            platform=row[10],
        )
