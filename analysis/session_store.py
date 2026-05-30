"""Central SQLite database for all session data — trades, signals, regimes,
forecasts, strategy decisions, and cross-session insights.

Follows the same patterns as EventLedger and HistoricalStore:
  - SQLite WAL mode for concurrent reads
  - Thread-safe via threading.Lock
  - check_same_thread=False, timeout=10
  - JSON serialisation for complex fields
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("session_store")

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS sessions (
    session_id    TEXT PRIMARY KEY,
    started_at    TEXT NOT NULL,
    ended_at      TEXT,
    capital_gbp   REAL NOT NULL,
    final_value   REAL,
    total_pnl     REAL,
    total_trades  INTEGER DEFAULT 0,
    win_rate      REAL,
    max_drawdown  REAL,
    config_json   TEXT,
    watchlist_json TEXT,
    verdict       TEXT
);

CREATE TABLE IF NOT EXISTS trades (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    trade_id      TEXT NOT NULL,
    pair          TEXT NOT NULL,
    direction     TEXT NOT NULL,
    size_gbp      REAL NOT NULL,
    entry_price   REAL NOT NULL,
    exit_price    REAL,
    pnl_gbp       REAL,
    pnl_pct       REAL,
    entry_fee     REAL,
    exit_fee      REAL,
    total_fees    REAL,
    reason        TEXT,
    opened_at     TEXT NOT NULL,
    closed_at     TEXT,
    duration_min  REAL,
    strategy      TEXT,
    regime        TEXT,
    signal_strength REAL,
    quote_currency TEXT DEFAULT 'USD',
    trail_active  INTEGER DEFAULT 0,
    best_price    REAL,
    is_partial    INTEGER DEFAULT 0,
    remaining_pct REAL DEFAULT 1.0,
    trigger_type  TEXT,
    forecast_signal TEXT,
    brain_mult    REAL DEFAULT 1.0,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS idx_trades_pair ON trades(pair);
CREATE INDEX IF NOT EXISTS idx_trades_strategy ON trades(strategy);
CREATE INDEX IF NOT EXISTS idx_trades_regime ON trades(regime);
CREATE INDEX IF NOT EXISTS idx_trades_session ON trades(session_id);
CREATE INDEX IF NOT EXISTS idx_trades_closed_at ON trades(closed_at);

CREATE TABLE IF NOT EXISTS signals (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    ts            TEXT NOT NULL,
    pair          TEXT NOT NULL,
    price         REAL,
    regime        TEXT,
    signal        TEXT,
    strength      REAL,
    strategy      TEXT,
    trigger_type  TEXT,
    action        TEXT NOT NULL,
    reason        TEXT,
    size_gbp      REAL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS idx_signals_pair ON signals(pair);
CREATE INDEX IF NOT EXISTS idx_signals_action ON signals(action);
CREATE INDEX IF NOT EXISTS idx_signals_ts ON signals(ts);
CREATE INDEX IF NOT EXISTS idx_signals_strategy ON signals(strategy);

CREATE TABLE IF NOT EXISTS regime_changes (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    ts            TEXT NOT NULL,
    pair          TEXT NOT NULL,
    old_regime    TEXT,
    new_regime    TEXT NOT NULL,
    bull_signals  INTEGER,
    bear_signals  INTEGER,
    total_signals INTEGER,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS idx_regime_pair_ts ON regime_changes(pair, ts);

CREATE TABLE IF NOT EXISTS forecasts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    ts            TEXT NOT NULL,
    pair          TEXT NOT NULL,
    signal        TEXT,
    direction     TEXT,
    confidence    REAL,
    size_factor   REAL,
    garch_regime  TEXT,
    model_votes   TEXT,
    ta_direction  INTEGER,
    reason        TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS idx_forecasts_pair ON forecasts(pair);

CREATE TABLE IF NOT EXISTS strategy_decisions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    ts            TEXT NOT NULL,
    pair          TEXT NOT NULL,
    regime        TEXT,
    selected_strategy TEXT,
    strategy_source   TEXT,
    confidence    REAL,
    reason        TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS idx_strat_dec_pair ON strategy_decisions(pair);

CREATE TABLE IF NOT EXISTS session_insights (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    ts            TEXT NOT NULL,
    insight_type  TEXT NOT NULL,
    pair          TEXT,
    strategy      TEXT,
    regime        TEXT,
    metric_name   TEXT,
    metric_value  REAL,
    recommendation TEXT,
    applied       INTEGER DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS idx_insights_type ON session_insights(insight_type);
"""


class SessionStore:
    """Central database for all session data and cross-session analytics."""

    def __init__(
        self,
        db_path: str = "data/session_store.db",
        session_id: str | None = None,
    ) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()

        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(
            db_path, check_same_thread=False, timeout=10.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)

        self.session_id = session_id or ""

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def start_session(
        self,
        capital_gbp: float,
        config: dict | None = None,
        watchlist: list[str] | None = None,
    ) -> str:
        sid = f"s_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.session_id = sid
        with self._lock:
            self._conn.execute(
                """INSERT INTO sessions
                   (session_id, started_at, capital_gbp, config_json, watchlist_json)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    sid,
                    datetime.now(timezone.utc).isoformat(),
                    capital_gbp,
                    json.dumps(config) if config else None,
                    json.dumps(watchlist) if watchlist else None,
                ),
            )
            self._conn.commit()
        log.info("Session started: %s (capital=%.2f)", sid, capital_gbp)
        return sid

    def end_session(
        self,
        final_value: float,
        total_pnl: float,
        total_trades: int,
        win_rate: float,
        max_drawdown: float,
        verdict: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """UPDATE sessions SET
                   ended_at=?, final_value=?, total_pnl=?, total_trades=?,
                   win_rate=?, max_drawdown=?, verdict=?
                   WHERE session_id=?""",
                (
                    datetime.now(timezone.utc).isoformat(),
                    final_value,
                    total_pnl,
                    total_trades,
                    win_rate,
                    max_drawdown,
                    verdict,
                    self.session_id,
                ),
            )
            self._conn.commit()
        log.info("Session ended: %s (pnl=%.2f, trades=%d)", self.session_id, total_pnl, total_trades)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record_trade(self, t: dict) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO trades
                   (session_id, trade_id, pair, direction, size_gbp, entry_price,
                    exit_price, pnl_gbp, pnl_pct, entry_fee, exit_fee, total_fees,
                    reason, opened_at, closed_at, duration_min, strategy, regime,
                    signal_strength, quote_currency, trail_active, best_price,
                    is_partial, remaining_pct, trigger_type, forecast_signal, brain_mult)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    self.session_id,
                    t.get("id", ""),
                    t.get("pair", ""),
                    t.get("direction", "LONG"),
                    t.get("size_gbp", 0),
                    t.get("entry_price", 0),
                    t.get("exit_price"),
                    t.get("pnl_gbp"),
                    t.get("pnl_pct"),
                    t.get("entry_fee"),
                    t.get("exit_fee"),
                    t.get("total_fees"),
                    t.get("reason"),
                    t.get("opened_at", ""),
                    t.get("closed_at"),
                    t.get("duration_min"),
                    t.get("strategy"),
                    t.get("regime"),
                    t.get("signal_strength"),
                    t.get("quote_currency", "USD"),
                    1 if t.get("trail_active") else 0,
                    t.get("best_price"),
                    1 if t.get("is_partial") else 0,
                    t.get("remaining_pct", 1.0),
                    t.get("trigger_type"),
                    t.get("forecast_signal"),
                    t.get("brain_mult", 1.0),
                ),
            )
            self._conn.commit()

    def record_signal(self, s: dict) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO signals
                   (session_id, ts, pair, price, regime, signal, strength,
                    strategy, trigger_type, action, reason, size_gbp)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    self.session_id,
                    s.get("ts", datetime.now(timezone.utc).isoformat()),
                    s.get("pair", ""),
                    s.get("price"),
                    s.get("regime"),
                    s.get("signal"),
                    s.get("strength"),
                    s.get("strategy"),
                    s.get("trigger"),
                    s.get("action", ""),
                    s.get("reason"),
                    s.get("size_gbp"),
                ),
            )
            self._conn.commit()

    def record_regime_change(
        self,
        pair: str,
        old_regime: str,
        new_regime: str,
        vote_data: dict | None = None,
    ) -> None:
        vote_data = vote_data or {}
        with self._lock:
            self._conn.execute(
                """INSERT INTO regime_changes
                   (session_id, ts, pair, old_regime, new_regime,
                    bull_signals, bear_signals, total_signals)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (
                    self.session_id,
                    datetime.now(timezone.utc).isoformat(),
                    pair,
                    old_regime,
                    new_regime,
                    vote_data.get("bullish", 0),
                    vote_data.get("bearish", 0),
                    vote_data.get("bullish", 0) + vote_data.get("bearish", 0),
                ),
            )
            self._conn.commit()

    def record_forecast(
        self,
        pair: str,
        signal: str = "",
        direction: str = "",
        confidence: float = 0.0,
        size_factor: float = 1.0,
        garch_regime: str = "",
        model_votes: dict | None = None,
        ta_direction: int = 0,
        reason: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO forecasts
                   (session_id, ts, pair, signal, direction, confidence,
                    size_factor, garch_regime, model_votes, ta_direction, reason)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    self.session_id,
                    datetime.now(timezone.utc).isoformat(),
                    pair,
                    signal,
                    direction,
                    confidence,
                    size_factor,
                    garch_regime,
                    json.dumps(model_votes) if model_votes else None,
                    ta_direction,
                    reason,
                ),
            )
            self._conn.commit()

    def record_strategy_decision(
        self,
        pair: str,
        regime: str,
        strategy: str,
        source: str,
        confidence: float = 0.0,
        reason: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO strategy_decisions
                   (session_id, ts, pair, regime, selected_strategy,
                    strategy_source, confidence, reason)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (
                    self.session_id,
                    datetime.now(timezone.utc).isoformat(),
                    pair,
                    regime,
                    strategy,
                    source,
                    confidence,
                    reason,
                ),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Cross-session queries
    # ------------------------------------------------------------------

    def get_all_trades(
        self,
        pair: str | None = None,
        strategy: str | None = None,
        regime: str | None = None,
        since: str | None = None,
        limit: int = 10000,
    ) -> list[dict]:
        clauses, params = ["pnl_gbp IS NOT NULL"], []
        if pair:
            clauses.append("pair = ?")
            params.append(pair)
        if strategy:
            clauses.append("strategy = ?")
            params.append(strategy)
        if regime:
            clauses.append("regime = ?")
            params.append(regime)
        if since:
            clauses.append("closed_at >= ?")
            params.append(since)
        params.append(limit)
        where = " AND ".join(clauses)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM trades WHERE {where} ORDER BY closed_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_all_signals(
        self,
        action: str | None = None,
        pair: str | None = None,
        since: str | None = None,
        limit: int = 50000,
    ) -> list[dict]:
        clauses, params = ["1=1"], []
        if action:
            clauses.append("action = ?")
            params.append(action)
        if pair:
            clauses.append("pair = ?")
            params.append(pair)
        if since:
            clauses.append("ts >= ?")
            params.append(since)
        params.append(limit)
        where = " AND ".join(clauses)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM signals WHERE {where} ORDER BY ts DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_regime_history(self, pair: str, since: str | None = None) -> list[dict]:
        clauses, params = ["pair = ?"], [pair]
        if since:
            clauses.append("ts >= ?")
            params.append(since)
        where = " AND ".join(clauses)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM regime_changes WHERE {where} ORDER BY ts",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session_list(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY started_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Aggregate queries
    # ------------------------------------------------------------------

    def win_rate_by(self, group_col: str, min_trades: int = 5) -> dict:
        if group_col not in ("pair", "strategy", "regime"):
            raise ValueError(f"Invalid group column: {group_col}")
        with self._lock:
            rows = self._conn.execute(
                f"""SELECT {group_col},
                       COUNT(*) as trades,
                       SUM(CASE WHEN pnl_gbp > 0 THEN 1 ELSE 0 END) as wins,
                       SUM(pnl_gbp) as total_pnl,
                       AVG(pnl_gbp) as avg_pnl
                    FROM trades
                    WHERE pnl_gbp IS NOT NULL
                    GROUP BY {group_col}
                    HAVING trades >= ?
                    ORDER BY total_pnl DESC""",
                (min_trades,),
            ).fetchall()
        return {
            r[group_col]: {
                "trades": r["trades"],
                "wins": r["wins"],
                "wr": r["wins"] / r["trades"] if r["trades"] > 0 else 0,
                "total_pnl": r["total_pnl"],
                "avg_pnl": r["avg_pnl"],
            }
            for r in rows
        }

    def pnl_by(self, group_col: str) -> dict:
        if group_col not in ("pair", "strategy", "regime"):
            raise ValueError(f"Invalid group column: {group_col}")
        with self._lock:
            rows = self._conn.execute(
                f"""SELECT {group_col}, SUM(pnl_gbp) as total_pnl, COUNT(*) as trades
                    FROM trades WHERE pnl_gbp IS NOT NULL
                    GROUP BY {group_col}
                    ORDER BY total_pnl DESC""",
            ).fetchall()
        return {r[group_col]: {"total_pnl": r["total_pnl"], "trades": r["trades"]} for r in rows}

    def combo_performance(self, min_trades: int = 3) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT pair, strategy, regime,
                       COUNT(*) as trades,
                       SUM(CASE WHEN pnl_gbp > 0 THEN 1 ELSE 0 END) as wins,
                       SUM(pnl_gbp) as total_pnl,
                       AVG(pnl_gbp) as avg_pnl
                    FROM trades
                    WHERE pnl_gbp IS NOT NULL
                    GROUP BY pair, strategy, regime
                    HAVING trades >= ?
                    ORDER BY total_pnl DESC""",
                (min_trades,),
            ).fetchall()
        return [
            {
                "pair": r["pair"],
                "strategy": r["strategy"],
                "regime": r["regime"],
                "trades": r["trades"],
                "wins": r["wins"],
                "wr": r["wins"] / r["trades"] if r["trades"] > 0 else 0,
                "total_pnl": r["total_pnl"],
                "avg_pnl": r["avg_pnl"],
            }
            for r in rows
        ]

    def hour_performance(self, min_trades: int = 5) -> dict:
        with self._lock:
            rows = self._conn.execute(
                """SELECT CAST(strftime('%%H', opened_at) AS INTEGER) as hour,
                       COUNT(*) as trades,
                       SUM(CASE WHEN pnl_gbp > 0 THEN 1 ELSE 0 END) as wins,
                       SUM(pnl_gbp) as total_pnl
                    FROM trades
                    WHERE pnl_gbp IS NOT NULL AND opened_at != ''
                    GROUP BY hour
                    HAVING trades >= ?
                    ORDER BY hour""",
                (min_trades,),
            ).fetchall()
        return {
            r["hour"]: {
                "trades": r["trades"],
                "wins": r["wins"],
                "wr": r["wins"] / r["trades"] if r["trades"] > 0 else 0,
                "total_pnl": r["total_pnl"],
            }
            for r in rows
        }

    # ------------------------------------------------------------------
    # Insights
    # ------------------------------------------------------------------

    def save_insight(
        self,
        insight_type: str,
        recommendation: str,
        pair: str | None = None,
        strategy: str | None = None,
        regime: str | None = None,
        metric_name: str | None = None,
        metric_value: float | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO session_insights
                   (session_id, ts, insight_type, pair, strategy, regime,
                    metric_name, metric_value, recommendation)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    self.session_id,
                    datetime.now(timezone.utc).isoformat(),
                    insight_type,
                    pair,
                    strategy,
                    regime,
                    metric_name,
                    metric_value,
                    recommendation,
                ),
            )
            self._conn.commit()

    def get_latest_insights(
        self, insight_type: str | None = None, limit: int = 100
    ) -> list[dict]:
        clauses, params = ["1=1"], []
        if insight_type:
            clauses.append("insight_type = ?")
            params.append(insight_type)
        params.append(limit)
        where = " AND ".join(clauses)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM session_insights WHERE {where} ORDER BY ts DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_unapplied_insights(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM session_insights WHERE applied = 0 ORDER BY ts DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_insight_applied(self, insight_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE session_insights SET applied = 1 WHERE id = ?",
                (insight_id,),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def trade_count(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM trades WHERE pnl_gbp IS NOT NULL"
            ).fetchone()
        return row[0] if row else 0

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
        log.info("SessionStore closed")
