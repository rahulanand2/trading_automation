"""Trade Outcome Journal — structured decision log with future-price tracking.

Records every signal evaluation (TAKEN + REJECTED) with full decision context:
  - Market state: regime, pair score, spread, volatility
  - Strategy decision: strategy name, signal strength, trigger type
  - Forecast context: ensemble signal, confidence, direction
  - Portfolio state: open positions, cash, drawdown
  - Sizing context: brain multiplier, quant sizer recommendation

After recording, the OutcomeFiller fills in what the price did at 15m, 1h, 4h,
and 24h horizons. This enables:
  - "Were our rejection reasons correct?" (counterfactual analysis)
  - "Which gate is blocking the most profitable signals?"
  - "Which (pair, regime, strategy) combos have the best forward returns?"

SQLite WAL mode, thread-safe, indexed for analytics queries.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger("trade_journal")

# Bitmask for outcome_filled column
FILLED_15M = 1
FILLED_1H = 2
FILLED_4H = 4
FILLED_24H = 8
FILLED_ALL = FILLED_15M | FILLED_1H | FILLED_4H | FILLED_24H

# Horizon definitions (label, seconds, bitmask)
HORIZONS = [
    ("15m", 15 * 60, FILLED_15M),
    ("1h", 60 * 60, FILLED_1H),
    ("4h", 4 * 60 * 60, FILLED_4H),
    ("24h", 24 * 60 * 60, FILLED_24H),
]

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS journal_entries (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id        TEXT NOT NULL UNIQUE,
    session_id      TEXT NOT NULL,
    ts              TEXT NOT NULL,
    pair            TEXT NOT NULL,
    price           REAL NOT NULL,

    -- Decision
    action          TEXT NOT NULL,       -- TAKEN / REJECTED
    direction       INTEGER DEFAULT 0,  -- 1=long, -1=short, 0=hold
    signal_strength REAL DEFAULT 0.0,

    -- Context at time of decision
    regime          TEXT,
    strategy        TEXT,
    trigger_type    TEXT,
    rejection_reason TEXT,

    -- Market context
    pair_score      REAL,
    spread_bps      REAL,
    volatility      REAL,

    -- Portfolio state
    size_gbp        REAL,
    position_count  INTEGER,
    portfolio_value REAL,
    cash_available  REAL,
    drawdown_pct    REAL,

    -- Forecast context
    forecast_signal TEXT,
    forecast_confidence REAL,
    forecast_direction  TEXT,

    -- Brain/learner context
    brain_mult      REAL,
    brain_win_rate  REAL,

    -- Extra context (JSON blob for extensibility)
    context_json    TEXT,

    -- Linked trade (if TAKEN and position opened)
    trade_id        TEXT,

    -- Outcome tracking (filled by OutcomeFiller)
    price_15m       REAL,
    price_1h        REAL,
    price_4h        REAL,
    price_24h       REAL,
    outcome_15m     REAL,   -- directional pct change
    outcome_1h      REAL,
    outcome_4h      REAL,
    outcome_24h     REAL,
    outcome_filled  INTEGER DEFAULT 0,  -- bitmask

    -- Trade outcome (filled when trade closes, if TAKEN)
    trade_pnl_gbp   REAL,
    trade_pnl_pct   REAL,
    trade_exit_reason TEXT,
    trade_duration_min REAL
);

CREATE INDEX IF NOT EXISTS idx_je_pair ON journal_entries(pair);
CREATE INDEX IF NOT EXISTS idx_je_action ON journal_entries(action);
CREATE INDEX IF NOT EXISTS idx_je_ts ON journal_entries(ts);
CREATE INDEX IF NOT EXISTS idx_je_strategy ON journal_entries(strategy);
CREATE INDEX IF NOT EXISTS idx_je_regime ON journal_entries(regime);
CREATE INDEX IF NOT EXISTS idx_je_session ON journal_entries(session_id);
CREATE INDEX IF NOT EXISTS idx_je_trade_id ON journal_entries(trade_id);
CREATE INDEX IF NOT EXISTS idx_je_outcome_filled ON journal_entries(outcome_filled);
CREATE INDEX IF NOT EXISTS idx_je_rejection ON journal_entries(rejection_reason);
"""


@dataclass
class JournalEntry:
    """Data class for creating a journal entry."""
    pair: str
    price: float
    action: str  # TAKEN / REJECTED
    direction: int = 0
    signal_strength: float = 0.0
    regime: str = ""
    strategy: str = ""
    trigger_type: str = "candle_close"
    rejection_reason: str = ""
    pair_score: float = 0.0
    spread_bps: float = 0.0
    volatility: float = 0.0
    size_gbp: float = 0.0
    position_count: int = 0
    portfolio_value: float = 0.0
    cash_available: float = 0.0
    drawdown_pct: float = 0.0
    forecast_signal: str = ""
    forecast_confidence: float = 0.0
    forecast_direction: str = ""
    brain_mult: float = 1.0
    brain_win_rate: float = 0.0
    context: dict = field(default_factory=dict)
    trade_id: str = ""


class TradeJournal:
    """SQLite-backed decision journal with outcome tracking."""

    def __init__(
        self,
        db_path: str = "data/trade_journal.db",
        session_id: str = "",
    ) -> None:
        self._db_path = db_path
        self.session_id = session_id
        self._lock = threading.Lock()

        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(
            db_path, check_same_thread=False, timeout=10.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        log.info("TradeJournal opened: %s (session=%s)", db_path, session_id)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record(self, entry: JournalEntry) -> str:
        """Record a signal evaluation. Returns the entry_id."""
        entry_id = f"j_{uuid.uuid4().hex[:10]}"
        now = datetime.now(timezone.utc).isoformat()
        context_json = json.dumps(entry.context) if entry.context else None

        with self._lock:
            self._conn.execute(
                """INSERT INTO journal_entries
                   (entry_id, session_id, ts, pair, price,
                    action, direction, signal_strength,
                    regime, strategy, trigger_type, rejection_reason,
                    pair_score, spread_bps, volatility,
                    size_gbp, position_count, portfolio_value,
                    cash_available, drawdown_pct,
                    forecast_signal, forecast_confidence, forecast_direction,
                    brain_mult, brain_win_rate, context_json, trade_id)
                   VALUES (?,?,?,?,?, ?,?,?, ?,?,?,?, ?,?,?, ?,?,?, ?,?, ?,?,?, ?,?,?,?)""",
                (
                    entry_id, self.session_id, now, entry.pair, entry.price,
                    entry.action, entry.direction, entry.signal_strength,
                    entry.regime, entry.strategy, entry.trigger_type,
                    entry.rejection_reason,
                    entry.pair_score, entry.spread_bps, entry.volatility,
                    entry.size_gbp, entry.position_count, entry.portfolio_value,
                    entry.cash_available, entry.drawdown_pct,
                    entry.forecast_signal, entry.forecast_confidence,
                    entry.forecast_direction,
                    entry.brain_mult, entry.brain_win_rate,
                    context_json, entry.trade_id,
                ),
            )
            self._conn.commit()
        return entry_id

    def record_trade_outcome(
        self,
        trade_id: str,
        pnl_gbp: float,
        pnl_pct: float,
        exit_reason: str,
        duration_min: float,
    ) -> None:
        """Fill in trade outcome when a position closes."""
        with self._lock:
            self._conn.execute(
                """UPDATE journal_entries SET
                   trade_pnl_gbp=?, trade_pnl_pct=?,
                   trade_exit_reason=?, trade_duration_min=?
                   WHERE trade_id=? AND action='TAKEN'""",
                (pnl_gbp, pnl_pct, exit_reason, duration_min, trade_id),
            )
            self._conn.commit()

    def fill_outcome(
        self,
        entry_id: str,
        horizon_label: str,
        future_price: float,
    ) -> None:
        """Fill a single price outcome for a journal entry."""
        # Find entry to compute directional outcome
        with self._lock:
            row = self._conn.execute(
                "SELECT price, direction, outcome_filled FROM journal_entries WHERE entry_id=?",
                (entry_id,),
            ).fetchone()

        if not row:
            return

        entry_price = row["price"]
        direction = row["direction"] or 1  # default to long for outcome calc
        current_filled = row["outcome_filled"] or 0

        # Directional return: positive = "would have been profitable"
        if entry_price > 0:
            raw_pct = (future_price - entry_price) / entry_price
            outcome_pct = raw_pct * direction
        else:
            outcome_pct = 0.0

        # Map horizon to columns and bitmask
        col_map = {
            "15m": ("price_15m", "outcome_15m", FILLED_15M),
            "1h": ("price_1h", "outcome_1h", FILLED_1H),
            "4h": ("price_4h", "outcome_4h", FILLED_4H),
            "24h": ("price_24h", "outcome_24h", FILLED_24H),
        }
        if horizon_label not in col_map:
            return

        price_col, outcome_col, bitmask = col_map[horizon_label]
        new_filled = current_filled | bitmask

        with self._lock:
            self._conn.execute(
                f"""UPDATE journal_entries SET
                    {price_col}=?, {outcome_col}=?, outcome_filled=?
                    WHERE entry_id=?""",
                (future_price, outcome_pct, new_filled, entry_id),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_pending_outcomes(self, limit: int = 500) -> list[dict]:
        """Get entries that still need outcome filling."""
        with self._lock:
            rows = self._conn.execute(
                """SELECT entry_id, ts, pair, price, direction, outcome_filled
                   FROM journal_entries
                   WHERE outcome_filled < ?
                   ORDER BY ts ASC
                   LIMIT ?""",
                (FILLED_ALL, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_entries(
        self,
        action: Optional[str] = None,
        pair: Optional[str] = None,
        strategy: Optional[str] = None,
        regime: Optional[str] = None,
        rejection_reason: Optional[str] = None,
        session_id: Optional[str] = None,
        since: Optional[str] = None,
        limit: int = 5000,
    ) -> list[dict]:
        """Query journal entries with optional filters."""
        clauses, params = ["1=1"], []
        if action:
            clauses.append("action = ?")
            params.append(action)
        if pair:
            clauses.append("pair = ?")
            params.append(pair)
        if strategy:
            clauses.append("strategy = ?")
            params.append(strategy)
        if regime:
            clauses.append("regime = ?")
            params.append(regime)
        if rejection_reason:
            clauses.append("rejection_reason = ?")
            params.append(rejection_reason)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if since:
            clauses.append("ts >= ?")
            params.append(since)
        params.append(limit)
        where = " AND ".join(clauses)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM journal_entries WHERE {where} ORDER BY ts DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def count(self, action: Optional[str] = None) -> int:
        """Count journal entries, optionally filtered by action."""
        with self._lock:
            if action:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM journal_entries WHERE action=?",
                    (action,),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM journal_entries",
                ).fetchone()
        return row[0] if row else 0

    # ------------------------------------------------------------------
    # Analytics
    # ------------------------------------------------------------------

    def rejection_analysis(self, min_entries: int = 5) -> list[dict]:
        """Analyze rejected signals: were the rejections correct?

        Returns rejection reasons ranked by the average 1h directional
        outcome of rejected signals. High positive outcomes mean we're
        incorrectly rejecting profitable signals.
        """
        with self._lock:
            rows = self._conn.execute(
                """SELECT rejection_reason,
                       COUNT(*) as total,
                       AVG(outcome_1h) as avg_outcome_1h,
                       AVG(outcome_4h) as avg_outcome_4h,
                       SUM(CASE WHEN outcome_1h > 0 THEN 1 ELSE 0 END) as would_win_1h,
                       SUM(CASE WHEN outcome_4h > 0 THEN 1 ELSE 0 END) as would_win_4h
                   FROM journal_entries
                   WHERE action='REJECTED'
                     AND outcome_filled & ? > 0
                     AND rejection_reason IS NOT NULL
                     AND rejection_reason != ''
                   GROUP BY rejection_reason
                   HAVING total >= ?
                   ORDER BY avg_outcome_1h DESC""",
                (FILLED_1H, min_entries),
            ).fetchall()
        results = []
        for r in rows:
            total = r["total"]
            results.append({
                "rejection_reason": r["rejection_reason"],
                "total": total,
                "avg_outcome_1h": r["avg_outcome_1h"],
                "avg_outcome_4h": r["avg_outcome_4h"],
                "would_win_rate_1h": r["would_win_1h"] / total if total > 0 else 0,
                "would_win_rate_4h": r["would_win_4h"] / total if total > 0 else 0,
            })
        return results

    def gate_effectiveness(self) -> list[dict]:
        """Compare TAKEN vs REJECTED outcomes by rejection reason.

        Helps identify which gates are adding value (correctly blocking
        losing signals) vs destroying value (blocking winning signals).
        """
        with self._lock:
            # Average outcome for TAKEN signals
            taken_row = self._conn.execute(
                """SELECT AVG(outcome_1h) as avg_1h, AVG(outcome_4h) as avg_4h,
                       COUNT(*) as total
                   FROM journal_entries
                   WHERE action='TAKEN' AND outcome_filled & ? > 0""",
                (FILLED_1H,),
            ).fetchone()

            # Per-gate rejected outcomes
            gate_rows = self._conn.execute(
                """SELECT rejection_reason,
                       COUNT(*) as rejected_count,
                       AVG(outcome_1h) as rejected_avg_1h,
                       AVG(outcome_4h) as rejected_avg_4h
                   FROM journal_entries
                   WHERE action='REJECTED'
                     AND outcome_filled & ? > 0
                     AND rejection_reason IS NOT NULL
                     AND rejection_reason != ''
                   GROUP BY rejection_reason
                   HAVING rejected_count >= 3
                   ORDER BY rejected_avg_1h DESC""",
                (FILLED_1H,),
            ).fetchall()

        taken_avg = taken_row["avg_1h"] if taken_row else 0
        results = []
        for r in gate_rows:
            rejected_avg = r["rejected_avg_1h"] or 0
            # Value added = rejected outcome - taken outcome
            # Positive = gate is blocking signals that would have done BETTER than taken
            # Negative = gate is correctly blocking losing signals
            value_added = rejected_avg - (taken_avg or 0)
            results.append({
                "gate": r["rejection_reason"],
                "rejected_count": r["rejected_count"],
                "rejected_avg_1h": rejected_avg,
                "rejected_avg_4h": r["rejected_avg_4h"],
                "taken_avg_1h": taken_avg,
                "value_vs_taken": value_added,
                "verdict": "OVER_FILTERING" if value_added > 0.005 else "EFFECTIVE",
            })
        return results

    def strategy_forward_returns(self, min_entries: int = 5) -> list[dict]:
        """Forward returns by strategy for TAKEN signals."""
        with self._lock:
            rows = self._conn.execute(
                """SELECT strategy,
                       COUNT(*) as total,
                       AVG(outcome_1h) as avg_1h,
                       AVG(outcome_4h) as avg_4h,
                       AVG(trade_pnl_pct) as avg_trade_pnl,
                       SUM(CASE WHEN trade_pnl_gbp > 0 THEN 1 ELSE 0 END) as wins,
                       SUM(trade_pnl_gbp) as total_pnl
                   FROM journal_entries
                   WHERE action='TAKEN'
                     AND strategy IS NOT NULL
                     AND strategy != ''
                   GROUP BY strategy
                   HAVING total >= ?
                   ORDER BY avg_1h DESC""",
                (min_entries,),
            ).fetchall()
        results = []
        for r in rows:
            total = r["total"]
            results.append({
                "strategy": r["strategy"],
                "total": total,
                "avg_1h_return": r["avg_1h"],
                "avg_4h_return": r["avg_4h"],
                "avg_trade_pnl": r["avg_trade_pnl"],
                "win_rate": r["wins"] / total if total > 0 else 0,
                "total_pnl": r["total_pnl"],
            })
        return results

    def generate_report(self) -> dict:
        """Generate a comprehensive journal analysis report."""
        total = self.count()
        taken = self.count("TAKEN")
        rejected = self.count("REJECTED")

        return {
            "total_entries": total,
            "taken": taken,
            "rejected": rejected,
            "take_rate": taken / total if total > 0 else 0,
            "rejection_analysis": self.rejection_analysis(),
            "gate_effectiveness": self.gate_effectiveness(),
            "strategy_returns": self.strategy_forward_returns(),
        }

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
        log.info("TradeJournal closed")
