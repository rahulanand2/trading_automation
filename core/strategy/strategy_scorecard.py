"""StrategyScorecard — real-time per-strategy performance tracking with dynamic weighting.

Tracks every trade outcome per strategy, computing rolling metrics:
  - Win rate (overall + per-regime)
  - Profit factor (gross_wins / gross_losses)
  - Average P&L per trade (EV)
  - Average holding time
  - Consecutive loss tracking
  - Risk-adjusted return (Sharpe-like: mean_pnl / std_pnl)

Produces a composite score (0–100) used by StrategySelector to weight
strategy selection. Strategies with strong live performance get higher
scores; strategies that are losing money get penalised.

SQLite-backed for cross-session persistence. Thread-safe.
"""
from __future__ import annotations

import logging
import math
import sqlite3
import statistics
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger("strategy_scorecard")

DB_PATH = "data/strategy_scorecard.db"


@dataclass
class StrategyMetrics:
    """Computed metrics for a single strategy."""

    strategy: str
    trades: int = 0
    wins: int = 0
    losses: int = 0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    total_pnl: float = 0.0
    total_fees: float = 0.0
    avg_pnl: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    avg_duration_min: float = 0.0
    max_consecutive_losses: int = 0
    sharpe: float = 0.0
    composite_score: float = 0.0


@dataclass
class RegimeMetrics:
    """Per-regime breakdown for a strategy."""

    strategy: str
    regime: str
    trades: int = 0
    wins: int = 0
    win_rate: float = 0.0
    total_pnl: float = 0.0
    avg_pnl: float = 0.0


class StrategyScorecard:
    """SQLite-backed strategy performance tracker.

    Usage:
        scorecard = StrategyScorecard()
        scorecard.record_trade(trade_dict)  # After each trade close
        metrics = scorecard.get_metrics("ADX Trend Strength")
        weights = scorecard.get_weights()  # {strategy: 0.0-2.0}
        report = scorecard.generate_report()
    """

    # Minimum trades before a strategy gets a meaningful score
    MIN_TRADES_FOR_SCORE = 5

    # Composite score weights (sum = 100)
    W_WIN_RATE = 25.0
    W_PROFIT_FACTOR = 25.0
    W_EV = 20.0
    W_SHARPE = 15.0
    W_CONSISTENCY = 15.0  # Penalises long loss streaks

    def __init__(self, db_path: str = DB_PATH, session_id: str = "") -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._session_id = session_id
        self._lock = threading.Lock()
        self._conn_local = threading.local()
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._conn_local, "conn") or self._conn_local.conn is None:
            conn = sqlite3.connect(str(self._db_path))
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.row_factory = sqlite3.Row
            self._conn_local.conn = conn
        return self._conn_local.conn

    def _init_schema(self) -> None:
        conn = self._conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS scorecard_trades (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                ts              TEXT NOT NULL,
                session_id      TEXT DEFAULT '',
                strategy        TEXT NOT NULL,
                pair            TEXT NOT NULL,
                regime          TEXT DEFAULT '',
                direction       TEXT DEFAULT 'LONG',
                pnl_gbp         REAL DEFAULT 0,
                pnl_pct         REAL DEFAULT 0,
                size_gbp        REAL DEFAULT 0,
                total_fees      REAL DEFAULT 0,
                duration_min    REAL DEFAULT 0,
                exit_reason     TEXT DEFAULT '',
                entry_price     REAL DEFAULT 0,
                exit_price      REAL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_sc_strategy
                ON scorecard_trades(strategy);
            CREATE INDEX IF NOT EXISTS idx_sc_regime
                ON scorecard_trades(strategy, regime);
            CREATE INDEX IF NOT EXISTS idx_sc_session
                ON scorecard_trades(session_id);
            CREATE INDEX IF NOT EXISTS idx_sc_ts
                ON scorecard_trades(ts);
        """)
        conn.commit()
        log.info("StrategyScorecard schema initialised at %s", self._db_path)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record_trade(self, t: dict) -> None:
        """Record a completed trade from the paper portfolio callback.

        Expects the standard trade summary dict with keys:
            strategy, pair, regime, direction, pnl_gbp, pnl_pct,
            size_gbp, total_fees, duration_min, reason, entry_price,
            exit_price, closed_at
        """
        strategy = t.get("strategy", "unknown")
        if not strategy or strategy == "unknown":
            return

        now = t.get("closed_at", datetime.now(timezone.utc).isoformat())

        with self._lock:
            conn = self._conn()
            conn.execute(
                """INSERT INTO scorecard_trades
                   (ts, session_id, strategy, pair, regime, direction,
                    pnl_gbp, pnl_pct, size_gbp, total_fees, duration_min,
                    exit_reason, entry_price, exit_price)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    now,
                    self._session_id,
                    strategy,
                    t.get("pair", ""),
                    t.get("regime", ""),
                    t.get("direction", "LONG"),
                    t.get("pnl_gbp", 0.0),
                    t.get("pnl_pct", 0.0),
                    t.get("size_gbp", 0.0),
                    t.get("total_fees", 0.0),
                    t.get("duration_min", 0.0),
                    t.get("reason", ""),
                    t.get("entry_price", 0.0),
                    t.get("exit_price", 0.0),
                ),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Metrics computation
    # ------------------------------------------------------------------

    def get_metrics(self, strategy: str) -> StrategyMetrics:
        """Compute full metrics for a single strategy across all sessions."""
        conn = self._conn()
        rows = conn.execute(
            "SELECT pnl_gbp, pnl_pct, total_fees, duration_min "
            "FROM scorecard_trades WHERE strategy = ? ORDER BY ts",
            (strategy,),
        ).fetchall()

        m = StrategyMetrics(strategy=strategy)
        if not rows:
            return m

        pnls = []
        durations = []
        consecutive_losses = 0
        max_consec = 0

        for row in rows:
            pnl = row["pnl_gbp"]
            pnls.append(pnl)
            durations.append(row["duration_min"] or 0.0)
            m.total_fees += row["total_fees"] or 0.0

            if pnl > 0:
                m.wins += 1
                m.gross_profit += pnl
                consecutive_losses = 0
            else:
                m.losses += 1
                m.gross_loss += abs(pnl)
                consecutive_losses += 1
                max_consec = max(max_consec, consecutive_losses)

        m.trades = len(rows)
        m.total_pnl = sum(pnls)
        m.avg_pnl = m.total_pnl / m.trades if m.trades else 0.0
        m.win_rate = m.wins / m.trades if m.trades else 0.0
        m.profit_factor = (
            m.gross_profit / m.gross_loss if m.gross_loss > 0 else
            (float("inf") if m.gross_profit > 0 else 0.0)
        )
        m.avg_win = m.gross_profit / m.wins if m.wins else 0.0
        m.avg_loss = m.gross_loss / m.losses if m.losses else 0.0
        m.avg_duration_min = sum(durations) / len(durations) if durations else 0.0
        m.max_consecutive_losses = max_consec

        # Sharpe-like ratio: mean / stdev of per-trade P&L
        if len(pnls) >= 2:
            std = statistics.stdev(pnls)
            m.sharpe = m.avg_pnl / std if std > 0 else 0.0
        else:
            m.sharpe = 0.0

        m.composite_score = self._compute_composite(m)
        return m

    def get_all_metrics(self) -> list[StrategyMetrics]:
        """Compute metrics for all strategies, sorted by composite score descending."""
        conn = self._conn()
        strategies = [
            row[0] for row in
            conn.execute(
                "SELECT DISTINCT strategy FROM scorecard_trades"
            ).fetchall()
        ]
        results = [self.get_metrics(s) for s in strategies]
        results.sort(key=lambda m: m.composite_score, reverse=True)
        return results

    def get_regime_metrics(self, strategy: str) -> list[RegimeMetrics]:
        """Get per-regime breakdown for a strategy."""
        conn = self._conn()
        rows = conn.execute(
            "SELECT regime, pnl_gbp FROM scorecard_trades "
            "WHERE strategy = ? ORDER BY regime",
            (strategy,),
        ).fetchall()

        regime_data: dict[str, list[float]] = {}
        for row in rows:
            regime = row["regime"] or "unknown"
            regime_data.setdefault(regime, []).append(row["pnl_gbp"])

        results = []
        for regime, pnls in sorted(regime_data.items()):
            wins = sum(1 for p in pnls if p > 0)
            total = len(pnls)
            results.append(RegimeMetrics(
                strategy=strategy,
                regime=regime,
                trades=total,
                wins=wins,
                win_rate=wins / total if total else 0.0,
                total_pnl=sum(pnls),
                avg_pnl=sum(pnls) / total if total else 0.0,
            ))
        return results

    # ------------------------------------------------------------------
    # Dynamic weighting
    # ------------------------------------------------------------------

    def get_weights(self) -> dict[str, float]:
        """Return dynamic weight multipliers for all strategies.

        Returns:
            Dict mapping strategy name to weight (0.3 to 2.0).
            - 1.0 = neutral (insufficient data or average performance)
            - >1.0 = boost (strong performer)
            - <1.0 = penalise (weak performer)
        """
        all_metrics = self.get_all_metrics()
        if not all_metrics:
            return {}

        weights = {}
        for m in all_metrics:
            if m.trades < self.MIN_TRADES_FOR_SCORE:
                weights[m.strategy] = 1.0  # Neutral until enough data
                continue

            # Map composite score (0-100) to weight (0.3-2.0)
            # Score 50 → weight 1.0 (neutral)
            # Score 100 → weight 2.0 (double boost)
            # Score 0 → weight 0.3 (heavy penalty)
            if m.composite_score >= 50:
                # 50-100 → 1.0-2.0
                weights[m.strategy] = 1.0 + (m.composite_score - 50) / 50.0
            else:
                # 0-50 → 0.3-1.0
                weights[m.strategy] = 0.3 + (m.composite_score / 50.0) * 0.7

        return weights

    def get_weight(self, strategy: str) -> float:
        """Get the dynamic weight for a single strategy."""
        m = self.get_metrics(strategy)
        if m.trades < self.MIN_TRADES_FOR_SCORE:
            return 1.0

        score = m.composite_score
        if score >= 50:
            return 1.0 + (score - 50) / 50.0
        else:
            return 0.3 + (score / 50.0) * 0.7

    # ------------------------------------------------------------------
    # Composite scoring
    # ------------------------------------------------------------------

    def _compute_composite(self, m: StrategyMetrics) -> float:
        """Compute composite score (0-100) from individual metrics."""
        if m.trades < self.MIN_TRADES_FOR_SCORE:
            return 50.0  # Neutral score — not enough data

        score = 0.0

        # Win rate component (0-25 pts)
        # 60%+ WR = full marks, 30% = 0
        wr_norm = max(0.0, min(1.0, (m.win_rate - 0.30) / 0.30))
        score += wr_norm * self.W_WIN_RATE

        # Profit factor component (0-25 pts)
        # PF 2.0+ = full marks, PF 0.5 = 0
        pf = min(m.profit_factor, 3.0)  # Cap to avoid inf distortion
        pf_norm = max(0.0, min(1.0, (pf - 0.5) / 1.5))
        score += pf_norm * self.W_PROFIT_FACTOR

        # EV component (0-20 pts)
        # Positive EV = good, negative = bad
        # Normalise: EV of +0.20 GBP/trade = full marks, -0.20 = 0
        ev_norm = max(0.0, min(1.0, (m.avg_pnl + 0.20) / 0.40))
        score += ev_norm * self.W_EV

        # Sharpe component (0-15 pts)
        # Sharpe > 0.3 = full marks, < -0.1 = 0
        sharpe_norm = max(0.0, min(1.0, (m.sharpe + 0.1) / 0.4))
        score += sharpe_norm * self.W_SHARPE

        # Consistency component (0-15 pts)
        # Penalise long losing streaks
        # 0 consecutive losses = full marks, 5+ = 0
        consec_penalty = max(0.0, min(1.0, 1.0 - m.max_consecutive_losses / 5.0))
        score += consec_penalty * self.W_CONSISTENCY

        return round(score, 1)

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def generate_report(self) -> str:
        """Generate a human-readable strategy performance report."""
        all_metrics = self.get_all_metrics()
        if not all_metrics:
            return "No strategy data recorded yet."

        lines = ["## Strategy Scorecard", ""]
        lines.append(
            f"| {'Strategy':<30} | {'Trades':>6} | {'WR':>5} | "
            f"{'PF':>5} | {'EV':>7} | {'P&L':>8} | {'Sharpe':>6} | "
            f"{'MaxCL':>5} | {'Score':>5} | {'Weight':>6} |"
        )
        lines.append("|" + "-" * 32 + "|" + (("-" * 8 + "|") * 8))

        weights = self.get_weights()
        for m in all_metrics:
            w = weights.get(m.strategy, 1.0)
            pf_str = f"{m.profit_factor:.2f}" if m.profit_factor < 100 else "inf"
            lines.append(
                f"| {m.strategy:<30} | {m.trades:>6} | "
                f"{m.win_rate*100:>4.0f}% | {pf_str:>5} | "
                f"{m.avg_pnl:>+6.2f} | {m.total_pnl:>+7.2f} | "
                f"{m.sharpe:>+5.2f} | {m.max_consecutive_losses:>5} | "
                f"{m.composite_score:>5.1f} | {w:>5.2f}x |"
            )

        lines.append("")

        # Regime breakdown for top strategies
        top_strategies = [m for m in all_metrics if m.trades >= self.MIN_TRADES_FOR_SCORE][:5]
        if top_strategies:
            lines.append("### Top Strategy Regime Breakdown")
            lines.append("")
            for m in top_strategies:
                regime_metrics = self.get_regime_metrics(m.strategy)
                if regime_metrics:
                    lines.append(f"**{m.strategy}** (score={m.composite_score:.1f})")
                    for rm in regime_metrics:
                        lines.append(
                            f"  - {rm.regime}: {rm.trades} trades, "
                            f"{rm.win_rate*100:.0f}% WR, "
                            f"GBP{rm.total_pnl:+.2f}"
                        )
                    lines.append("")

        # Recommendations
        lines.append("### Recommendations")
        lines.append("")
        for m in all_metrics:
            if m.trades >= self.MIN_TRADES_FOR_SCORE:
                if m.composite_score < 30:
                    lines.append(
                        f"- **DISABLE** {m.strategy}: score={m.composite_score:.1f}, "
                        f"WR={m.win_rate*100:.0f}%, PnL=GBP{m.total_pnl:+.2f}"
                    )
                elif m.composite_score >= 70:
                    lines.append(
                        f"- **BOOST** {m.strategy}: score={m.composite_score:.1f}, "
                        f"WR={m.win_rate*100:.0f}%, PnL=GBP{m.total_pnl:+.2f}"
                    )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def trade_count(self, strategy: Optional[str] = None) -> int:
        """Count total recorded trades, optionally filtered by strategy."""
        conn = self._conn()
        if strategy:
            row = conn.execute(
                "SELECT COUNT(*) FROM scorecard_trades WHERE strategy = ?",
                (strategy,),
            ).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) FROM scorecard_trades").fetchone()
        return row[0] if row else 0

    def strategies(self) -> list[str]:
        """Return list of all strategy names with recorded trades."""
        conn = self._conn()
        rows = conn.execute(
            "SELECT DISTINCT strategy FROM scorecard_trades ORDER BY strategy"
        ).fetchall()
        return [row[0] for row in rows]

    def close(self) -> None:
        """Close the database connection."""
        if hasattr(self._conn_local, "conn") and self._conn_local.conn:
            self._conn_local.conn.close()
            self._conn_local.conn = None
