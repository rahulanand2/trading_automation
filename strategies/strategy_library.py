"""SQLite-backed strategy library for storing and retrieving StrategySpec objects.

Provides persistent storage with WAL mode and thread-safe access via
threading.local() connections (same pattern as data/historical_store.py).
Includes 15 built-in seed strategies covering all regime types.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from strategies.strategy_spec import EntryRule, ExitRule, SizingRule, StrategySpec

log = logging.getLogger("strategy_library")


class StrategyLibrary:
    """SQLite-backed store for StrategySpec objects.

    Thread-safe via connection-per-thread (threading.local).
    """

    def __init__(self, db_path: str = "data/strategy_library.db") -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_schema()

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            conn = sqlite3.connect(str(self._db_path))
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA cache_size=-32768")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return self._local.conn

    def _init_schema(self) -> None:
        conn = self._conn()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS strategies (
                id              TEXT PRIMARY KEY,
                name            TEXT,
                source          TEXT,
                status          TEXT DEFAULT 'active',
                regime_targets  TEXT,
                direction       TEXT,
                spec_json       TEXT,
                backtest_sharpe REAL DEFAULT 0,
                backtest_wr     REAL DEFAULT 0,
                live_pnl        REAL DEFAULT 0,
                live_trades     INTEGER DEFAULT 0,
                generation      INTEGER DEFAULT 0,
                created_at      TEXT,
                updated_at      TEXT
            )
        """)
        conn.commit()
        log.info(f"StrategyLibrary schema initialised at {self._db_path}")

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def save(self, spec: StrategySpec, status: str = "active") -> None:
        """Upsert a StrategySpec into the library."""
        now = datetime.now(timezone.utc).isoformat()
        spec_json = json.dumps(spec.to_dict(), default=str)
        regime_targets = json.dumps(spec.regime_targets)

        conn = self._conn()
        conn.execute(
            """
            INSERT INTO strategies
                (id, name, source, status, regime_targets, direction,
                 spec_json, generation, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name           = excluded.name,
                source         = excluded.source,
                status         = excluded.status,
                regime_targets = excluded.regime_targets,
                direction      = excluded.direction,
                spec_json      = excluded.spec_json,
                generation     = excluded.generation,
                updated_at     = excluded.updated_at
            """,
            (
                spec.id, spec.name, spec.source, status,
                regime_targets, spec.direction, spec_json,
                spec.generation, spec.created_at, now,
            ),
        )
        conn.commit()
        log.debug(f"Saved strategy {spec.name!r} ({spec.id})")

    def update_stats(
        self,
        strategy_id: str,
        sharpe: float = None,
        wr: float = None,
        live_pnl: float = None,
        live_trades: int = None,
    ) -> None:
        """Update performance statistics for a strategy."""
        now = datetime.now(timezone.utc).isoformat()
        conn = self._conn()

        if sharpe is not None:
            conn.execute(
                "UPDATE strategies SET backtest_sharpe = ?, updated_at = ? WHERE id = ?",
                (sharpe, now, strategy_id),
            )
        if wr is not None:
            conn.execute(
                "UPDATE strategies SET backtest_wr = ?, updated_at = ? WHERE id = ?",
                (wr, now, strategy_id),
            )
        if live_pnl is not None:
            conn.execute(
                "UPDATE strategies SET live_pnl = ?, updated_at = ? WHERE id = ?",
                (live_pnl, now, strategy_id),
            )
        if live_trades is not None:
            conn.execute(
                "UPDATE strategies SET live_trades = ?, updated_at = ? WHERE id = ?",
                (live_trades, now, strategy_id),
            )
        conn.commit()
        log.debug(f"Updated stats for strategy {strategy_id}")

    def set_status(self, strategy_id: str, status: str) -> None:
        """Set strategy status: 'active', 'testing', 'retired', or 'evolved'."""
        now = datetime.now(timezone.utc).isoformat()
        conn = self._conn()
        conn.execute(
            "UPDATE strategies SET status = ?, updated_at = ? WHERE id = ?",
            (status, now, strategy_id),
        )
        conn.commit()
        log.debug(f"Set strategy {strategy_id} status to {status!r}")

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get(self, strategy_id: str) -> StrategySpec | None:
        """Retrieve a single strategy by ID, or None if not found."""
        conn = self._conn()
        row = conn.execute(
            "SELECT spec_json FROM strategies WHERE id = ?", (strategy_id,)
        ).fetchone()
        if row is None:
            return None
        return StrategySpec.from_dict(json.loads(row["spec_json"]))

    def get_all(self, status: str = "active") -> list[StrategySpec]:
        """Retrieve all strategies with the given status."""
        conn = self._conn()
        rows = conn.execute(
            "SELECT spec_json FROM strategies WHERE status = ? ORDER BY name",
            (status,),
        ).fetchall()
        return [StrategySpec.from_dict(json.loads(r["spec_json"])) for r in rows]

    def get_for_regime(self, regime: str, status: str = "active") -> list[StrategySpec]:
        """Retrieve strategies that target the given regime."""
        conn = self._conn()
        # Use JSON-based search on the regime_targets column
        pattern = f'%"{regime}"%'
        rows = conn.execute(
            "SELECT spec_json FROM strategies WHERE status = ? "
            "AND regime_targets LIKE ? ORDER BY name",
            (status, pattern),
        ).fetchall()
        return [StrategySpec.from_dict(json.loads(r["spec_json"])) for r in rows]

    def count(self) -> int:
        """Return total number of strategies across all statuses."""
        conn = self._conn()
        row = conn.execute("SELECT COUNT(*) AS cnt FROM strategies").fetchone()
        return row["cnt"] if row else 0

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the thread-local connection if open."""
        if hasattr(self._local, "conn") and self._local.conn is not None:
            self._local.conn.close()
            self._local.conn = None


# ======================================================================
# Built-in seed strategies
# ======================================================================


def seed_builtin_strategies() -> list[StrategySpec]:
    """Return 15 built-in strategies covering all regime types.

    These are practical, ready-to-backtest strategy specs with proper
    entry rules, exit rules, sizing, and regime targets.
    """
    now = datetime.now(timezone.utc).isoformat()

    strategies: list[StrategySpec] = []

    # -----------------------------------------------------------------
    # 1. RSI Bounce — BULL_TREND, long
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="RSI Bounce",
        description="Buy oversold RSI bounces during bull trends with EMA cross confirmation.",
        regime_targets=["BULL_TREND"],
        direction="long",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="rsi", condition="lt", value=35.0, weight=1.5),
            EntryRule(indicator="ema_cross", condition="cross_above", value=0.0, weight=1.0),
        ],
        exit_rules=[
            ExitRule(indicator="rsi", condition="gt", value=65.0, exit_type="close"),
            ExitRule(indicator="atr_pct", condition="gt", value=3.0, exit_type="trailing"),
        ],
        sizing=SizingRule(base_pct=0.01, scale_with="atr", max_pct=0.05),
        min_score_pct=0.55,
        tags=["momentum", "mean-reversion", "oversold"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 2. MACD Momentum — BULL_TREND, long
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="MACD Momentum",
        description="Ride bullish MACD momentum in strong trends confirmed by ADX.",
        regime_targets=["BULL_TREND"],
        direction="long",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="macd_hist", condition="gt", value=0.0, weight=1.5),
            EntryRule(indicator="adx", condition="gt", value=25.0, weight=1.0),
        ],
        exit_rules=[
            ExitRule(indicator="macd_hist", condition="lt", value=0.0, exit_type="close"),
            ExitRule(indicator="atr_pct", condition="gt", value=2.5, exit_type="trailing"),
        ],
        sizing=SizingRule(base_pct=0.01, scale_with="confidence", max_pct=0.05),
        min_score_pct=0.55,
        tags=["trend-following", "momentum"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 3. BB Squeeze Breakout — LOW_VOL_RANGE, both
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="BB Squeeze Breakout",
        description="Catch volatility expansion after Bollinger Band squeeze periods.",
        regime_targets=["LOW_VOL_RANGE"],
        direction="both",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="bb_position", condition="gt", value=1.0, weight=1.5),
            EntryRule(indicator="atr_pct", condition="lt", value=1.5, weight=1.0),
            EntryRule(indicator="macd_hist", condition="gt", value=0.0, weight=0.5),
        ],
        exit_rules=[
            ExitRule(indicator="bb_position", condition="lt", value=0.8, exit_type="close"),
            ExitRule(indicator="atr_pct", condition="gt", value=3.0, exit_type="trailing"),
        ],
        sizing=SizingRule(base_pct=0.01, scale_with="atr", max_pct=0.04),
        min_score_pct=0.55,
        tags=["breakout", "volatility", "squeeze"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 4. SuperTrend Follow — BULL_TREND / BEAR_TREND, both
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="SuperTrend Follow",
        description="Follow supertrend direction in trending markets with ADX filter.",
        regime_targets=["BULL_TREND", "BEAR_TREND"],
        direction="both",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="supertrend", condition="gt", value=0.0, weight=1.5),
            EntryRule(indicator="adx", condition="gt", value=20.0, weight=1.0),
        ],
        exit_rules=[
            ExitRule(indicator="supertrend", condition="lt", value=0.0, exit_type="close"),
            ExitRule(indicator="atr_pct", condition="gt", value=3.5, exit_type="trailing"),
        ],
        sizing=SizingRule(base_pct=0.01, scale_with="atr", max_pct=0.05),
        min_score_pct=0.55,
        tags=["trend-following", "supertrend"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 5. Mean Reversion RSI — LOW_VOL_RANGE, both
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="Mean Reversion RSI",
        description="Fade RSI extremes in ranging markets using BB position confirmation.",
        regime_targets=["LOW_VOL_RANGE"],
        direction="both",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="rsi", condition="lt", value=30.0, weight=1.5),
            EntryRule(indicator="bb_position", condition="lt", value=0.1, weight=1.0),
        ],
        exit_rules=[
            ExitRule(indicator="rsi", condition="gt", value=55.0, exit_type="close"),
            ExitRule(indicator="bb_position", condition="gt", value=0.5, exit_type="close"),
        ],
        sizing=SizingRule(base_pct=0.01, scale_with="atr", max_pct=0.04),
        min_score_pct=0.55,
        tags=["mean-reversion", "oversold", "range"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 6. Momentum Burst — BULL_TREND, long
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="Momentum Burst",
        description="High-conviction long when RSI, MACD, and volume all confirm bullish momentum.",
        regime_targets=["BULL_TREND"],
        direction="long",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="rsi", condition="gt", value=55.0, weight=1.0),
            EntryRule(indicator="macd_hist", condition="gt", value=0.0, weight=1.0),
            EntryRule(indicator="rvol", condition="gt", value=1.5, weight=1.5),
        ],
        exit_rules=[
            ExitRule(indicator="rsi", condition="lt", value=45.0, exit_type="close"),
            ExitRule(indicator="rvol", condition="lt", value=0.8, exit_type="trailing"),
        ],
        sizing=SizingRule(base_pct=0.015, scale_with="confidence", max_pct=0.05),
        min_score_pct=0.6,
        tags=["momentum", "volume", "high-conviction"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 7. Bear Fade — BEAR_TREND, short
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="Bear Fade",
        description="Short overbought rallies in bear trends with supertrend and EMA confirmation.",
        regime_targets=["BEAR_TREND"],
        direction="short",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="rsi", condition="gt", value=65.0, weight=1.0),
            EntryRule(indicator="supertrend", condition="lt", value=0.0, weight=1.5),
            EntryRule(indicator="ema_cross", condition="cross_below", value=0.0, weight=1.0),
        ],
        exit_rules=[
            ExitRule(indicator="rsi", condition="lt", value=40.0, exit_type="close"),
            ExitRule(indicator="supertrend", condition="gt", value=0.0, exit_type="close"),
        ],
        sizing=SizingRule(base_pct=0.01, scale_with="atr", max_pct=0.04),
        min_score_pct=0.6,
        tags=["short", "bear", "fade", "overbought"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 8. VWAP Reversion — LOW_VOL_RANGE / HIGH_VOL_CHOP, both
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="VWAP Reversion",
        description="Mean-revert to VWAP when price deviates significantly in choppy/ranging markets.",
        regime_targets=["LOW_VOL_RANGE", "HIGH_VOL_CHOP"],
        direction="both",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="vwap_position", condition="lt", value=-2.0, weight=1.5),
            EntryRule(indicator="rsi", condition="lt", value=35.0, weight=1.0),
        ],
        exit_rules=[
            ExitRule(indicator="vwap_position", condition="gt", value=-0.5, exit_type="close"),
            ExitRule(indicator="rsi", condition="gt", value=55.0, exit_type="close"),
        ],
        sizing=SizingRule(base_pct=0.01, scale_with="atr", max_pct=0.04),
        min_score_pct=0.55,
        tags=["mean-reversion", "vwap", "range"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 9. ADX Trend Strength — BULL_TREND / BEAR_TREND, both
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="ADX Trend Strength",
        description="Enter strong directional moves confirmed by ADX > 30 with DI crossover.",
        regime_targets=["BULL_TREND", "BEAR_TREND"],
        direction="both",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="adx", condition="gt", value=30.0, weight=1.5),
            EntryRule(indicator="ema_cross", condition="cross_above", value=0.0, weight=1.0),
            EntryRule(indicator="macd_hist", condition="gt", value=0.0, weight=0.5),
        ],
        exit_rules=[
            ExitRule(indicator="adx", condition="lt", value=20.0, exit_type="close"),
            ExitRule(indicator="atr_pct", condition="gt", value=3.0, exit_type="trailing"),
        ],
        sizing=SizingRule(base_pct=0.01, scale_with="confidence", max_pct=0.05),
        min_score_pct=0.55,
        tags=["trend-following", "adx", "strong-trend"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 10. Stoch RSI Cross — TRANSITIONING, both
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="Stoch RSI Cross",
        description="Catch early moves in transitioning markets via stoch RSI K/D crossover.",
        regime_targets=["TRANSITIONING"],
        direction="both",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="stoch_rsi", condition="cross_above", value=20.0, weight=1.5),
            EntryRule(indicator="rsi", condition="lt", value=45.0, weight=1.0),
        ],
        exit_rules=[
            ExitRule(indicator="stoch_rsi", condition="gt", value=80.0, exit_type="close"),
            ExitRule(indicator="rsi", condition="gt", value=65.0, exit_type="close"),
        ],
        sizing=SizingRule(base_pct=0.008, scale_with="atr", max_pct=0.03),
        min_score_pct=0.55,
        tags=["stochastic", "transitioning", "early-signal"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 11. OBV Divergence — BULL_TREND, long
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="OBV Divergence",
        description="Buy when OBV trends up (accumulation) but price dips — hidden bullish divergence.",
        regime_targets=["BULL_TREND"],
        direction="long",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="obv_trend", condition="gt", value=0.0, weight=1.5),
            EntryRule(indicator="rsi", condition="lt", value=45.0, weight=1.0),
        ],
        exit_rules=[
            ExitRule(indicator="obv_trend", condition="lt", value=0.0, exit_type="close"),
            ExitRule(indicator="rsi", condition="gt", value=65.0, exit_type="close"),
        ],
        sizing=SizingRule(base_pct=0.01, scale_with="confidence", max_pct=0.04),
        min_score_pct=0.55,
        tags=["divergence", "obv", "accumulation"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 12. CCI Extreme — HIGH_VOL_CHOP, both
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="CCI Extreme",
        description="Fade CCI extremes in high-volatility chop with relative volume confirmation.",
        regime_targets=["HIGH_VOL_CHOP"],
        direction="both",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="cci", condition="lt", value=-100.0, weight=1.5),
            EntryRule(indicator="rvol", condition="gt", value=1.2, weight=1.0),
        ],
        exit_rules=[
            ExitRule(indicator="cci", condition="gt", value=0.0, exit_type="close"),
            ExitRule(indicator="atr_pct", condition="gt", value=3.5, exit_type="trailing"),
        ],
        sizing=SizingRule(base_pct=0.008, scale_with="atr", max_pct=0.03),
        min_score_pct=0.55,
        tags=["cci", "extreme", "high-volatility", "fade"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 13. Triple EMA — BULL_TREND, long
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="Triple EMA",
        description="Classic triple EMA alignment (price > EMA9 > EMA20 > EMA50) for trend entry.",
        regime_targets=["BULL_TREND"],
        direction="long",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="ema_cross", condition="gt", value=0.0, weight=1.5),
            EntryRule(indicator="rsi", condition="gt", value=50.0, weight=0.5),
            EntryRule(indicator="adx", condition="gt", value=20.0, weight=1.0),
        ],
        exit_rules=[
            ExitRule(indicator="ema_cross", condition="lt", value=0.0, exit_type="close"),
            ExitRule(indicator="atr_pct", condition="gt", value=2.5, exit_type="trailing"),
        ],
        sizing=SizingRule(base_pct=0.01, scale_with="atr", max_pct=0.05),
        min_score_pct=0.55,
        tags=["trend-following", "ema", "alignment"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 14. Volatility Compression — LOW_VOL_RANGE, both
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="Volatility Compression",
        description="Enter before volatility expansion: low ATR + BB squeeze + early momentum build-up.",
        regime_targets=["LOW_VOL_RANGE"],
        direction="both",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="atr_pct", condition="lt", value=1.0, weight=1.5),
            EntryRule(indicator="bb_position", condition="gt", value=0.4, weight=1.0),
            EntryRule(indicator="macd_hist", condition="gt", value=0.0, weight=1.0),
        ],
        exit_rules=[
            ExitRule(indicator="atr_pct", condition="gt", value=3.0, exit_type="trailing"),
            ExitRule(indicator="bb_position", condition="lt", value=0.2, exit_type="close"),
        ],
        sizing=SizingRule(base_pct=0.01, scale_with="atr", max_pct=0.04),
        min_score_pct=0.6,
        tags=["volatility", "compression", "breakout-anticipation"],
        created_at=now,
    ))

    # -----------------------------------------------------------------
    # 15. Regime Transition Catcher — TRANSITIONING, both
    # -----------------------------------------------------------------
    strategies.append(StrategySpec(
        id=StrategySpec.new_id(),
        name="Regime Transition Catcher",
        description="Catch early trend formation during regime transitions via supertrend flip + MACD cross.",
        regime_targets=["TRANSITIONING"],
        direction="both",
        source="builtin",
        entry_rules=[
            EntryRule(indicator="supertrend", condition="cross_above", value=0.0, weight=1.5),
            EntryRule(indicator="macd_hist", condition="cross_above", value=0.0, weight=1.5),
            EntryRule(indicator="adx", condition="gt", value=15.0, weight=0.5),
        ],
        exit_rules=[
            ExitRule(indicator="supertrend", condition="lt", value=0.0, exit_type="close"),
            ExitRule(indicator="macd_hist", condition="lt", value=0.0, exit_type="trailing"),
        ],
        sizing=SizingRule(base_pct=0.008, scale_with="confidence", max_pct=0.03),
        min_score_pct=0.6,
        tags=["transitioning", "early-trend", "regime-change"],
        created_at=now,
    ))

    return strategies
