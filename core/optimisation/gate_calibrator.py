"""GateCalibrator — auto-calibration of entry gate thresholds.

Tracks every gate decision (pass/reject) and the eventual trade outcome,
then computes effectiveness metrics and suggests threshold adjustments.

Key gates calibrated:
  - min_signal_strength (0.50)
  - min_score (60)
  - SPREAD_REJECT_BPS (60)
  - MIN_PROFIT_RATIO (0.25)

Design (conservative — CLAUDE.md Rule 5):
  - Only suggests adjustments when enough data exists (min 20 decisions)
  - Adjustments are small incremental steps, never large jumps
  - Hard bounds enforced — thresholds can never exceed safety limits
  - Suggestions are logged, not auto-applied by default
  - opt-in auto_apply mode for automated sessions

Thread-safe. SQLite-backed for cross-session learning.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("gate_calibrator")


@dataclass
class GateEffectiveness:
    """Effectiveness metrics for a single gate threshold."""
    gate_name: str
    current_threshold: float
    total_decisions: int
    total_passed: int
    total_rejected: int
    # Of trades that PASSED: how many were profitable?
    pass_win_rate: float         # Precision — are we letting good trades through?
    # Of trades that were REJECTED: how many would have been profitable?
    reject_would_win_rate: float  # Opportunity cost — are we blocking good trades?
    # Suggested threshold adjustment
    suggested_threshold: float
    adjustment_direction: str    # "tighten", "loosen", or "hold"
    confidence: str              # "low", "medium", "high"
    reason: str


# Hard bounds — thresholds can never go beyond these
_HARD_BOUNDS = {
    "min_signal_strength": (0.30, 0.80),  # Never below 30% or above 80%
    "min_score":           (30.0, 85.0),  # Never below 30 or above 85
    "spread_reject_bps":   (20.0, 100.0), # Never below 20bps or above 100bps
    "min_profit_ratio":    (0.10, 0.50),  # Never below 10% or above 50%
}

# Step sizes for threshold adjustments (small incremental changes)
_STEP_SIZES = {
    "min_signal_strength": 0.02,   # ±2% strength per calibration
    "min_score":           2.0,    # ±2 score points per calibration
    "spread_reject_bps":   5.0,    # ±5 bps per calibration
    "min_profit_ratio":    0.02,   # ±2% ratio per calibration
}

# Minimum decisions needed before making any suggestion
MIN_DECISIONS = 20


class GateCalibrator:
    """Tracks gate decisions and suggests threshold adjustments.

    Usage:
        cal = GateCalibrator("data/gate_calibrator.db")
        # On every signal evaluation:
        cal.record("min_signal_strength", value=0.45, threshold=0.50,
                    passed=False, pair="ETH-USD")
        # After a trade closes:
        cal.record_outcome(trade_id="abc", profitable=True)
        # At session end:
        results = cal.calibrate()
        for r in results:
            print(f"{r.gate_name}: {r.adjustment_direction} → {r.suggested_threshold}")
    """

    def __init__(
        self,
        db_path: str = "data/gate_calibrator.db",
        auto_apply: bool = False,
        min_decisions: int = MIN_DECISIONS,
    ) -> None:
        self._db_path = db_path
        self._auto_apply = auto_apply
        self._min_decisions = min_decisions
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    def _create_tables(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS gate_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                gate_name TEXT NOT NULL,
                value REAL NOT NULL,
                threshold REAL NOT NULL,
                passed INTEGER NOT NULL,
                pair TEXT,
                trade_id TEXT,
                profitable INTEGER DEFAULT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_gd_gate ON gate_decisions(gate_name);
            CREATE INDEX IF NOT EXISTS idx_gd_trade ON gate_decisions(trade_id);

            CREATE TABLE IF NOT EXISTS calibration_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                gate_name TEXT NOT NULL,
                old_threshold REAL NOT NULL,
                new_threshold REAL NOT NULL,
                direction TEXT NOT NULL,
                reason TEXT
            );
        """)
        self._conn.commit()

    def record(
        self,
        gate_name: str,
        value: float,
        threshold: float,
        passed: bool,
        pair: str = "",
        trade_id: str = "",
    ) -> None:
        """Record a gate decision.

        Args:
            gate_name: Name of the gate (e.g., "min_signal_strength").
            value: The actual value being checked (e.g., signal strength 0.45).
            threshold: The threshold it was checked against (e.g., 0.50).
            passed: Whether the value passed the gate.
            pair: Trading pair (for context).
            trade_id: ID of the resulting trade (if passed and trade opened).
        """
        with self._lock:
            self._conn.execute(
                "INSERT INTO gate_decisions (gate_name, value, threshold, passed, pair, trade_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (gate_name, value, threshold, int(passed), pair, trade_id),
            )
            self._conn.commit()

    def record_outcome(self, trade_id: str, profitable: bool) -> None:
        """Record the outcome of a trade for all gate decisions associated with it.

        Args:
            trade_id: The trade ID.
            profitable: Whether the trade was profitable.
        """
        if not trade_id:
            return
        with self._lock:
            self._conn.execute(
                "UPDATE gate_decisions SET profitable = ? WHERE trade_id = ?",
                (int(profitable), trade_id),
            )
            self._conn.commit()

    def record_rejected_outcome(
        self,
        gate_name: str,
        pair: str,
        would_have_been_profitable: bool,
    ) -> None:
        """Record counterfactual outcome for a rejected signal.

        Called when we can determine (via price movement) whether a rejected
        signal would have been profitable. Updates the most recent rejected
        decision for this gate+pair.
        """
        with self._lock:
            self._conn.execute(
                "UPDATE gate_decisions SET profitable = ? "
                "WHERE id = ("
                "  SELECT id FROM gate_decisions "
                "  WHERE gate_name = ? AND pair = ? AND passed = 0 "
                "  ORDER BY ts DESC LIMIT 1"
                ")",
                (int(would_have_been_profitable), gate_name, pair),
            )
            self._conn.commit()

    def calibrate(self) -> list[GateEffectiveness]:
        """Analyze all gate decisions and return effectiveness + suggestions.

        Returns:
            List of GateEffectiveness results, one per gate.
        """
        results = []
        with self._lock:
            gates = self._conn.execute(
                "SELECT DISTINCT gate_name FROM gate_decisions"
            ).fetchall()

        for (gate_name,) in gates:
            eff = self._analyze_gate(gate_name)
            if eff:
                results.append(eff)

        return results

    def get_suggested_thresholds(self) -> dict[str, float]:
        """Run calibration and return a dict of gate_name → suggested_threshold.

        Only includes gates where an adjustment is recommended.
        """
        results = self.calibrate()
        return {
            r.gate_name: r.suggested_threshold
            for r in results
            if r.adjustment_direction != "hold"
        }

    def generate_report(self) -> str:
        """Generate a markdown report of gate effectiveness."""
        results = self.calibrate()
        if not results:
            return "# Gate Calibration Report\n\nNo gate data collected yet.\n"

        lines = ["# Gate Calibration Report\n"]
        for r in results:
            lines.append(f"## {r.gate_name}")
            lines.append(f"- Current threshold: {r.current_threshold}")
            lines.append(f"- Decisions: {r.total_decisions} "
                         f"({r.total_passed} passed, {r.total_rejected} rejected)")
            lines.append(f"- Pass win rate: {r.pass_win_rate:.1%}")
            lines.append(f"- Reject would-win rate: {r.reject_would_win_rate:.1%}")
            lines.append(f"- Suggestion: **{r.adjustment_direction}** "
                         f"→ {r.suggested_threshold} ({r.confidence} confidence)")
            lines.append(f"- Reason: {r.reason}")
            lines.append("")

        return "\n".join(lines)

    def stats(self) -> dict:
        """Summary statistics for dashboard."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*), COUNT(DISTINCT gate_name) FROM gate_decisions"
            ).fetchone()
        return {
            "total_decisions": row[0],
            "gates_tracked": row[1],
        }

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    # ── Internal ──────────────────────────────────────────────────────

    def _analyze_gate(self, gate_name: str) -> Optional[GateEffectiveness]:
        """Compute effectiveness metrics and suggest adjustments for one gate."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT passed, profitable, value, threshold "
                "FROM gate_decisions WHERE gate_name = ?",
                (gate_name,),
            ).fetchall()

        if not rows:
            return None

        total = len(rows)
        passed_rows = [r for r in rows if r[0] == 1]
        rejected_rows = [r for r in rows if r[0] == 0]
        total_passed = len(passed_rows)
        total_rejected = len(rejected_rows)

        # Get current threshold (most recent)
        current_threshold = rows[-1][3]

        # Pass win rate: of trades that passed, what % were profitable?
        passed_with_outcome = [r for r in passed_rows if r[1] is not None]
        if passed_with_outcome:
            pass_wins = sum(1 for r in passed_with_outcome if r[1] == 1)
            pass_win_rate = pass_wins / len(passed_with_outcome)
        else:
            pass_win_rate = 0.0

        # Reject would-win rate: of rejected signals, what % would have been profitable?
        rejected_with_outcome = [r for r in rejected_rows if r[1] is not None]
        if rejected_with_outcome:
            reject_wins = sum(1 for r in rejected_with_outcome if r[1] == 1)
            reject_would_win_rate = reject_wins / len(rejected_with_outcome)
        else:
            reject_would_win_rate = 0.0

        # Determine confidence level
        if total < self._min_decisions:
            confidence = "low"
        elif total < self._min_decisions * 3:
            confidence = "medium"
        else:
            confidence = "high"

        # Compute suggestion
        suggested, direction, reason = self._suggest_adjustment(
            gate_name, current_threshold,
            pass_win_rate, reject_would_win_rate,
            total, len(passed_with_outcome), len(rejected_with_outcome),
        )

        return GateEffectiveness(
            gate_name=gate_name,
            current_threshold=current_threshold,
            total_decisions=total,
            total_passed=total_passed,
            total_rejected=total_rejected,
            pass_win_rate=pass_win_rate,
            reject_would_win_rate=reject_would_win_rate,
            suggested_threshold=suggested,
            adjustment_direction=direction,
            confidence=confidence,
            reason=reason,
        )

    def _suggest_adjustment(
        self,
        gate_name: str,
        current: float,
        pass_wr: float,
        reject_wwr: float,
        total: int,
        passed_with_outcome: int,
        rejected_with_outcome: int,
    ) -> tuple[float, str, str]:
        """Suggest a threshold adjustment based on effectiveness data.

        Returns:
            (suggested_threshold, direction, reason)
        """
        # Not enough data — hold
        if total < self._min_decisions:
            return current, "hold", f"insufficient data ({total}/{self._min_decisions})"

        step = _STEP_SIZES.get(gate_name, 0.01)
        bounds = _HARD_BOUNDS.get(gate_name, (0.0, 1.0))

        # Determine if this gate has "higher = stricter" or "higher = looser"
        # For signal_strength and min_score: higher threshold = stricter (more rejections)
        # For spread_reject_bps: higher threshold = looser (fewer rejections)
        # For min_profit_ratio: higher threshold = stricter (more rejections)
        higher_is_stricter = gate_name in ("min_signal_strength", "min_score", "min_profit_ratio")

        # Decision logic:
        # 1. If pass_wr is LOW (<40%) → gate is too LOOSE, letting bad trades through → TIGHTEN
        # 2. If reject_wwr is HIGH (>50%) → gate is too STRICT, blocking good trades → LOOSEN
        # 3. If both are reasonable → HOLD

        direction = "hold"
        reason = "gate performing well"
        suggested = current

        # Need outcomes to make decisions
        if passed_with_outcome < 5 and rejected_with_outcome < 5:
            return current, "hold", "insufficient outcome data"

        if passed_with_outcome >= 5 and pass_wr < 0.40:
            # Too many losing trades passing — tighten
            direction = "tighten"
            reason = f"pass WR={pass_wr:.0%} < 40% — too many losers passing"
            if higher_is_stricter:
                suggested = current + step
            else:
                suggested = current - step

        elif rejected_with_outcome >= 5 and reject_wwr > 0.50:
            # Too many winning trades being rejected — loosen
            direction = "loosen"
            reason = f"reject would-win={reject_wwr:.0%} > 50% — blocking good trades"
            if higher_is_stricter:
                suggested = current - step
            else:
                suggested = current + step

        elif passed_with_outcome >= 5 and pass_wr > 0.65 and rejected_with_outcome >= 5 and reject_wwr > 0.40:
            # Good pass rate but also rejecting some winners — slightly loosen
            direction = "loosen"
            reason = f"pass WR={pass_wr:.0%} strong, but reject WW={reject_wwr:.0%} — minor loosen"
            if higher_is_stricter:
                suggested = current - (step * 0.5)
            else:
                suggested = current + (step * 0.5)

        # Clamp to hard bounds
        suggested = max(bounds[0], min(bounds[1], suggested))

        # Round to avoid floating point noise
        if gate_name in ("min_score", "spread_reject_bps"):
            suggested = round(suggested, 1)
        else:
            suggested = round(suggested, 3)

        return suggested, direction, reason
