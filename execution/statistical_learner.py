"""
Statistical learner — rigorous trade outcome learning with:
  1. Time-decayed weighting (48h half-life — recent trades matter more)
  2. Wilson score confidence intervals (not raw win rate)
  3. Minimum 10 samples before any adjustment
  4. Regime-partitioned learning (bull/bear/chop have different optima)
  5. Event ledger integration for persistence

Produces LearningSignal with sizing multiplier and confidence bounds.
Thread-safe. Loads/saves state via EventLedger.
"""
from __future__ import annotations

import logging
import math
import threading
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

log = logging.getLogger("statistical_learner")


@dataclass(frozen=True)
class LearningSignal:
    """Output of the statistical learner for a pair+regime."""
    pair: str
    regime: str
    sample_count: int
    weighted_wins: float
    weighted_total: float
    raw_win_rate: float      # Simple win/total (for reference)
    wilson_lower: float      # Lower bound of 95% Wilson CI
    wilson_upper: float      # Upper bound of 95% Wilson CI
    ev_per_trade: float      # Expected value per trade (GBP)
    sizing_multiplier: float # 0.5 to 1.5 (for position sizing)
    sufficient_data: bool    # True if >= MIN_SAMPLES


# Z-score for 95% confidence interval
Z_95 = 1.96


def wilson_score_interval(wins: float, total: float, z: float = Z_95) -> tuple[float, float]:
    """
    Wilson score confidence interval for a proportion.
    More robust than raw win rate, especially with small samples.
    Returns (lower_bound, upper_bound) of the true win rate.
    """
    if total <= 0:
        return 0.0, 0.0
    p = wins / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    spread = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return max(0.0, centre - spread), min(1.0, centre + spread)


class StatisticalLearner:
    """
    Usage:
        learner = StatisticalLearner(ledger=ledger)
        learner.load_from_ledger()         # Restore from previous session
        learner.record_outcome(trade_dict)  # After each trade close
        signal = learner.get_learning_signal("ETH-USD", "BULL_TREND")
        mult = signal.sizing_multiplier     # 0.5 – 1.5
        learner.save_state()                # Persist to ledger
    """

    HALF_LIFE_HOURS = 48.0     # Weight halves every 48h
    MIN_SAMPLES = 10           # No adjustments before this many trades
    NEUTRAL_MULTIPLIER = 1.0   # Default sizing when insufficient data
    MIN_MULTIPLIER = 0.5       # Floor for position sizing
    MAX_MULTIPLIER = 1.5       # Ceiling for position sizing

    def __init__(self, ledger=None):
        self._ledger = ledger
        self._lock = threading.Lock()

        # Trades stored per (pair, regime)
        # Each entry: {"pnl": float, "is_win": bool, "ts": str (ISO8601)}
        self._outcomes: dict[tuple[str, str], list[dict]] = defaultdict(list)

    # ── Record outcomes ────────────────────────────────────────────────

    def record_outcome(self, trade: dict):
        """
        Record a completed trade. Must have: pair, regime, pnl_gbp, closed_at.
        """
        pair = trade.get("pair", "unknown")
        regime = trade.get("regime", "unknown")
        pnl = trade.get("pnl_gbp", 0.0)
        closed_at = trade.get("closed_at", datetime.now(timezone.utc).isoformat())

        entry = {
            "pnl": pnl,
            "is_win": pnl > 0,
            "ts": closed_at,
        }

        with self._lock:
            self._outcomes[(pair, regime)].append(entry)

        if self._ledger:
            self._ledger.record("learner_outcome", pair=pair, data={
                "regime": regime, "pnl": pnl, "is_win": pnl > 0,
            })

    # ── Compute learning signal ────────────────────────────────────────

    def get_learning_signal(self, pair: str, regime: str) -> LearningSignal:
        """
        Compute time-decayed learning signal for a pair+regime.
        Returns conservative defaults if insufficient data.
        """
        with self._lock:
            outcomes = list(self._outcomes.get((pair, regime), []))

        now = datetime.now(timezone.utc)
        sample_count = len(outcomes)

        if sample_count == 0:
            return LearningSignal(
                pair=pair, regime=regime, sample_count=0,
                weighted_wins=0, weighted_total=0,
                raw_win_rate=0.5, wilson_lower=0.0, wilson_upper=1.0,
                ev_per_trade=0.0, sizing_multiplier=self.NEUTRAL_MULTIPLIER,
                sufficient_data=False,
            )

        # Compute time-decayed weights
        weighted_wins = 0.0
        weighted_total = 0.0
        weighted_pnl = 0.0
        total_weight = 0.0
        raw_wins = 0

        for outcome in outcomes:
            weight = self._time_weight(outcome["ts"], now)
            weighted_total += weight
            total_weight += weight
            weighted_pnl += outcome["pnl"] * weight
            if outcome["is_win"]:
                weighted_wins += weight
                raw_wins += 1

        raw_wr = raw_wins / sample_count if sample_count > 0 else 0.0
        sufficient = sample_count >= self.MIN_SAMPLES

        # Wilson score CI on time-weighted rates
        wilson_lower, wilson_upper = wilson_score_interval(
            weighted_wins, weighted_total
        )

        # EV per trade (time-weighted)
        ev = weighted_pnl / total_weight if total_weight > 0 else 0.0

        # Sizing multiplier: based on Wilson lower bound
        if not sufficient:
            multiplier = self.NEUTRAL_MULTIPLIER
        else:
            # Map wilson_lower (0.0–1.0) to multiplier range
            # WR=0.3 → 0.5x, WR=0.5 → 1.0x, WR=0.7 → 1.5x
            multiplier = 0.5 + wilson_lower * 2.0
            # Also penalise negative EV
            if ev < 0:
                multiplier *= 0.7
            multiplier = max(self.MIN_MULTIPLIER, min(self.MAX_MULTIPLIER, multiplier))

        return LearningSignal(
            pair=pair,
            regime=regime,
            sample_count=sample_count,
            weighted_wins=weighted_wins,
            weighted_total=weighted_total,
            raw_win_rate=raw_wr,
            wilson_lower=wilson_lower,
            wilson_upper=wilson_upper,
            ev_per_trade=ev,
            sizing_multiplier=multiplier,
            sufficient_data=sufficient,
        )

    def get_sizing_multiplier(self, pair: str, regime: str = "unknown") -> float:
        """Convenience: just get the sizing multiplier."""
        return self.get_learning_signal(pair, regime).sizing_multiplier

    # ── Time decay ─────────────────────────────────────────────────────

    def _time_weight(self, ts_str: str, now: datetime) -> float:
        """
        Exponential time decay. Weight = 0.5^(hours_ago / half_life).
        Recent trades get weight ~1.0, old trades decay toward 0.
        """
        try:
            ts = datetime.fromisoformat(ts_str)
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            return 0.5  # Unknown timestamp → half weight

        hours_ago = max(0, (now - ts).total_seconds() / 3600)
        return 0.5 ** (hours_ago / self.HALF_LIFE_HOURS)

    # ── Persistence via EventLedger ────────────────────────────────────

    def save_state(self):
        """Save current learning state to the event ledger."""
        if not self._ledger:
            log.warning("No ledger attached — cannot save state")
            return

        with self._lock:
            keys = list(self._outcomes.keys())

        for pair, regime in keys:
            signal = self.get_learning_signal(pair, regime)
            self._ledger.save_learning_state(
                pair=pair,
                regime=regime,
                wins=int(signal.weighted_wins),
                losses=int(signal.weighted_total - signal.weighted_wins),
                total_pnl=signal.ev_per_trade * signal.sample_count,
                wilson_lower=signal.wilson_lower,
                ev_per_trade=signal.ev_per_trade,
                extra_data={
                    "sample_count": signal.sample_count,
                    "wilson_upper": signal.wilson_upper,
                    "sizing_multiplier": signal.sizing_multiplier,
                    "raw_win_rate": signal.raw_win_rate,
                },
            )
        log.info(f"Learner state saved: {len(keys)} pair+regime combos")

    def load_from_ledger(self):
        """Restore learning state from ledger (for warm start)."""
        if not self._ledger:
            log.info("No ledger attached — starting fresh")
            return

        # Load trade_close events and rebuild outcomes
        events = self._ledger.query(event_type="learner_outcome", limit=5000)
        loaded = 0
        with self._lock:
            for evt in events:
                data = evt.get("data", {})
                if not isinstance(data, dict):
                    continue
                pair = evt.get("pair", "unknown")
                regime = data.get("regime", "unknown")
                pnl = data.get("pnl", 0.0)
                self._outcomes[(pair, regime)].append({
                    "pnl": pnl,
                    "is_win": data.get("is_win", pnl > 0),
                    "ts": evt.get("ts", ""),
                })
                loaded += 1

        log.info(f"Learner loaded {loaded} outcomes from ledger")

    # ── Summary ────────────────────────────────────────────────────────

    def summary(self) -> dict:
        """Summary of all learning state."""
        with self._lock:
            keys = list(self._outcomes.keys())

        result = {}
        for pair, regime in keys:
            signal = self.get_learning_signal(pair, regime)
            result[f"{pair}/{regime}"] = {
                "samples": signal.sample_count,
                "sufficient": signal.sufficient_data,
                "raw_wr": signal.raw_win_rate,
                "wilson_ci": f"[{signal.wilson_lower:.2f}, {signal.wilson_upper:.2f}]",
                "ev_per_trade": signal.ev_per_trade,
                "sizing_mult": signal.sizing_multiplier,
            }
        return result
