"""
Execution quality monitor.
Measures and improves trade execution quality:
  1. Spread-aware position sizing (wider spread → smaller size)
  2. Slippage measurement (intended vs fill price)
  3. Anomaly detection (feeds to kill switch)
  4. Dashboard metrics

Thread-safe. All parameters optional with conservative defaults.
"""
from __future__ import annotations

import logging
import math
import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

log = logging.getLogger("execution_quality")


@dataclass(frozen=True)
class ExecutionMetrics:
    """Execution quality metrics for a pair."""
    avg_slippage_bps: float      # Average slippage in basis points
    max_slippage_bps: float      # Worst slippage observed
    fill_count: int              # Number of fills tracked
    spread_adjusted_size: float  # Recommended size given current spread
    has_anomaly: bool            # True if recent slippage is anomalous
    anomaly_reason: str


class ExecutionQualityMonitor:
    """
    Usage:
        eq = ExecutionQualityMonitor(vol_estimator, kill_switch)
        size = eq.compute_position_size(pair, base_size, spread_bps)
        eq.record_entry(pair, intended_price, fill_price, direction)
        metrics = eq.get_metrics(pair)
    """

    # Spread penalty: reduce size when spread is wide
    SPREAD_PENALTY_THRESHOLD_BPS = 15.0   # Start penalising above 15bps
    SPREAD_MAX_PENALTY = 0.5              # Max 50% size reduction from spread
    SPREAD_PENALTY_SCALE = 30.0           # bps at which penalty is maxed

    # Slippage anomaly detection
    SLIPPAGE_WINDOW = 50                  # Track last 50 fills
    SLIPPAGE_ANOMALY_MULT = 3.0           # 3x average = anomaly
    SLIPPAGE_ANOMALY_MIN_BPS = 20.0       # Must be at least 20bps to trigger

    def __init__(self, vol_estimator=None, kill_switch=None):
        self._vol_estimator = vol_estimator
        self._kill_switch = kill_switch
        self._lock = threading.Lock()

        # Slippage tracking per pair
        self._slippages: dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self.SLIPPAGE_WINDOW)
        )

        # Fill tracking
        self._fill_count: dict[str, int] = defaultdict(int)

        # Anomaly state
        self._anomaly_count = 0

    # ── Spread-aware position sizing ───────────────────────────────────

    def compute_position_size(self, pair: str, base_size_gbp: float,
                              spread_bps: float) -> float:
        """
        Adjust position size based on current spread.
        Wider spread → smaller size (more execution cost = less edge).
        Returns adjusted size in GBP.
        """
        if spread_bps <= self.SPREAD_PENALTY_THRESHOLD_BPS:
            return base_size_gbp

        # Linear penalty from threshold to max
        excess = spread_bps - self.SPREAD_PENALTY_THRESHOLD_BPS
        penalty_factor = min(excess / self.SPREAD_PENALTY_SCALE, self.SPREAD_MAX_PENALTY)
        adjusted = base_size_gbp * (1.0 - penalty_factor)

        if adjusted < base_size_gbp:
            log.debug(f"Spread penalty {pair}: {base_size_gbp:.2f} -> {adjusted:.2f} "
                      f"(spread={spread_bps:.1f}bps, penalty={penalty_factor:.0%})")

        return max(adjusted, 5.0)  # Minimum trade size

    # ── Slippage tracking ──────────────────────────────────────────────

    def record_entry(self, pair: str, intended_price: float,
                     fill_price: float, direction: int):
        """
        Record an entry fill to track slippage.
        Slippage = (fill_price - intended_price) / intended_price × direction × 10000 (bps).
        Positive slippage = we paid more than intended (bad).
        """
        if intended_price <= 0:
            return

        slippage_bps = direction * (fill_price - intended_price) / intended_price * 10000
        slippage_bps = abs(slippage_bps)  # Always positive (cost to us)

        with self._lock:
            self._slippages[pair].append(slippage_bps)
            self._fill_count[pair] += 1

        # Check for anomaly
        self._check_anomaly(pair, slippage_bps)

    def _check_anomaly(self, pair: str, latest_bps: float):
        """Flag anomalous slippage (could indicate market stress)."""
        with self._lock:
            slippages = list(self._slippages[pair])

        if len(slippages) < 5:
            return

        avg = sum(slippages) / len(slippages)
        if (latest_bps > avg * self.SLIPPAGE_ANOMALY_MULT and
                latest_bps > self.SLIPPAGE_ANOMALY_MIN_BPS):
            self._anomaly_count += 1
            log.warning(
                f"SLIPPAGE ANOMALY {pair}: {latest_bps:.1f}bps "
                f"(avg={avg:.1f}bps, {latest_bps/avg:.1f}x)"
            )
            if self._kill_switch:
                self._kill_switch.report_slippage_anomaly(
                    pair, latest_bps, avg
                )

    # ── Metrics ────────────────────────────────────────────────────────

    def get_metrics(self, pair: str) -> ExecutionMetrics:
        """Get execution quality metrics for a pair."""
        with self._lock:
            slippages = list(self._slippages[pair])
            fills = self._fill_count[pair]

        if not slippages:
            return ExecutionMetrics(
                avg_slippage_bps=0.0,
                max_slippage_bps=0.0,
                fill_count=fills,
                spread_adjusted_size=0.0,
                has_anomaly=False,
                anomaly_reason="",
            )

        avg_slip = sum(slippages) / len(slippages)
        max_slip = max(slippages)
        latest = slippages[-1] if slippages else 0

        has_anomaly = (len(slippages) >= 5 and
                       latest > avg_slip * self.SLIPPAGE_ANOMALY_MULT and
                       latest > self.SLIPPAGE_ANOMALY_MIN_BPS)

        return ExecutionMetrics(
            avg_slippage_bps=avg_slip,
            max_slippage_bps=max_slip,
            fill_count=fills,
            spread_adjusted_size=0.0,  # Set by caller
            has_anomaly=has_anomaly,
            anomaly_reason=f"slippage {latest:.1f}bps > {avg_slip*self.SLIPPAGE_ANOMALY_MULT:.1f}bps threshold" if has_anomaly else "",
        )

    # ── Summary ────────────────────────────────────────────────────────

    def summary(self) -> dict:
        """Summary of all execution quality metrics."""
        with self._lock:
            pairs = list(self._fill_count.keys())
        result = {}
        for pair in pairs:
            m = self.get_metrics(pair)
            result[pair] = {
                "avg_slippage_bps": m.avg_slippage_bps,
                "max_slippage_bps": m.max_slippage_bps,
                "fill_count": m.fill_count,
                "has_anomaly": m.has_anomaly,
            }
        result["total_anomalies"] = self._anomaly_count
        return result
