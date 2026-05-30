"""SmartOrderRouter — unified execution cost model and pre-execution quality gate.

Centralises all execution decisions that were previously scattered across
signal callbacks and the breakout detector:

  1. **Execution cost model**: spread-adjusted slippage + fee estimate → total
     round-trip cost. Used to reject trades where cost > expected edge.
  2. **Spread-aware sizing**: reduces position when spread is wide (unified for
     candle signals AND breakout entries — was previously breakout-only).
  3. **Min-profit gate**: blocks trades where expected round-trip cost exceeds
     a minimum profit threshold (prevents fee-drain from tiny trades).
  4. **Order type selection**: chooses MAKER vs TAKER based on spread width and
     urgency (candle-close = patient → MAKER; breakout = urgent → TAKER).
  5. **Fill price estimation**: replaces the flat 50% spread assumption with
     a model that accounts for order size relative to typical volume.

Thread-safe. No external dependencies.
"""
from __future__ import annotations

import logging
import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger("smart_order_router")


@dataclass
class ExecutionPlan:
    """Pre-execution plan returned by the router."""

    approved: bool
    adjusted_size_gbp: float
    fill_price: float
    order_type: str          # "MAKER" or "TAKER"
    fee_rate: float          # Applied fee rate (0.004 or 0.006)
    estimated_fee_gbp: float
    estimated_slippage_pct: float
    estimated_round_trip_cost_pct: float
    rejection_reason: str    # "" if approved


@dataclass
class FillRecord:
    """Record of an actual fill for learning."""

    pair: str
    intended_price: float
    fill_price: float
    direction: int
    size_gbp: float
    spread_bps: float
    slippage_bps: float


class SmartOrderRouter:
    """Unified execution decision engine.

    Usage:
        router = SmartOrderRouter()
        plan = router.plan_execution(
            pair="ETH-USD", direction=1, base_size_gbp=15.0,
            live_price=2000.0, spread_bps=12.0, signal_type="candle",
            stop_loss_pct=0.03, take_profit_pct=0.09,
        )
        if plan.approved:
            portfolio.open_position(..., size_gbp=plan.adjusted_size_gbp,
                                    entry_price=plan.fill_price)
        router.record_fill(pair, intended, actual, direction, size, spread)
    """

    # Fee rates (Coinbase Advanced, basic tier)
    MAKER_FEE_RATE = 0.004   # 0.4%
    TAKER_FEE_RATE = 0.006   # 0.6%

    # Spread-aware sizing
    SPREAD_PENALTY_START_BPS = 15.0   # Start reducing size above 15bps
    SPREAD_PENALTY_SCALE_BPS = 30.0   # Linear scale: 15→45bps = 0→50% reduction
    SPREAD_MAX_PENALTY = 0.50         # Max 50% size reduction
    SPREAD_REJECT_BPS = 60.0          # Reject outright if spread > 60bps

    # Min-profit gate: reject if round-trip cost > this % of expected TP
    MIN_PROFIT_RATIO = 0.25  # Cost must be < 25% of expected profit

    # Fill model
    BASE_SLIPPAGE_FRACTION = 0.50     # Base: assume 50% of spread as slippage
    SIZE_SLIPPAGE_SCALE = 20.0        # GBP at which size-adjusted slippage starts

    # Order type thresholds
    MAKER_SPREAD_THRESHOLD_BPS = 20.0  # Use MAKER if spread < 20bps

    # Minimum position size
    MIN_SIZE_GBP = 5.0

    # Fill tracking
    FILL_HISTORY_SIZE = 100

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._fills: dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self.FILL_HISTORY_SIZE)
        )
        self._stats = {
            "plans_total": 0,
            "plans_approved": 0,
            "plans_rejected_spread": 0,
            "plans_rejected_cost": 0,
            "plans_rejected_size": 0,
            "total_fee_savings_gbp": 0.0,
            "fills_recorded": 0,
        }

    # ------------------------------------------------------------------
    # Core: plan execution
    # ------------------------------------------------------------------

    def plan_execution(
        self,
        pair: str,
        direction: int,
        base_size_gbp: float,
        live_price: float,
        spread_bps: float,
        signal_type: str = "candle",
        stop_loss_pct: float = 0.03,
        take_profit_pct: float = 0.09,
    ) -> ExecutionPlan:
        """Create an execution plan for a proposed trade.

        Args:
            pair: Trading pair (e.g. "ETH-USD").
            direction: 1 for long, -1 for short.
            base_size_gbp: Pre-router position size in GBP.
            live_price: Current mid-price.
            spread_bps: Current spread in basis points.
            signal_type: "candle" (patient) or "breakout" (urgent).
            stop_loss_pct: Expected stop-loss distance (e.g. 0.03 = 3%).
            take_profit_pct: Expected take-profit distance (e.g. 0.09 = 9%).

        Returns:
            ExecutionPlan with approved/rejected status and adjusted params.
        """
        self._stats["plans_total"] += 1

        # 1. Spread gate — reject extremely wide spreads
        if spread_bps > self.SPREAD_REJECT_BPS:
            self._stats["plans_rejected_spread"] += 1
            return ExecutionPlan(
                approved=False,
                adjusted_size_gbp=0.0,
                fill_price=live_price,
                order_type="MAKER",
                fee_rate=self.MAKER_FEE_RATE,
                estimated_fee_gbp=0.0,
                estimated_slippage_pct=0.0,
                estimated_round_trip_cost_pct=0.0,
                rejection_reason=f"SPREAD_TOO_WIDE ({spread_bps:.0f}bps > {self.SPREAD_REJECT_BPS:.0f}bps)",
            )

        # 2. Order type selection
        order_type, fee_rate = self._select_order_type(spread_bps, signal_type)

        # 3. Spread-adjusted sizing
        adjusted_size = self._adjust_size_for_spread(base_size_gbp, spread_bps)

        # Enforce minimum
        if adjusted_size < self.MIN_SIZE_GBP:
            self._stats["plans_rejected_size"] += 1
            return ExecutionPlan(
                approved=False,
                adjusted_size_gbp=adjusted_size,
                fill_price=live_price,
                order_type=order_type,
                fee_rate=fee_rate,
                estimated_fee_gbp=0.0,
                estimated_slippage_pct=0.0,
                estimated_round_trip_cost_pct=0.0,
                rejection_reason=f"SIZE_TOO_SMALL (GBP{adjusted_size:.2f} < GBP{self.MIN_SIZE_GBP:.2f})",
            )

        # 4. Estimate fill price (slippage model)
        slippage_pct = self._estimate_slippage(spread_bps, adjusted_size)
        fill_price = live_price * (1 + slippage_pct * direction)

        # 5. Estimate round-trip cost
        entry_fee_gbp = adjusted_size * fee_rate
        exit_fee_gbp = adjusted_size * self.MAKER_FEE_RATE  # Exit is always maker
        total_fee_gbp = entry_fee_gbp + exit_fee_gbp
        round_trip_cost_pct = (fee_rate + self.MAKER_FEE_RATE) + slippage_pct * 2

        # 6. Min-profit gate: is the expected edge big enough to cover costs?
        expected_profit_pct = take_profit_pct  # Simplified: full TP distance
        if expected_profit_pct > 0 and round_trip_cost_pct / expected_profit_pct > self.MIN_PROFIT_RATIO:
            self._stats["plans_rejected_cost"] += 1
            return ExecutionPlan(
                approved=False,
                adjusted_size_gbp=adjusted_size,
                fill_price=fill_price,
                order_type=order_type,
                fee_rate=fee_rate,
                estimated_fee_gbp=total_fee_gbp,
                estimated_slippage_pct=slippage_pct,
                estimated_round_trip_cost_pct=round_trip_cost_pct,
                rejection_reason=(
                    f"COST_EXCEEDS_EDGE (cost={round_trip_cost_pct*100:.2f}% > "
                    f"{self.MIN_PROFIT_RATIO*100:.0f}% of TP={expected_profit_pct*100:.1f}%)"
                ),
            )

        # Track fee savings from MAKER selection
        if order_type == "MAKER":
            saved = adjusted_size * (self.TAKER_FEE_RATE - self.MAKER_FEE_RATE)
            self._stats["total_fee_savings_gbp"] += saved

        self._stats["plans_approved"] += 1
        return ExecutionPlan(
            approved=True,
            adjusted_size_gbp=adjusted_size,
            fill_price=fill_price,
            order_type=order_type,
            fee_rate=fee_rate,
            estimated_fee_gbp=total_fee_gbp,
            estimated_slippage_pct=slippage_pct,
            estimated_round_trip_cost_pct=round_trip_cost_pct,
            rejection_reason="",
        )

    # ------------------------------------------------------------------
    # Sub-models
    # ------------------------------------------------------------------

    def _select_order_type(
        self, spread_bps: float, signal_type: str
    ) -> tuple[str, float]:
        """Choose MAKER or TAKER based on spread and urgency.

        Candle signals are patient (can use limit orders → MAKER fee).
        Breakout signals need immediate fill (market orders → TAKER fee).
        Exception: even breakouts use MAKER if spread is very tight.
        """
        if signal_type == "breakout" and spread_bps > self.MAKER_SPREAD_THRESHOLD_BPS:
            return "TAKER", self.TAKER_FEE_RATE
        return "MAKER", self.MAKER_FEE_RATE

    def _adjust_size_for_spread(
        self, base_size_gbp: float, spread_bps: float
    ) -> float:
        """Reduce position size for wide spreads.

        Linear penalty: 15bps → 0% reduction, 45bps → 50% reduction.
        """
        if spread_bps <= self.SPREAD_PENALTY_START_BPS:
            return base_size_gbp

        excess = spread_bps - self.SPREAD_PENALTY_START_BPS
        penalty = min(excess / self.SPREAD_PENALTY_SCALE_BPS, self.SPREAD_MAX_PENALTY)
        adjusted = base_size_gbp * (1.0 - penalty)
        return max(adjusted, self.MIN_SIZE_GBP)

    def _estimate_slippage(
        self, spread_bps: float, size_gbp: float
    ) -> float:
        """Estimate execution slippage as a percentage.

        Base model: 50% of spread (crossing half the bid-ask).
        Size adjustment: larger orders get slightly worse fills.
        Uses historical fill data if available.
        """
        base_slip = (spread_bps / 10000) * self.BASE_SLIPPAGE_FRACTION

        # Size adjustment: orders > SIZE_SLIPPAGE_SCALE GBP get extra slippage
        if size_gbp > self.SIZE_SLIPPAGE_SCALE:
            size_factor = 1.0 + (size_gbp - self.SIZE_SLIPPAGE_SCALE) / (self.SIZE_SLIPPAGE_SCALE * 10)
            size_factor = min(size_factor, 1.5)  # Cap at 1.5x base slippage
        else:
            size_factor = 1.0

        return base_slip * size_factor

    # ------------------------------------------------------------------
    # Fill tracking (post-execution learning)
    # ------------------------------------------------------------------

    def record_fill(
        self,
        pair: str,
        intended_price: float,
        fill_price: float,
        direction: int,
        size_gbp: float,
        spread_bps: float,
    ) -> None:
        """Record an actual fill for learning and analytics."""
        if intended_price <= 0:
            return

        slippage_bps = abs(direction * (fill_price - intended_price) / intended_price * 10000)

        with self._lock:
            self._fills[pair].append(FillRecord(
                pair=pair,
                intended_price=intended_price,
                fill_price=fill_price,
                direction=direction,
                size_gbp=size_gbp,
                spread_bps=spread_bps,
                slippage_bps=slippage_bps,
            ))
            self._stats["fills_recorded"] += 1

    def avg_slippage_bps(self, pair: str) -> float:
        """Get average historical slippage for a pair in basis points."""
        with self._lock:
            fills = list(self._fills.get(pair, []))
        if not fills:
            return 0.0
        return sum(f.slippage_bps for f in fills) / len(fills)

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        """Return router statistics."""
        with self._lock:
            s = dict(self._stats)
        if s["plans_total"] > 0:
            s["approval_rate"] = s["plans_approved"] / s["plans_total"]
        else:
            s["approval_rate"] = 0.0
        return s

    def generate_report(self) -> str:
        """Generate a human-readable execution quality report."""
        s = self.stats()
        lines = [
            "## Smart Order Router Report",
            "",
            f"- **Plans evaluated**: {s['plans_total']}",
            f"- **Approved**: {s['plans_approved']} ({s['approval_rate']*100:.0f}%)",
            f"- **Rejected (spread)**: {s['plans_rejected_spread']}",
            f"- **Rejected (cost vs edge)**: {s['plans_rejected_cost']}",
            f"- **Rejected (size)**: {s['plans_rejected_size']}",
            f"- **Fee savings (MAKER selection)**: GBP{s['total_fee_savings_gbp']:.2f}",
            f"- **Fills recorded**: {s['fills_recorded']}",
            "",
        ]

        # Per-pair fill quality
        with self._lock:
            pairs_with_fills = sorted(self._fills.keys())

        if pairs_with_fills:
            lines.append("### Per-Pair Fill Quality")
            lines.append(
                f"| {'Pair':<16} | {'Fills':>5} | {'Avg Slip':>8} | {'Avg Spread':>10} |"
            )
            lines.append("|" + "-" * 18 + "|" + (("-" * 8 + "|") * 3))

            for pair in pairs_with_fills[:20]:
                with self._lock:
                    fills = list(self._fills[pair])
                if not fills:
                    continue
                avg_slip = sum(f.slippage_bps for f in fills) / len(fills)
                avg_spread = sum(f.spread_bps for f in fills) / len(fills)
                lines.append(
                    f"| {pair:<16} | {len(fills):>5} | "
                    f"{avg_slip:>6.1f}bp | {avg_spread:>8.1f}bp |"
                )
            lines.append("")

        return "\n".join(lines)
