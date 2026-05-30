"""
risk/enhanced_circuit_breaker.py — Multi-tier circuit breaker with state machine.

Extends patterns from existing kill_switch.py with additional circuit breakers
for multi-asset portfolio management. Imports and reuses KillSwitch concepts
but does NOT modify the original module.

State machine: NORMAL → WARNING → REDUCED → HALTED → CAPITAL_PRESERVATION

V2 module — extends existing risk/kill_switch.py patterns.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

log = logging.getLogger("enhanced_circuit_breaker")


class BreakerState(IntEnum):
    """Circuit breaker state levels (ascending severity)."""
    NORMAL = 0
    WARNING = 1
    REDUCED = 2
    HALTED = 3
    CAPITAL_PRESERVATION = 4


@dataclass
class BreakerStatus:
    """Current state of the enhanced circuit breaker."""
    state: BreakerState
    state_name: str
    reason: str = ""
    entered_at: float = 0.0
    cooldown_remaining_s: float = 0.0
    size_multiplier: float = 1.0
    prediction_halted: bool = False
    suspended_strategies: list = field(default_factory=list)
    recent_triggers: list = field(default_factory=list)


# ── Thresholds ────────────────────────────────────────────────────────
DAILY_LOSS_HALT_PCT = 0.02          # 2% daily loss → HALTED
WEEKLY_LOSS_REDUCE_PCT = 0.05       # 5% weekly loss → REDUCED (50% sizing)
SINGLE_TRADE_LOSS_PCT = 0.01        # 1% single trade loss → kill + log
DRAWDOWN_CLOSE_WEAK_PCT = 0.08      # 8% DD → close weakest 30%
DRAWDOWN_CAPITAL_PRESERVE_PCT = 0.12 # 12% DD → CAPITAL_PRESERVATION
HALT_COOLDOWN_S = 4 * 3600          # 4 hours auto-recovery from HALTED
STRATEGY_SUSPEND_S = 24 * 3600      # 24h suspension for failing strategies
CONSECUTIVE_LOSS_SUSPEND = 3        # 3 consecutive losses → suspend strategy


class EnhancedCircuitBreaker:
    """Multi-tier circuit breaker with state machine for portfolio protection.

    Usage:
        ecb = EnhancedCircuitBreaker(portfolio_value=10_000.0)
        state = ecb.check_circuit_breakers(portfolio_state)
        allowed = ecb.should_allow_trade(trade, state)
        ecb.record_trade_result(strategy="macd", pnl_pct=-0.015)
    """

    def __init__(
        self,
        portfolio_value: float = 10_000.0,
        daily_loss_halt_pct: float = DAILY_LOSS_HALT_PCT,
        weekly_loss_reduce_pct: float = WEEKLY_LOSS_REDUCE_PCT,
        single_trade_loss_pct: float = SINGLE_TRADE_LOSS_PCT,
        drawdown_close_weak_pct: float = DRAWDOWN_CLOSE_WEAK_PCT,
        drawdown_capital_preserve_pct: float = DRAWDOWN_CAPITAL_PRESERVE_PCT,
        halt_cooldown_s: float = HALT_COOLDOWN_S,
    ):
        self._portfolio_value = portfolio_value
        self._daily_loss_halt_pct = daily_loss_halt_pct
        self._weekly_loss_reduce_pct = weekly_loss_reduce_pct
        self._single_trade_loss_pct = single_trade_loss_pct
        self._drawdown_close_weak_pct = drawdown_close_weak_pct
        self._drawdown_capital_preserve_pct = drawdown_capital_preserve_pct
        self._halt_cooldown_s = halt_cooldown_s

        # State
        self._state = BreakerState.NORMAL
        self._state_entered_at = time.monotonic()
        self._state_reason = ""
        self._lock = threading.RLock()

        # Tracking
        self._prediction_halted = False
        self._strategy_losses: dict[str, deque] = defaultdict(lambda: deque(maxlen=20))
        self._suspended_strategies: dict[str, float] = {}  # strategy -> resume_at monotonic
        self._triggers: list[dict] = []  # Recent trigger log

    def update_portfolio_value(self, value: float) -> None:
        self._portfolio_value = value

    def check_circuit_breakers(self, portfolio_state: dict) -> str:
        """Evaluate all circuit breakers and transition state if needed.

        Args:
            portfolio_state: Dict with keys:
                - daily_pnl_pct: float (negative = loss)
                - weekly_pnl_pct: float
                - drawdown_pct: float (0.0 - 1.0)
                - prediction_budget_exhausted: bool (optional)

        Returns:
            Current state name as string.
        """
        daily_loss = abs(min(0, portfolio_state.get("daily_pnl_pct", 0)))
        weekly_loss = abs(min(0, portfolio_state.get("weekly_pnl_pct", 0)))
        drawdown = portfolio_state.get("drawdown_pct", 0)
        pred_exhausted = portfolio_state.get("prediction_budget_exhausted", False)

        with self._lock:
            # Check for auto-recovery from HALTED
            if self._state == BreakerState.HALTED:
                elapsed = time.monotonic() - self._state_entered_at
                if elapsed >= self._halt_cooldown_s:
                    self._transition(BreakerState.WARNING,
                                     f"AUTO_RECOVERY after {self._halt_cooldown_s/3600:.0f}h cooldown")

            # Prediction market halt (independent of main state)
            self._prediction_halted = pred_exhausted

            # Evaluate in severity order (highest first)

            # 12% DD → CAPITAL_PRESERVATION
            if drawdown >= self._drawdown_capital_preserve_pct:
                if self._state < BreakerState.CAPITAL_PRESERVATION:
                    self._transition(BreakerState.CAPITAL_PRESERVATION,
                                     f"DRAWDOWN {drawdown:.1%} >= {self._drawdown_capital_preserve_pct:.0%}")
                return self._state.name

            # 2% daily loss → HALTED (with 4h cooldown)
            if daily_loss >= self._daily_loss_halt_pct:
                if self._state < BreakerState.HALTED:
                    self._transition(BreakerState.HALTED,
                                     f"DAILY_LOSS {daily_loss:.1%} >= {self._daily_loss_halt_pct:.0%}")
                return self._state.name

            # 8% DD → close weakest 30% (REDUCED state)
            if drawdown >= self._drawdown_close_weak_pct:
                if self._state < BreakerState.REDUCED:
                    self._transition(BreakerState.REDUCED,
                                     f"DRAWDOWN {drawdown:.1%} >= {self._drawdown_close_weak_pct:.0%} — close weakest 30%")
                return self._state.name

            # 5% weekly loss → REDUCED (50% sizing)
            if weekly_loss >= self._weekly_loss_reduce_pct:
                if self._state < BreakerState.REDUCED:
                    self._transition(BreakerState.REDUCED,
                                     f"WEEKLY_LOSS {weekly_loss:.1%} >= {self._weekly_loss_reduce_pct:.0%}")
                return self._state.name

            # De-escalation: if conditions improved below WARNING thresholds
            if self._state >= BreakerState.REDUCED and drawdown < self._drawdown_close_weak_pct * 0.7:
                self._transition(BreakerState.WARNING, "CONDITIONS_IMPROVING")
            elif self._state >= BreakerState.WARNING and daily_loss < self._daily_loss_halt_pct * 0.5:
                if drawdown < self._drawdown_close_weak_pct * 0.5:
                    self._transition(BreakerState.NORMAL, "CONDITIONS_NORMAL")

        return self._state.name

    def should_allow_trade(self, trade: dict, current_state: Optional[str] = None) -> bool:
        """Check if a specific trade should be allowed given current state.

        Args:
            trade: Dict with keys: asset_class, strategy, size_usd.
            current_state: Override state (uses internal if None).

        Returns:
            True if trade is allowed.
        """
        state = BreakerState[current_state] if current_state else self._state

        # CAPITAL_PRESERVATION: only exits allowed
        if state == BreakerState.CAPITAL_PRESERVATION:
            return False

        # HALTED: no new positions
        if state == BreakerState.HALTED:
            return False

        # Prediction market halt (independent)
        if trade.get("asset_class") == "prediction" and self._prediction_halted:
            return False

        # Strategy suspension check
        strategy = trade.get("strategy", "")
        if strategy and self._is_strategy_suspended(strategy):
            return False

        return True

    def get_size_multiplier(self) -> float:
        """Get position size multiplier for current state."""
        with self._lock:
            if self._state == BreakerState.CAPITAL_PRESERVATION:
                return 0.0
            elif self._state == BreakerState.HALTED:
                return 0.0
            elif self._state == BreakerState.REDUCED:
                return 0.50
            elif self._state == BreakerState.WARNING:
                return 0.75
            else:
                return 1.0

    def record_trade_result(
        self,
        strategy: str,
        pnl_pct: float,
        trade_id: str = "",
    ) -> Optional[str]:
        """Record a trade result. Checks single-trade loss and strategy suspension.

        Args:
            strategy: Strategy name.
            pnl_pct: Trade P&L as decimal (negative = loss).
            trade_id: Optional trade ID for logging.

        Returns:
            Action taken, if any: "KILL_TRADE", "SUSPEND_STRATEGY", or None.
        """
        action = None

        # Single trade loss > 1% → flag for post-mortem
        if pnl_pct < -self._single_trade_loss_pct:
            log.warning(
                f"LARGE_LOSS {trade_id} strategy={strategy} "
                f"pnl={pnl_pct:.2%} > {self._single_trade_loss_pct:.0%} threshold"
            )
            action = "KILL_TRADE"

        # Track consecutive losses per strategy
        is_loss = pnl_pct < 0
        with self._lock:
            self._strategy_losses[strategy].append(is_loss)

            # Check for N consecutive losses
            recent = list(self._strategy_losses[strategy])
            if len(recent) >= CONSECUTIVE_LOSS_SUSPEND:
                last_n = recent[-CONSECUTIVE_LOSS_SUSPEND:]
                if all(last_n):
                    self._suspend_strategy(strategy)
                    action = "SUSPEND_STRATEGY"

        return action

    def get_status(self) -> BreakerStatus:
        """Get current circuit breaker status."""
        with self._lock:
            cooldown = 0.0
            if self._state == BreakerState.HALTED:
                elapsed = time.monotonic() - self._state_entered_at
                cooldown = max(0, self._halt_cooldown_s - elapsed)

            # Clean expired suspensions
            now = time.monotonic()
            active_suspensions = [
                s for s, t in self._suspended_strategies.items() if t > now
            ]

            return BreakerStatus(
                state=self._state,
                state_name=self._state.name,
                reason=self._state_reason,
                entered_at=self._state_entered_at,
                cooldown_remaining_s=cooldown,
                size_multiplier=self.get_size_multiplier(),
                prediction_halted=self._prediction_halted,
                suspended_strategies=active_suspensions,
                recent_triggers=self._triggers[-10:],
            )

    # ── Internal helpers ──────────────────────────────────────────────

    def _transition(self, new_state: BreakerState, reason: str) -> None:
        """Transition to a new state (must hold lock)."""
        old = self._state
        self._state = new_state
        self._state_entered_at = time.monotonic()
        self._state_reason = reason
        self._triggers.append({
            "from": old.name, "to": new_state.name,
            "reason": reason, "ts": time.time(),
        })
        if len(self._triggers) > 100:
            self._triggers = self._triggers[-100:]
        log.warning(f"CIRCUIT_BREAKER {old.name} → {new_state.name}: {reason}")

    def _suspend_strategy(self, strategy: str) -> None:
        """Suspend a strategy for STRATEGY_SUSPEND_S seconds (must hold lock)."""
        resume_at = time.monotonic() + STRATEGY_SUSPEND_S
        self._suspended_strategies[strategy] = resume_at
        log.warning(
            f"STRATEGY_SUSPENDED {strategy} for {STRATEGY_SUSPEND_S/3600:.0f}h "
            f"({CONSECUTIVE_LOSS_SUSPEND} consecutive losses)"
        )

    def _is_strategy_suspended(self, strategy: str) -> bool:
        """Check if a strategy is currently suspended."""
        with self._lock:
            resume_at = self._suspended_strategies.get(strategy)
            if resume_at is None:
                return False
            if time.monotonic() >= resume_at:
                del self._suspended_strategies[strategy]
                return False
            return True
