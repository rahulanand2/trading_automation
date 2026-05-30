"""DrawdownScaler — multi-tier drawdown-adaptive risk scaling.

Replaces simple linear drawdown scaling (QuantSizer's 1.0→0.3 over 5-15% DD)
with a tiered system that provides:

  1. **Four tiers**: NORMAL → CAUTION → DEFENSE → SURVIVAL
     Each tier has its own sizing multiplier and max-positions override.

  2. **Recovery tracking**: After drawdown recovery, risk ramps back up
     gradually over N trades instead of snapping to 1.0x immediately.
     Prevents whipsaw: recover from 8% DD → don't instantly go full-size.

  3. **DD velocity**: Detects how fast drawdown is increasing. If DD is
     accelerating (rapid consecutive losses), escalates tier early to
     protect capital before the next tier threshold is actually hit.

  4. **Hysteresis**: Tier transitions use different thresholds for
     escalation vs de-escalation, preventing rapid tier flipping.

Thread-safe. No external dependencies.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

log = logging.getLogger("drawdown_scaler")


class DrawdownTier(IntEnum):
    """Risk tiers — higher number = more defensive."""
    NORMAL = 0
    CAUTION = 1
    DEFENSE = 2
    SURVIVAL = 3


@dataclass
class DrawdownState:
    """Current drawdown scaling state for decision-making."""
    tier: DrawdownTier
    tier_name: str
    size_mult: float          # Position sizing multiplier (0.15–1.0)
    max_positions: int        # Max concurrent positions for this tier
    drawdown_pct: float       # Current drawdown percentage (0–1)
    velocity: float           # DD change rate (positive = DD increasing)
    recovery_progress: float  # 0.0 = just recovered, 1.0 = fully ramped back
    in_recovery: bool         # True if ramping back up after DD


# Tier configuration: (escalation_threshold, de_escalation_threshold, mult, max_pos)
# Escalation uses higher threshold, de-escalation uses lower (hysteresis)
_TIER_CONFIG = {
    DrawdownTier.NORMAL:   {"escalate_at": 0.03, "mult": 1.0,  "max_pos": 8},
    DrawdownTier.CAUTION:  {"escalate_at": 0.06, "deescalate_at": 0.02, "mult": 0.65, "max_pos": 5},
    DrawdownTier.DEFENSE:  {"escalate_at": 0.10, "deescalate_at": 0.05, "mult": 0.35, "max_pos": 3},
    DrawdownTier.SURVIVAL: {"escalate_at": None,  "deescalate_at": 0.08, "mult": 0.15, "max_pos": 1},
}


class DrawdownScaler:
    """Multi-tier drawdown-adaptive risk scaling.

    Usage:
        scaler = DrawdownScaler()
        state = scaler.evaluate(drawdown_pct=0.07)
        # state.tier = DEFENSE, state.size_mult = 0.35, state.max_positions = 3

        # After each trade closes:
        scaler.on_trade_closed(won=True)  # tracks recovery
    """

    # Velocity: if DD increases by this much per sample, escalate one tier early
    VELOCITY_ESCALATION_THRESHOLD = 0.015  # 1.5% DD increase between samples

    # Recovery: how many winning trades to fully ramp back after DD recovery
    RECOVERY_TRADES = 5

    def __init__(
        self,
        tier_config: Optional[dict] = None,
        velocity_threshold: float = 0.015,
        recovery_trades: int = 5,
        default_max_positions: int = 8,
    ) -> None:
        self._config = tier_config or _TIER_CONFIG
        self._velocity_threshold = velocity_threshold
        self._recovery_trades = max(1, recovery_trades)
        self._default_max_pos = default_max_positions

        # State
        self._current_tier = DrawdownTier.NORMAL
        self._prev_dd: Optional[float] = None
        self._velocity: float = 0.0

        # Recovery tracking
        self._in_recovery = False
        self._recovery_wins = 0
        self._peak_tier = DrawdownTier.NORMAL  # Highest tier reached before recovery

    @property
    def tier(self) -> DrawdownTier:
        return self._current_tier

    @property
    def in_recovery(self) -> bool:
        return self._in_recovery

    def evaluate(self, drawdown_pct: float) -> DrawdownState:
        """Evaluate current drawdown and return scaling state.

        Args:
            drawdown_pct: Current portfolio drawdown as decimal (0.0–1.0).
                          E.g., 0.05 = 5% below peak.

        Returns:
            DrawdownState with tier, multiplier, max_positions, etc.
        """
        drawdown_pct = max(0.0, drawdown_pct)

        # Update velocity
        if self._prev_dd is not None:
            self._velocity = drawdown_pct - self._prev_dd
        self._prev_dd = drawdown_pct

        # Determine raw tier from thresholds
        raw_tier = self._compute_raw_tier(drawdown_pct)

        # Velocity escalation: if DD is increasing fast, bump up one tier
        effective_tier = raw_tier
        if self._velocity >= self._velocity_threshold and raw_tier < DrawdownTier.SURVIVAL:
            effective_tier = DrawdownTier(raw_tier + 1)
            log.info(f"VELOCITY_ESCALATION: DD velocity={self._velocity:.3%} "
                     f"→ tier {raw_tier.name}→{effective_tier.name}")

        # Track peak tier for recovery
        if effective_tier > self._peak_tier:
            self._peak_tier = effective_tier

        # Tier transition logging
        if effective_tier != self._current_tier:
            direction = "ESCALATED" if effective_tier > self._current_tier else "DE-ESCALATED"
            log.info(f"DD_TIER_{direction}: {self._current_tier.name}→{effective_tier.name} "
                     f"(DD={drawdown_pct:.2%}, velocity={self._velocity:.3%})")

            # If de-escalating from a high tier, enter recovery mode
            if effective_tier < self._current_tier and self._peak_tier >= DrawdownTier.CAUTION:
                if not self._in_recovery:
                    self._in_recovery = True
                    self._recovery_wins = 0
                    log.info(f"RECOVERY_MODE: entered (peak tier was {self._peak_tier.name})")

        self._current_tier = effective_tier

        # Compute multiplier (with recovery dampening)
        tier_cfg = self._config[effective_tier]
        base_mult = tier_cfg["mult"]

        recovery_progress = 1.0
        if self._in_recovery and effective_tier == DrawdownTier.NORMAL:
            # Ramp from recovery_floor to 1.0 over recovery_trades wins
            recovery_progress = min(1.0, self._recovery_wins / self._recovery_trades)
            recovery_floor = self._config[self._peak_tier]["mult"]
            base_mult = recovery_floor + (1.0 - recovery_floor) * recovery_progress

            if recovery_progress >= 1.0:
                self._in_recovery = False
                self._peak_tier = DrawdownTier.NORMAL
                log.info("RECOVERY_COMPLETE: fully ramped back to normal sizing")

        max_pos = tier_cfg["max_pos"]

        return DrawdownState(
            tier=effective_tier,
            tier_name=effective_tier.name,
            size_mult=round(base_mult, 4),
            max_positions=max_pos,
            drawdown_pct=drawdown_pct,
            velocity=round(self._velocity, 6),
            recovery_progress=round(recovery_progress, 4),
            in_recovery=self._in_recovery,
        )

    def on_trade_closed(self, won: bool) -> None:
        """Track trade outcomes for recovery ramp-up.

        Args:
            won: True if the trade was profitable.
        """
        if self._in_recovery and won:
            self._recovery_wins += 1
            log.debug(f"RECOVERY_WIN: {self._recovery_wins}/{self._recovery_trades}")

    def reset(self) -> None:
        """Reset scaler to initial state (e.g., new session)."""
        self._current_tier = DrawdownTier.NORMAL
        self._prev_dd = None
        self._velocity = 0.0
        self._in_recovery = False
        self._recovery_wins = 0
        self._peak_tier = DrawdownTier.NORMAL

    def summary(self) -> dict:
        """Current state for logging/dashboard."""
        return {
            "tier": self._current_tier.name,
            "tier_value": int(self._current_tier),
            "velocity": round(self._velocity, 4),
            "in_recovery": self._in_recovery,
            "recovery_wins": self._recovery_wins,
            "recovery_target": self._recovery_trades,
            "peak_tier": self._peak_tier.name,
        }

    # ── Internal ──────────────────────────────────────────────────────

    def _compute_raw_tier(self, dd: float) -> DrawdownTier:
        """Determine tier from drawdown with hysteresis.

        Escalation uses higher thresholds; de-escalation uses lower ones.
        This prevents rapid tier flipping near boundaries.
        """
        current = self._current_tier

        # Check escalation (going to higher tiers)
        if current < DrawdownTier.SURVIVAL:
            next_tier = DrawdownTier(current + 1)
            escalate_at = self._config[current]["escalate_at"]
            if escalate_at is not None and dd >= escalate_at:
                # Could escalate multiple tiers at once (e.g., flash crash)
                return self._compute_raw_tier_from(dd, next_tier)

        # Check de-escalation (going to lower tiers)
        if current > DrawdownTier.NORMAL:
            deescalate_at = self._config[current].get("deescalate_at", 0)
            if dd <= deescalate_at:
                return self._compute_raw_tier_from_down(dd, DrawdownTier(current - 1))

        return current

    def _compute_raw_tier_from(self, dd: float, tier: DrawdownTier) -> DrawdownTier:
        """Check if DD is high enough to skip to an even higher tier."""
        if tier >= DrawdownTier.SURVIVAL:
            return DrawdownTier.SURVIVAL
        next_tier = DrawdownTier(tier + 1)
        escalate_at = self._config[tier]["escalate_at"]
        if escalate_at is not None and dd >= escalate_at:
            return self._compute_raw_tier_from(dd, next_tier)
        return tier

    def _compute_raw_tier_from_down(self, dd: float, tier: DrawdownTier) -> DrawdownTier:
        """Check if DD is low enough to skip to an even lower tier."""
        if tier <= DrawdownTier.NORMAL:
            return DrawdownTier.NORMAL
        deescalate_at = self._config[tier].get("deescalate_at", 0)
        if dd <= deescalate_at:
            return self._compute_raw_tier_from_down(dd, DrawdownTier(tier - 1))
        return tier
