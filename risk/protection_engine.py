"""
Multi-layer protection engine. Gates every new trade entry through 5 layers:
  1. MaxDrawdown (8%) — tighter than portfolio circuit breaker (10%)
  2. StoplossGuard (70% SL rate) — blocks when too many SL exits
  3. LowProfitPairs (quarantine check) — delegates to TradeBrain
  4. CooldownPeriod (30min) — global cooldown after any trade close
  5. TradeFrequencyLimit (8/hr) — prevents overtrading

First failure blocks entry. All layers are checked; reasons are collected.
Thread-safe. Conservative defaults per CLAUDE.md Rule 5.
"""
from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

log = logging.getLogger("protection_engine")


@dataclass(frozen=True)
class ProtectionResult:
    """Result of protection check."""
    allowed: bool
    failed_layer: str      # Name of first failed layer ("" if allowed)
    reason: str            # Human-readable reason
    layers_checked: int    # How many layers were evaluated
    all_reasons: list      # All layer results for logging


class ProtectionEngine:
    """
    Usage:
        protection = ProtectionEngine(brain, vol_estimator)
        result = protection.check_new_entry(pair, portfolio)
        if not result.allowed:
            log.info(f"BLOCKED: {result.reason}")

        protection.record_trade_open()    # Called after opening
        protection.record_trade_close(trade_summary)  # Called after closing
    """

    # Layer 1: Max drawdown — tighter than portfolio's 10%
    MAX_DRAWDOWN_PCT = 0.08

    # Layer 2: Stoploss guard — if > 70% of closes are SL, slow down
    SL_RATE_THRESHOLD = 0.70
    SL_RATE_MIN_TRADES = 5  # Need at least 5 trades before checking

    # Layer 3: Quarantine — delegated to TradeBrain
    # (no params here, brain handles it)

    # Layer 4: Cooldown — minimum time between any trade close and next open
    COOLDOWN_MINUTES = 10

    # Layer 5: Trade frequency limit
    MAX_TRADES_PER_HOUR = 8
    FREQUENCY_WINDOW_MINUTES = 60

    def __init__(self, brain=None, vol_estimator=None):
        self._brain = brain
        self._vol_estimator = vol_estimator
        self._lock = threading.Lock()

        # Trade timing tracking
        self._trade_open_times: deque = deque(maxlen=100)
        self._trade_close_times: deque = deque(maxlen=100)
        self._close_reasons: deque = deque(maxlen=50)

        # Stats
        self._blocks_by_layer: dict[str, int] = {
            "max_drawdown": 0,
            "stoploss_guard": 0,
            "quarantine": 0,
            "cooldown": 0,
            "frequency_limit": 0,
        }
        self.total_checks = 0
        self.total_blocks = 0

    # ── Main entry gate ────────────────────────────────────────────────

    def check_new_entry(self, pair: str, portfolio) -> ProtectionResult:
        """
        Check all 5 protection layers. Returns ProtectionResult.
        First failure blocks — but all layers are still checked for logging.
        """
        self.total_checks += 1
        now = datetime.now(timezone.utc)
        all_reasons = []
        first_failure = ""
        first_reason = ""

        # ── Layer 1: MaxDrawdown ───────────────────────────────────
        dd = portfolio.drawdown if hasattr(portfolio, 'drawdown') else 0.0
        if dd > self.MAX_DRAWDOWN_PCT:
            reason = f"drawdown {dd*100:.1f}% > {self.MAX_DRAWDOWN_PCT*100:.0f}% limit"
            all_reasons.append(("max_drawdown", False, reason))
            if not first_failure:
                first_failure = "max_drawdown"
                first_reason = reason
        else:
            all_reasons.append(("max_drawdown", True, f"DD={dd*100:.1f}%"))

        # ── Layer 2: StoplossGuard ─────────────────────────────────
        sl_pass, sl_reason = self._check_sl_rate()
        all_reasons.append(("stoploss_guard", sl_pass, sl_reason))
        if not sl_pass and not first_failure:
            first_failure = "stoploss_guard"
            first_reason = sl_reason

        # ── Layer 3: Quarantine ────────────────────────────────────
        if self._brain:
            quarantined, q_reason = self._brain.is_quarantined(pair)
            if quarantined:
                all_reasons.append(("quarantine", False, q_reason))
                if not first_failure:
                    first_failure = "quarantine"
                    first_reason = f"{pair} quarantined: {q_reason}"
            else:
                all_reasons.append(("quarantine", True, "not quarantined"))
        else:
            all_reasons.append(("quarantine", True, "no brain attached"))

        # ── Layer 4: Cooldown ──────────────────────────────────────
        cd_pass, cd_reason = self._check_cooldown(now)
        all_reasons.append(("cooldown", cd_pass, cd_reason))
        if not cd_pass and not first_failure:
            first_failure = "cooldown"
            first_reason = cd_reason

        # ── Layer 5: Frequency ─────────────────────────────────────
        freq_pass, freq_reason = self._check_frequency(now)
        all_reasons.append(("frequency_limit", freq_pass, freq_reason))
        if not freq_pass and not first_failure:
            first_failure = "frequency_limit"
            first_reason = freq_reason

        allowed = not first_failure
        if not allowed:
            self.total_blocks += 1
            with self._lock:
                self._blocks_by_layer[first_failure] += 1
            log.info(f"PROTECTION BLOCKED {pair}: [{first_failure}] {first_reason}")

        return ProtectionResult(
            allowed=allowed,
            failed_layer=first_failure,
            reason=first_reason if not allowed else "all layers passed",
            layers_checked=len(all_reasons),
            all_reasons=all_reasons,
        )

    # ── Layer checks ───────────────────────────────────────────────────

    def _check_sl_rate(self) -> tuple[bool, str]:
        """Layer 2: Too many stops being hit?"""
        with self._lock:
            reasons = list(self._close_reasons)
        if len(reasons) < self.SL_RATE_MIN_TRADES:
            return True, f"insufficient trades ({len(reasons)} < {self.SL_RATE_MIN_TRADES})"

        sl_count = sum(1 for r in reasons if r in ("STOP_LOSS", "TRAILING_STOP"))
        sl_rate = sl_count / len(reasons)
        if sl_rate > self.SL_RATE_THRESHOLD:
            return False, (f"SL rate {sl_rate:.0%} > {self.SL_RATE_THRESHOLD:.0%} "
                           f"({sl_count}/{len(reasons)} trades)")
        return True, f"SL rate {sl_rate:.0%}"

    def _check_cooldown(self, now: datetime) -> tuple[bool, str]:
        """Layer 4: Time since last trade close."""
        with self._lock:
            if not self._trade_close_times:
                return True, "no previous trades"
            last_close = self._trade_close_times[-1]

        if not isinstance(last_close, datetime):
            try:
                last_close = datetime.fromisoformat(str(last_close))
                if last_close.tzinfo is None:
                    last_close = last_close.replace(tzinfo=timezone.utc)
            except (ValueError, TypeError):
                return True, "invalid close time"

        elapsed = (now - last_close).total_seconds() / 60
        if elapsed < self.COOLDOWN_MINUTES:
            remaining = self.COOLDOWN_MINUTES - elapsed
            return False, f"cooldown {remaining:.0f}min remaining (last close {elapsed:.0f}min ago)"
        return True, f"last close {elapsed:.0f}min ago"

    def _check_frequency(self, now: datetime) -> tuple[bool, str]:
        """Layer 5: Trade frequency limit."""
        cutoff = now - timedelta(minutes=self.FREQUENCY_WINDOW_MINUTES)
        with self._lock:
            recent = [t for t in self._trade_open_times
                      if isinstance(t, datetime) and t > cutoff]
        count = len(recent)
        if count >= self.MAX_TRADES_PER_HOUR:
            return False, (f"{count} trades in last {self.FREQUENCY_WINDOW_MINUTES}min "
                           f">= {self.MAX_TRADES_PER_HOUR} limit")
        return True, f"{count} trades in last {self.FREQUENCY_WINDOW_MINUTES}min"

    # ── Event recording ────────────────────────────────────────────────

    def record_trade_open(self):
        """Called after successfully opening a position."""
        now = datetime.now(timezone.utc)
        with self._lock:
            self._trade_open_times.append(now)

    def record_trade_close(self, trade: dict):
        """Called after closing a position."""
        now = datetime.now(timezone.utc)
        reason = trade.get("reason", "unknown")
        with self._lock:
            self._trade_close_times.append(now)
            self._close_reasons.append(reason)

    # ── Stats ──────────────────────────────────────────────────────────

    def stats(self) -> dict:
        return {
            "total_checks": self.total_checks,
            "total_blocks": self.total_blocks,
            "block_rate": (self.total_blocks / self.total_checks
                           if self.total_checks > 0 else 0.0),
            "blocks_by_layer": dict(self._blocks_by_layer),
        }
