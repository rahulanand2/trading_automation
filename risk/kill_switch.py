"""
Kill switch — last line of defence.
5 independent triggers, any one fires the switch:
  1. Slippage anomaly (3x average across multiple fills)
  2. Connectivity degradation (feed score < threshold)
  3. Volatility shock (realised vol spikes vs pair baseline)
  4. Rapid loss (5% portfolio loss in 30 minutes)
  5. Manual file (touch data/KILL_SWITCH to halt immediately)

Paper mode (default):
  - Logs warnings but does NOT close positions or halt permanently
  - Auto-resets after 30 min pause — bot keeps running
  - Only manual kill file causes a real halt in paper mode

Live mode:
  - Closes all open positions, writes snapshot, halts permanently
  - Original production behaviour

Background thread monitors every 10 seconds.
Thread-safe.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

log = logging.getLogger("kill_switch")

KILL_FILE = "data/KILL_SWITCH"
SNAPSHOT_FILE = "data/kill_switch_snapshot.json"


@dataclass(frozen=True)
class KillTrigger:
    """Details of what triggered the kill switch."""
    trigger: str    # Which trigger fired
    reason: str     # Human-readable explanation
    ts: str         # ISO8601 timestamp


class KillSwitch:
    """
    Usage:
        ks = KillSwitch(portfolio, feed=None, vol_estimator=None,
                         ledger=None, paper_mode=True)
        ks._feed = feed  # Wire after feed creation
        ks.start()       # Begin background monitoring

        # In main loop:
        if ks.is_fired:
            break

        # Cleanup:
        ks.stop()
    """

    # Trigger thresholds
    SLIPPAGE_ANOMALY_COUNT = 3     # Need 3 anomalies before killing
    CONNECTIVITY_MIN_SCORE = 0.1   # Kill if below this
    VOL_SHOCK_BASELINE_MULT = 5.0  # Fire at 5x pair's OWN baseline vol
    RAPID_LOSS_PCT = 0.05          # 5% portfolio loss
    RAPID_LOSS_WINDOW_MIN = 30     # Within 30 minutes
    MONITOR_INTERVAL_S = 10        # Check every 10 seconds
    PAPER_PAUSE_SECONDS = 1800     # 30 min pause in paper mode

    def __init__(self, portfolio, feed=None, vol_estimator=None,
                 ledger=None, paper_mode: bool = True):
        self._portfolio = portfolio
        self._feed = feed
        self._vol_estimator = vol_estimator
        self._ledger = ledger
        self._paper_mode = paper_mode
        self._lock = threading.Lock()

        self._fired = False
        self._trigger: Optional[KillTrigger] = None
        self._stop_flag = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None

        # Paper mode event log (how many times triggers would have fired)
        self._paper_events: list[dict] = []

        # Slippage anomaly tracking
        self._slippage_anomalies: deque = deque(maxlen=20)

        # Portfolio value history for rapid loss detection
        self._value_history: deque = deque(maxlen=200)

    @property
    def is_fired(self) -> bool:
        return self._fired

    @property
    def trigger(self) -> Optional[KillTrigger]:
        return self._trigger

    # ── External anomaly reports ───────────────────────────────────────

    def report_slippage_anomaly(self, pair: str, slippage_bps: float,
                                avg_bps: float):
        """Called by ExecutionQualityMonitor when slippage is anomalous."""
        now = datetime.now(timezone.utc)
        with self._lock:
            self._slippage_anomalies.append({
                "pair": pair,
                "slippage_bps": slippage_bps,
                "avg_bps": avg_bps,
                "ts": now,
            })
            recent = [a for a in self._slippage_anomalies
                      if (now - a["ts"]).total_seconds() < 600]  # Last 10 min
        if len(recent) >= self.SLIPPAGE_ANOMALY_COUNT:
            self._fire("slippage_anomaly",
                       f"{len(recent)} slippage anomalies in 10min "
                       f"(latest: {pair} {slippage_bps:.1f}bps vs avg {avg_bps:.1f}bps)")

    # ── Background monitoring ──────────────────────────────────────────

    STARTUP_GRACE_S = 60  # Skip connectivity check for first 60s after start

    def start(self):
        """Start background monitoring thread."""
        self._started_at = time.time()
        self._stop_flag.clear()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop, daemon=True, name="kill_switch"
        )
        self._monitor_thread.start()
        log.info("Kill switch monitoring started (every 10s, 60s grace period)")

    def stop(self):
        """Stop background monitoring."""
        self._stop_flag.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=15)
        log.info("Kill switch monitoring stopped")

    def _monitor_loop(self):
        """Background loop checking all triggers."""
        while not self._stop_flag.is_set():
            try:
                if not self._fired:
                    self._check_all_triggers()
            except Exception as e:
                log.error(f"Kill switch monitor error: {e}")
            self._stop_flag.wait(timeout=self.MONITOR_INTERVAL_S)

    def _check_all_triggers(self):
        """Check all 5 triggers."""
        # Record portfolio value for rapid loss tracking
        now = datetime.now(timezone.utc)
        try:
            value = self._portfolio.total_value
            with self._lock:
                self._value_history.append({"value": value, "ts": now})
        except Exception:
            pass

        # Trigger 2: Connectivity degradation
        if self._feed and hasattr(self._feed, 'connectivity_score'):
            # Skip during startup grace period — feed needs time to connect
            if time.time() - getattr(self, '_started_at', 0) < self.STARTUP_GRACE_S:
                pass
            else:
                score = self._feed.connectivity_score()
                if score < self.CONNECTIVITY_MIN_SCORE:
                    self._fire("connectivity_degradation",
                               f"connectivity score {score:.2f} < {self.CONNECTIVITY_MIN_SCORE}")

        # Trigger 3: Volatility shock
        self._check_vol_shock()

        # Trigger 4: Rapid loss
        self._check_rapid_loss(now)

        # Trigger 5: Manual kill file
        if os.path.exists(KILL_FILE):
            self._fire("manual_kill_file",
                       f"Manual kill file detected: {KILL_FILE}")

    def _check_vol_shock(self):
        """Trigger 3: Check if volatility has spiked relative to pair's baseline.
        Uses pair-relative thresholds instead of flat 5% — micro-cap altcoins
        naturally have higher vol than BTC/ETH.
        Only checks pairs with open positions.
        """
        if not self._vol_estimator:
            return

        # Only check vol shock for pairs with open positions
        open_pairs = set()
        try:
            for pos in self._portfolio.open_positions:
                open_pairs.add(pos.pair)
        except Exception:
            pass

        if not open_pairs:
            return

        for pair in open_pairs:
            if not self._vol_estimator.is_ready(pair):
                continue
            hourly_vol = self._vol_estimator.get_hourly_vol(pair)
            baseline = self._vol_estimator.get_baseline_vol(pair)

            if baseline <= 0 or hourly_vol <= 0:
                continue

            vol_ratio = hourly_vol / baseline
            if vol_ratio > self.VOL_SHOCK_BASELINE_MULT:
                self._fire("vol_shock",
                           f"{pair} vol {hourly_vol*100:.2f}% = "
                           f"{vol_ratio:.1f}x baseline {baseline*100:.2f}% "
                           f"(threshold={self.VOL_SHOCK_BASELINE_MULT}x)")
                return

    def _check_rapid_loss(self, now: datetime):
        """Trigger 4: Check for rapid portfolio loss."""
        with self._lock:
            history = list(self._value_history)

        if len(history) < 3:
            return

        current = history[-1]["value"]
        cutoff = now - timedelta(minutes=self.RAPID_LOSS_WINDOW_MIN)

        # Find the value at the start of the window
        window_start_value = None
        for entry in history:
            if entry["ts"] >= cutoff:
                window_start_value = entry["value"]
                break

        if window_start_value is None or window_start_value <= 0:
            return

        loss_pct = (window_start_value - current) / window_start_value
        if loss_pct >= self.RAPID_LOSS_PCT:
            self._fire("rapid_loss",
                       f"{loss_pct*100:.1f}% loss in {self.RAPID_LOSS_WINDOW_MIN}min "
                       f"({window_start_value:.2f} -> {current:.2f})")

    # ── Fire the kill switch ───────────────────────────────────────────

    def _fire(self, trigger: str, reason: str):
        """
        Fire the kill switch.

        Paper mode: Log warning, pause new entries for 30min, auto-reset.
                    Does NOT close positions, does NOT halt permanently.
                    Manual kill file is the exception — always halts.
        Live mode:  Close all positions, write snapshot, halt permanently.
        """
        is_manual = trigger == "manual_kill_file"

        if self._paper_mode and not is_manual:
            # ── PAPER MODE: log + pause + auto-reset ─────────────────
            with self._lock:
                if self._fired:
                    return
                self._fired = True
                self._trigger = KillTrigger(
                    trigger=trigger, reason=reason,
                    ts=datetime.now(timezone.utc).isoformat(),
                )
                self._paper_events.append({
                    "trigger": trigger, "reason": reason,
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "action": "PAUSED_30MIN",
                })

            log.warning(
                f"[PAPER] KILL SWITCH trigger: [{trigger}] {reason} -- "
                f"pausing new entries for {self.PAPER_PAUSE_SECONDS//60}min "
                f"(would halt in live mode)"
            )

            # Record in ledger
            if self._ledger:
                self._ledger.record("kill_switch_paper", data={
                    "trigger": trigger, "reason": reason,
                    "action": "pause_30min",
                })

            # Auto-reset after pause period
            def _auto_reset():
                time.sleep(self.PAPER_PAUSE_SECONDS)
                with self._lock:
                    self._fired = False
                    self._trigger = None
                log.info(
                    f"[PAPER] Kill switch auto-reset after "
                    f"{self.PAPER_PAUSE_SECONDS//60}min pause "
                    f"(was: {trigger})"
                )
            threading.Thread(target=_auto_reset, daemon=True,
                             name="ks_paper_reset").start()
            return

        # ── LIVE MODE (or manual kill): full emergency halt ──────────
        with self._lock:
            if self._fired:
                return  # Already fired — idempotent
            self._fired = True
            self._trigger = KillTrigger(
                trigger=trigger,
                reason=reason,
                ts=datetime.now(timezone.utc).isoformat(),
            )

        log.critical(f"KILL SWITCH FIRED: [{trigger}] {reason}")

        # Close all open positions
        try:
            if self._feed and hasattr(self._portfolio, 'close_all'):
                self._portfolio.close_all(
                    self._feed.get_price, reason=f"KILL_SWITCH_{trigger}"
                )
        except Exception as e:
            log.error(f"Error closing positions during kill switch: {e}")

        # Halt the portfolio
        if hasattr(self._portfolio, 'halted'):
            self._portfolio.halted = True
            self._portfolio.halt_reason = f"KILL_SWITCH: {reason}"

        # Write snapshot
        self._write_snapshot()

        # Record in ledger
        if self._ledger:
            self._ledger.record("kill_switch", data={
                "trigger": trigger, "reason": reason,
            })

    def _write_snapshot(self):
        """Write kill switch state to disk."""
        try:
            snapshot = {
                "fired": self._fired,
                "trigger": self._trigger.trigger if self._trigger else None,
                "reason": self._trigger.reason if self._trigger else None,
                "ts": self._trigger.ts if self._trigger else None,
                "portfolio_value": self._portfolio.total_value,
                "open_positions": len(self._portfolio.open_positions),
            }
            os.makedirs(os.path.dirname(SNAPSHOT_FILE), exist_ok=True)
            with open(SNAPSHOT_FILE, "w") as f:
                json.dump(snapshot, f, indent=2, default=str)
            log.info(f"Kill switch snapshot -> {SNAPSHOT_FILE}")
        except Exception as e:
            log.error(f"Failed to write kill switch snapshot: {e}")

    # ── Stats ──────────────────────────────────────────────────────────

    def stats(self) -> dict:
        return {
            "fired": self._fired,
            "trigger": self._trigger.trigger if self._trigger else None,
            "reason": self._trigger.reason if self._trigger else None,
            "slippage_anomalies": len(self._slippage_anomalies),
            "value_samples": len(self._value_history),
            "paper_mode": self._paper_mode,
            "paper_events": len(self._paper_events),
        }
