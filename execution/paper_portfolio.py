"""
Real-time paper trading portfolio for one session.
Wired as a LiveFeed tick callback — on_tick() called on every price update.

TICK-LEVEL INTELLIGENCE:
  - Trailing stop: ratchets up as price moves in our favor
  - Momentum exit: detects reversal and exits early
  - Breakeven lock: moves SL to entry after price moves 50% toward TP
  - All checks fire on EVERY SINGLE TICK, not at intervals

All values in GBP. Thread-safe. Logs every trade to CSV.
ZERO real orders. ZERO Coinbase API calls. In-memory simulation only.
"""
from __future__ import annotations

import csv
import logging
import os
import threading
import time as _time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

log = logging.getLogger("paper_portfolio")


@dataclass
class Position:
    id: str
    pair: str
    direction: int        # 1=long  -1=short
    size_gbp: float       # GBP notional
    entry_price: float    # USD price at entry
    current_price: float  # Updated every tick
    stop_loss: float      # USD price — MOVES with trailing stop
    take_profit: float    # USD price
    entry_fee_gbp: float
    opened_at: str        # ISO8601
    strategy: str = ""
    regime: str = ""
    signal_strength: float = 0.0
    quote_currency: str = "USD"

    # Trailing stop state
    best_price: float = 0.0       # Best price seen since entry (for trailing)
    original_sl: float = 0.0      # Original SL at entry (never changes)
    breakeven_locked: bool = False # True once SL moved to entry price
    trail_active: bool = False     # True once trailing stop engaged

    # 3Commas-style multi-TP + SL timeout (all defaults = legacy behavior)
    original_size_gbp: float = 0.0          # Immutable copy (size_gbp mutates on partial)
    remaining_pct: float = 1.0              # 1.0 → 0.6 → 0.3 → 0.1 → 0.0
    tp_targets: list = field(default_factory=list)   # List of TP target dicts
    partial_closes: list = field(default_factory=list)  # Audit trail
    sl_breach_ts: Optional[float] = None    # monotonic() when SL first breached
    sl_timeout_s: float = 0.0               # 0 = instant SL (legacy behavior)

    @property
    def pnl_pct(self) -> float:
        if self.entry_price == 0:
            return 0.0
        return self.direction * (self.current_price - self.entry_price) / self.entry_price

    @property
    def pnl_gbp(self) -> float:
        return self.size_gbp * self.pnl_pct

    @property
    def sl_triggered(self) -> bool:
        return (self.direction == 1 and self.current_price <= self.stop_loss) or \
               (self.direction == -1 and self.current_price >= self.stop_loss)

    @property
    def tp_triggered(self) -> bool:
        return (self.direction == 1 and self.current_price >= self.take_profit) or \
               (self.direction == -1 and self.current_price <= self.take_profit)


def make_tp_targets(tp_pct: float = 0.09) -> list[dict]:
    """
    3-level TP targets — v12 widened to avoid fee-negative partial closes.
    With 9% TP and 3% SL:
      TP1: 50% of tp_pct (4.5%) → close 50%  [1.5:1 R:R per partial]
      TP2: 100% of tp_pct (9.0%) → close 30%  [3:1 R:R]
      TP3: trailing from tp_pct → close remaining 20%  [let winners run]
    """
    return [
        {"pct": tp_pct * 0.50, "portion": 0.50, "hit": False, "trailing": False},
        {"pct": tp_pct,        "portion": 0.30, "hit": False, "trailing": False},
        {"pct": tp_pct,        "portion": 0.20, "hit": False, "trailing": True,
         "trail_deviation_pct": 0.02, "trail_peak": 0.0, "trail_active": False},
    ]


class PaperPortfolio:
    """
    Usage:
        port = PaperPortfolio(200.0, gbp_usd=1.27)
        feed.add_tick_callback(port.on_tick)
        port.open_position(...)
        port.snapshot()
    """

    MAKER_FEE_RATE = 0.004   # 0.4% Coinbase maker (limit orders)
    TAKER_FEE_RATE = 0.006   # 0.6% Coinbase taker (market orders)

    # Trailing stop config — widened to avoid premature exits in crypto
    TRAIL_ACTIVATION_PCT  = 0.020  # Activate trailing after 2.0% profit
    TRAIL_DISTANCE_PCT    = 0.015  # Trail 1.5% behind best price
    BREAKEVEN_TRIGGER_PCT = 0.015  # Move SL to breakeven after 1.5% profit
    MOMENTUM_EXIT_WINDOW  = 200    # Ticks to measure momentum reversal
    MOMENTUM_EXIT_THRESH  = 0.015  # 1.5% reversal from recent peak = exit

    def __init__(self, starting_gbp: float = 200.0,
                 gbp_usd: float = 1.27,
                 log_dir: str = "logs",
                 vol_estimator=None):
        self.starting = starting_gbp
        self.cash = starting_gbp
        self.gbp_usd = gbp_usd
        self.log_dir = log_dir
        self._vol_estimator = vol_estimator
        self._lock = threading.RLock()
        self._positions: dict[str, Position] = {}
        self._closed: list[dict] = []
        self._counter = 0
        self._peak = starting_gbp

        # Circuit breakers
        self.daily_loss_limit = 20.0
        self.max_drawdown_pct = 0.10
        self.halted = False
        self.halt_reason = ""

        # Tick history per pair for momentum detection
        self._tick_history: dict[str, deque] = defaultdict(lambda: deque(maxlen=100))

        # Optional callback fired whenever a position is closed
        self.on_trade_closed: Optional[Callable] = None

        os.makedirs(log_dir, exist_ok=True)

    # ── Tick callback — wired to LiveFeed ────────────────────────────

    def on_tick(self, pair: str, price: float, bid: float,
                ask: float, volume: float, ts: datetime):
        """
        Called on EVERY WebSocket tick for the given pair.
        On each tick:
          1. Update position price
          2. Update trailing stop (ratchet up if price improved)
          3. Check breakeven lock
          4. Check momentum reversal exit
          5. Check SL/TP triggers
        """
        # Record tick for momentum analysis
        self._tick_history[pair].append(price)

        triggered = []
        partial_triggered = []

        with self._lock:
            for pos in self._positions.values():
                if pos.pair != pair:
                    continue
                pos.current_price = price

                # ── TRAILING STOP LOGIC (every tick) ─────────────
                self._update_trailing_stop(pos, price)

                # ── MOMENTUM REVERSAL CHECK ──────────────────────
                momentum_exit = self._check_momentum_exit(pos, pair)

                # ── MULTI-TP CHECK (3Commas style) ───────────────
                if pos.tp_targets:
                    tp_action = self._check_tp_targets(pos, price)
                    if tp_action == "partial":
                        partial_triggered.append((pos.id, price))
                        continue
                    elif tp_action == "trailing_close":
                        triggered.append((pos.id, "TRAILING_TP", price))
                        continue

                # ── SL CHECK (with optional timeout/wick protection) ──
                if pos.sl_timeout_s > 0:
                    sl_result = self._check_sl_with_timeout(pos, price)
                    if sl_result == "close":
                        reason = "TRAILING_STOP" if pos.trail_active else "STOP_LOSS"
                        triggered.append((pos.id, reason, price))
                elif pos.sl_triggered:
                    reason = "TRAILING_STOP" if pos.trail_active else "STOP_LOSS"
                    triggered.append((pos.id, reason, price))
                elif not pos.tp_targets and pos.tp_triggered:
                    # Legacy single-TP (only when multi-TP not active)
                    triggered.append((pos.id, "TAKE_PROFIT", price))
                elif momentum_exit:
                    triggered.append((pos.id, "MOMENTUM_EXIT", price))

        # Partial closes (outside lock)
        for pos_id, exit_price in partial_triggered:
            self._partial_close(pos_id, exit_price)

        # Full closes (outside lock)
        for pos_id, reason, exit_price in triggered:
            self._close(pos_id, exit_price, reason)

        # Portfolio circuit breaker check
        if not self.halted:
            if self.day_pnl < -self.daily_loss_limit:
                self._halt(f"DAILY_LOSS_LIMIT: {abs(self.day_pnl):.2f} > {self.daily_loss_limit}")
            elif self.drawdown > self.max_drawdown_pct:
                self._halt(f"MAX_DRAWDOWN: {self.drawdown*100:.1f}% > {self.max_drawdown_pct*100:.0f}%")

    def _update_trailing_stop(self, pos: Position, price: float):
        """
        Called on every tick. Ratchets the stop loss toward price
        as the trade moves in our favor. Never moves SL backward.
        Uses dynamic vol thresholds when available, falls back to class constants.

        MULTI-TP GUARD: When tp_targets are active, skip position-level
        trailing until TP1 has been hit. After TP1, skip while fixed TPs
        remain — the multi-TP system's own TP4 trailing handles the runner.
        This prevents the trailing stop from killing trades before TP1.
        """
        if pos.entry_price == 0:
            return

        # Multi-TP guard: let the multi-TP system handle exits
        if pos.tp_targets:
            tp1_hit = pos.tp_targets[0].get("hit", False)
            if not tp1_hit:
                # TP1 not yet hit: skip ALL trailing/breakeven logic.
                # Position protected by original SL + wick timeout only.
                return
            # TP1 hit: check if any fixed (non-trailing) TPs remain
            next_unhit = next((t for t in pos.tp_targets if not t["hit"]), None)
            if next_unhit and not next_unhit.get("trailing", False):
                # Fixed TPs still pending — don't trail, let price reach them.
                # Breakeven already locked by _partial_close at TP1 hit.
                return

        # Get dynamic thresholds or use class constants
        breakeven_pct = self.BREAKEVEN_TRIGGER_PCT
        trail_activation_pct = self.TRAIL_ACTIVATION_PCT
        trail_distance_pct = self.TRAIL_DISTANCE_PCT

        if self._vol_estimator and self._vol_estimator.is_ready(pos.pair):
            vol_t = self._vol_estimator.get_thresholds(pos.pair)
            breakeven_pct = vol_t.breakeven_pct
            trail_activation_pct = vol_t.trail_activation_pct
            trail_distance_pct = vol_t.trail_distance_pct

        profit_pct = pos.direction * (price - pos.entry_price) / pos.entry_price

        # Step 1: Breakeven lock
        if not pos.breakeven_locked and profit_pct >= breakeven_pct:
            if pos.direction == 1:
                new_sl = max(pos.stop_loss, pos.entry_price)
            else:
                new_sl = min(pos.stop_loss, pos.entry_price)
            if new_sl != pos.stop_loss:
                log.info(f"  BREAKEVEN LOCK {pos.id} {pos.pair}: "
                         f"SL moved ${pos.stop_loss:,.4f} -> ${new_sl:,.4f}")
                pos.stop_loss = new_sl
                pos.breakeven_locked = True

        # Step 2: Trail activation — once we're up enough, start trailing
        if profit_pct >= trail_activation_pct:
            pos.trail_active = True

            # Update best price seen
            if pos.direction == 1:
                if price > pos.best_price:
                    pos.best_price = price
                    trail_sl = pos.best_price * (1 - trail_distance_pct)
                    if trail_sl > pos.stop_loss:
                        pos.stop_loss = trail_sl
            else:  # SHORT
                if pos.best_price == 0 or price < pos.best_price:
                    pos.best_price = price
                    trail_sl = pos.best_price * (1 + trail_distance_pct)
                    if trail_sl < pos.stop_loss:
                        pos.stop_loss = trail_sl

    def _check_momentum_exit(self, pos: Position, pair: str) -> bool:
        """
        Detect momentum reversal using recent tick history.
        If price has fallen MOMENTUM_EXIT_THRESH from its recent
        peak within the last MOMENTUM_EXIT_WINDOW ticks, exit early.
        Only applies to positions already in profit.
        Uses dynamic vol thresholds when available.
        """
        ticks = self._tick_history.get(pair)
        if not ticks or len(ticks) < self.MOMENTUM_EXIT_WINDOW:
            return False

        # Only apply momentum exit to positions already in profit
        if pos.pnl_pct <= 0.010:  # Must be at least 1.0% in profit
            return False

        # Dynamic threshold from vol estimator (fall back to constant)
        momentum_thresh = self.MOMENTUM_EXIT_THRESH
        if self._vol_estimator and self._vol_estimator.is_ready(pair):
            momentum_thresh = self._vol_estimator.get_thresholds(pair).momentum_exit_pct

        recent = list(ticks)[-self.MOMENTUM_EXIT_WINDOW:]

        if pos.direction == 1:  # LONG
            recent_peak = max(recent)
            current = recent[-1]
            if recent_peak > 0:
                reversal = (recent_peak - current) / recent_peak
                if reversal >= momentum_thresh:
                    return True
        else:  # SHORT
            recent_trough = min(recent)
            current = recent[-1]
            if recent_trough > 0:
                reversal = (current - recent_trough) / recent_trough
                if reversal >= momentum_thresh:
                    return True

        return False

    # ── 3Commas-style multi-TP + SL timeout ──────────────────────────

    def _compute_tp_price(self, pos: Position, pct: float) -> float:
        """TP price at a given percentage above/below entry."""
        if pos.direction == 1:
            return pos.entry_price * (1 + pct)
        return pos.entry_price * (1 - pct)

    def _check_tp_targets(self, pos: Position, price: float) -> Optional[str]:
        """
        Check multi-TP targets. Returns:
          "partial"        — next fixed target hit, close its portion
          "trailing_close" — trailing TP closed on deviation
          None             — no target hit
        """
        for i, tgt in enumerate(pos.tp_targets):
            if tgt["hit"]:
                continue

            tp_price = self._compute_tp_price(pos, tgt["pct"])

            if not tgt["trailing"]:
                # Fixed target — check price crossed TP level
                if pos.direction == 1 and price >= tp_price:
                    return "partial"
                if pos.direction == -1 and price <= tp_price:
                    return "partial"
            else:
                # Trailing target
                if not tgt.get("trail_active", False):
                    # Not yet activated — check if price reached activation level
                    if pos.direction == 1 and price >= tp_price:
                        tgt["trail_active"] = True
                        tgt["trail_peak"] = price
                    elif pos.direction == -1 and price <= tp_price:
                        tgt["trail_active"] = True
                        tgt["trail_peak"] = price
                else:
                    # Active trailing — update peak and check deviation
                    deviation = tgt.get("trail_deviation_pct", 0.02)
                    if pos.direction == 1:
                        if price > tgt["trail_peak"]:
                            tgt["trail_peak"] = price
                        drop = (tgt["trail_peak"] - price) / tgt["trail_peak"]
                        if drop >= deviation:
                            return "trailing_close"
                    else:
                        if tgt["trail_peak"] == 0 or price < tgt["trail_peak"]:
                            tgt["trail_peak"] = price
                        rise = (price - tgt["trail_peak"]) / tgt["trail_peak"]
                        if rise >= deviation:
                            return "trailing_close"

            # Only check the NEXT unhit target (ordered)
            break

        return None

    def _partial_close(self, pos_id: str, exit_price: float) -> Optional[dict]:
        """
        Close a portion of the position at the next unhit TP target.
        Reduces size_gbp and remaining_pct. Moves SL to breakeven on TP1.
        """
        with self._lock:
            pos = self._positions.get(pos_id)
            if not pos or not pos.tp_targets:
                return None

            # Find next unhit target
            tp_idx = None
            tgt = None
            for i, t in enumerate(pos.tp_targets):
                if not t["hit"]:
                    tp_idx = i
                    tgt = t
                    break
            if tgt is None:
                return None

            # Mark hit
            tgt["hit"] = True

            # Calculate closed portion
            portion = tgt["portion"]
            closed_size = pos.original_size_gbp * portion
            exit_fee = closed_size * self.MAKER_FEE_RATE
            pnl_pct = pos.direction * (exit_price - pos.entry_price) / pos.entry_price
            pnl_gbp = closed_size * pnl_pct - exit_fee

            # Reduce position
            pos.size_gbp -= closed_size
            pos.remaining_pct -= portion

            # Return cash
            self.cash += closed_size + pnl_gbp

            # Update peak
            val = self.total_value
            if val > self._peak:
                self._peak = val

            # Feature 4: Move SL to breakeven (+ fee buffer) after TP1 hit
            if tp_idx == 0 and not pos.breakeven_locked:
                fee_buffer = pos.entry_price * self.MAKER_FEE_RATE * 2  # cover entry+exit fee
                if pos.direction == 1:
                    new_sl = max(pos.stop_loss, pos.entry_price + fee_buffer)
                else:
                    new_sl = min(pos.stop_loss, pos.entry_price - fee_buffer)
                pos.stop_loss = new_sl
                pos.breakeven_locked = True
                log.info(f"  SL→BREAKEVEN {pos.id} {pos.pair} after TP1 hit "
                         f"(+fee buffer ${fee_buffer:,.4f})")

            # Audit trail
            partial_record = {
                "tp_idx": tp_idx,
                "tp_label": f"TP{tp_idx + 1}",
                "portion": portion,
                "closed_size_gbp": closed_size,
                "exit_price": exit_price,
                "pnl_gbp": pnl_gbp,
                "pnl_pct": pnl_pct,
                "exit_fee": exit_fee,
                "remaining_pct": pos.remaining_pct,
                "closed_at": datetime.now(timezone.utc).isoformat(),
            }
            pos.partial_closes.append(partial_record)

            # Also append to _closed for reporting
            summary = {
                "id": pos.id,
                "pair": pos.pair,
                "direction": "LONG" if pos.direction == 1 else "SHORT",
                "size_gbp": closed_size,
                "entry_price": pos.entry_price,
                "exit_price": exit_price,
                "pnl_gbp": pnl_gbp,
                "pnl_pct": pnl_pct,
                "entry_fee": pos.entry_fee_gbp * portion,
                "exit_fee": exit_fee,
                "total_fees": pos.entry_fee_gbp * portion + exit_fee,
                "reason": f"TP{tp_idx + 1}_PARTIAL",
                "opened_at": pos.opened_at,
                "closed_at": partial_record["closed_at"],
                "duration_min": (
                    datetime.now(timezone.utc) -
                    datetime.fromisoformat(pos.opened_at)
                ).total_seconds() / 60,
                "strategy": pos.strategy,
                "regime": pos.regime,
                "quote_currency": pos.quote_currency,
                "is_partial": True,
                "remaining_pct": pos.remaining_pct,
            }
            self._closed.append(summary)

        icon = "WIN" if pnl_gbp > 0 else "LOSS"
        log.info(f"{icon} PARTIAL CLOSE {pos.id} {pos.pair} TP{tp_idx + 1} "
                 f"closed={portion*100:.0f}% P&L=GBP{pnl_gbp:+.2f} "
                 f"remaining={pos.remaining_pct*100:.0f}%")

        if self.on_trade_closed:
            try:
                self.on_trade_closed(summary)
            except Exception as e:
                log.error(f"on_trade_closed callback error: {e}")

        # If fully closed (remaining ≈ 0), remove position
        if pos.remaining_pct <= 0.01:
            with self._lock:
                self._positions.pop(pos_id, None)
            log.info(f"  FULLY CLOSED {pos.id} {pos.pair} via multi-TP scale-out")

        return summary

    def _check_sl_with_timeout(self, pos: Position, price: float) -> str:
        """
        SL with wick protection (timeout delay).
        Returns:
          "close"    — SL breached AND timeout expired → close now
          "breached" — SL breached but still within timeout → wait
          "ok"       — SL not breached (or recovered from wick)
        """
        if pos.sl_triggered:
            if pos.sl_breach_ts is None:
                # First tick breaching SL — start the timer
                pos.sl_breach_ts = _time.monotonic()
                return "breached"
            else:
                # Already breaching — check if timeout expired
                elapsed = _time.monotonic() - pos.sl_breach_ts
                if elapsed >= pos.sl_timeout_s:
                    return "close"
                return "breached"
        else:
            # Price recovered (wick) — reset breach timer
            if pos.sl_breach_ts is not None:
                log.info(f"  WICK RECOVERY {pos.id} {pos.pair}: "
                         f"price recovered above SL")
                pos.sl_breach_ts = None
            return "ok"

    # ── Trade management ─────────────────────────────────────────────

    def open_positions_for_pair(self, symbol: str) -> int:
        """Count currently open positions for a specific pair."""
        with self._lock:
            return sum(1 for p in self._positions.values() if p.pair == symbol)

    def open_position(self, pair: str, direction: int, size_gbp: float,
                      entry_price: float, stop_loss: float, take_profit: float,
                      strategy: str = "", regime: str = "",
                      signal_strength: float = 0.0,
                      quote_currency: str = "USD",
                      tp_targets: Optional[list] = None,
                      sl_timeout_s: float = 0.0) -> Optional[Position]:
        if self.halted:
            log.warning("Cannot open position — trading halted")
            return None

        entry_fee = size_gbp * self.MAKER_FEE_RATE
        total_cost = size_gbp + entry_fee

        with self._lock:
            # Per-pair duplicate check
            if any(p.pair == pair for p in self._positions.values()):
                log.warning(f"Already have position in {pair} — skipping duplicate")
                return None

            if total_cost > self.cash:
                log.warning(f"Insufficient cash {self.cash:.2f} for {total_cost:.2f} trade")
                return None

            self._counter += 1
            pos = Position(
                id=f"T{self._counter:03d}",
                pair=pair,
                direction=direction,
                size_gbp=size_gbp,
                entry_price=entry_price,
                current_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                entry_fee_gbp=entry_fee,
                opened_at=datetime.now(timezone.utc).isoformat(),
                strategy=strategy,
                regime=regime,
                signal_strength=signal_strength,
                quote_currency=quote_currency,
                best_price=entry_price,
                original_sl=stop_loss,
                original_size_gbp=size_gbp,
                sl_timeout_s=sl_timeout_s,
            )
            # Deep copy tp_targets so each position has its own state
            if tp_targets:
                pos.tp_targets = [dict(t) for t in tp_targets]
            self.cash -= total_cost
            self._positions[pos.id] = pos

        side = "LONG" if direction == 1 else "SHORT"
        tp_info = f" [{len(pos.tp_targets)} TP targets]" if pos.tp_targets else ""
        sl_info = f" [SL timeout {sl_timeout_s}s]" if sl_timeout_s > 0 else ""
        log.info(f"OPENED {pos.id} {pair} {side} GBP{size_gbp:.2f} @ ${entry_price:,.4f} "
                 f"SL=${stop_loss:,.4f} TP=${take_profit:,.4f}{tp_info}{sl_info}")
        self._csv_log("OPEN", pos)
        return pos

    def _close(self, pos_id: str, exit_price: float, reason: str) -> Optional[dict]:
        with self._lock:
            if pos_id not in self._positions:
                return None
            pos = self._positions.pop(pos_id)

        exit_fee = pos.size_gbp * self.MAKER_FEE_RATE
        actual_pnl_pct = pos.direction * (exit_price - pos.entry_price) / pos.entry_price
        actual_pnl_gbp = pos.size_gbp * actual_pnl_pct - exit_fee
        duration_min = (
            datetime.now(timezone.utc) -
            datetime.fromisoformat(pos.opened_at)
        ).total_seconds() / 60

        summary = {
            "id": pos.id,
            "pair": pos.pair,
            "direction": "LONG" if pos.direction == 1 else "SHORT",
            "size_gbp": pos.size_gbp,
            "entry_price": pos.entry_price,
            "exit_price": exit_price,
            "pnl_gbp": actual_pnl_gbp,
            "pnl_pct": actual_pnl_pct,
            "entry_fee": pos.entry_fee_gbp,
            "exit_fee": exit_fee,
            "total_fees": pos.entry_fee_gbp + exit_fee,
            "reason": reason,
            "opened_at": pos.opened_at,
            "closed_at": datetime.now(timezone.utc).isoformat(),
            "duration_min": duration_min,
            "strategy": pos.strategy,
            "regime": pos.regime,
            "quote_currency": pos.quote_currency,
            "trail_active": pos.trail_active,
            "best_price": pos.best_price,
            "is_partial": False,
            "total_partial_closes": len(pos.partial_closes),
            "remaining_pct": pos.remaining_pct,
        }

        with self._lock:
            self.cash += pos.size_gbp + actual_pnl_gbp
            self._closed.append(summary)
            val = self.total_value
            if val > self._peak:
                self._peak = val

        icon = "WIN" if actual_pnl_gbp > 0 else "LOSS"
        log.info(f"{icon} CLOSED {pos.id} {pos.pair} P&L=GBP{actual_pnl_gbp:+.2f} "
                 f"({actual_pnl_pct*100:+.2f}%) [{reason}] {duration_min:.0f}min "
                 f"best=${pos.best_price:,.4f}")
        self._csv_log("CLOSE", pos, summary)

        if self.on_trade_closed:
            try:
                self.on_trade_closed(summary)
            except Exception as e:
                log.error(f"on_trade_closed callback error: {e}")
        return summary

    def close_all(self, get_price_fn, reason: str = "SESSION_END"):
        """Close all open positions at current market price."""
        for pos_id in list(self._positions.keys()):
            pos = self._positions.get(pos_id)
            if not pos:
                continue
            price = get_price_fn(pos.pair)
            if price:
                self._close(pos_id, price, reason)

    def _halt(self, reason: str):
        self.halted = True
        self.halt_reason = reason
        log.warning(f"TRADING HALTED: {reason}")

    # ── Properties ───────────────────────────────────────────────────

    @property
    def unrealised_pnl(self) -> float:
        with self._lock:
            return sum(p.pnl_gbp for p in self._positions.values())

    @property
    def total_value(self) -> float:
        with self._lock:
            invested = sum(p.size_gbp + p.pnl_gbp for p in self._positions.values())
        return self.cash + invested

    @property
    def day_pnl(self) -> float:
        return self.total_value - self.starting

    @property
    def day_pnl_pct(self) -> float:
        if self.starting == 0:
            return 0.0
        return self.day_pnl / self.starting * 100

    @property
    def drawdown(self) -> float:
        if self._peak == 0:
            return 0.0
        return max(0, (self._peak - self.total_value) / self._peak)

    @property
    def total_fees(self) -> float:
        with self._lock:
            return (sum(t["total_fees"] for t in self._closed) +
                    sum(p.entry_fee_gbp for p in self._positions.values()))

    @property
    def open_positions(self) -> list[Position]:
        with self._lock:
            return list(self._positions.values())

    @property
    def closed_trades(self) -> list[dict]:
        with self._lock:
            return list(self._closed)

    # ── Snapshot ─────────────────────────────────────────────────────

    def snapshot(self) -> dict:
        positions = [{
            "id": p.id, "pair": p.pair,
            "direction": "LONG" if p.direction == 1 else "SHORT",
            "size_gbp": p.size_gbp,
            "entry": p.entry_price,
            "current": p.current_price,
            "pnl_gbp": p.pnl_gbp,
            "pnl_pct": p.pnl_pct * 100,
            "stop_loss": p.stop_loss,
            "take_profit": p.take_profit,
            "regime": p.regime,
            "trail_active": p.trail_active,
            "best_price": p.best_price,
        } for p in self.open_positions]

        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "starting": self.starting,
            "cash": self.cash,
            "total_value": self.total_value,
            "day_pnl_gbp": self.day_pnl,
            "day_pnl_pct": self.day_pnl_pct,
            "unrealised": self.unrealised_pnl,
            "total_fees": self.total_fees,
            "drawdown_pct": self.drawdown * 100,
            "open_count": len(self._positions),
            "closed_count": len(self._closed),
            "halted": self.halted,
            "halt_reason": self.halt_reason,
            "positions": positions,
            "trades": self.closed_trades,
        }

    # ── Logging ──────────────────────────────────────────────────────

    def _csv_log(self, event: str, pos: Position, summary: dict = None):
        date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        fpath = f"{self.log_dir}/trades_{date}.csv"
        row = {"event": event}
        if summary:
            row.update(summary)
        else:
            row.update({k: v for k, v in asdict(pos).items()})
        try:
            exists = os.path.exists(fpath)
            with open(fpath, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=row.keys())
                if not exists:
                    w.writeheader()
                w.writerow(row)
        except Exception as e:
            log.error(f"CSV log error: {e}")
