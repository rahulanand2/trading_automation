"""
DCA Manager with Safety Orders — 3Commas DCA Bot equivalent.

When an entry is opened, register it with the DCAManager.
If price moves adversely by safety_order_pct, signal an additional
entry to lower the average entry price.
When price recovers to avg_entry + take_profit_pct, signal close-all.

Key 3Commas-inspired parameters:
  safety_order_pct:     Price drop to trigger safety order (default 2%)
  safety_order_scale:   Size multiplier per safety order (default 1.5x)
  max_safety_orders:    Maximum additional entries (default 3)
  take_profit_pct:      % profit above average entry to close all (default 1.5%)

ZERO real orders. Paper simulation only.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, Callable

log = logging.getLogger("dca_manager")


@dataclass
class DCAPosition:
    pair: str
    direction: int         # 1=long, -1=short
    entries: list = field(default_factory=list)  # [{price, size_gbp, ts, type}]
    safety_order_count: int = 0
    max_safety_orders: int = 3
    safety_order_pct: float = 0.02
    safety_order_scale: float = 1.5
    step_scale: float = 1.0
    take_profit_pct: float = 0.015
    stop_pct: float = 0.08     # 8% hard stop after all safety orders

    @property
    def avg_entry_price(self) -> float:
        if not self.entries:
            return 0.0
        total_gbp = sum(e["size_gbp"] for e in self.entries)
        total_cost = sum(e["price"] * e["size_gbp"] for e in self.entries)
        return total_cost / total_gbp if total_gbp > 0 else 0.0

    @property
    def total_size_gbp(self) -> float:
        return sum(e["size_gbp"] for e in self.entries)

    def next_safety_trigger_price(self) -> float:
        """Price at which next safety order should fire."""
        if self.safety_order_count >= self.max_safety_orders:
            return 0.0
        depth = self.safety_order_pct * (self.step_scale ** self.safety_order_count)
        avg = self.avg_entry_price
        if self.direction == 1:
            return avg * (1 - depth)
        else:
            return avg * (1 + depth)

    def next_safety_size_gbp(self, base_size: float) -> float:
        return base_size * (self.safety_order_scale ** (self.safety_order_count + 1))

    def take_profit_price(self) -> float:
        avg = self.avg_entry_price
        if self.direction == 1:
            return avg * (1 + self.take_profit_pct)
        else:
            return avg * (1 - self.take_profit_pct)

    def stop_loss_price(self) -> float:
        avg = self.avg_entry_price
        if self.direction == 1:
            return avg * (1 - self.stop_pct)
        else:
            return avg * (1 + self.stop_pct)

    def unrealised_pnl_pct(self, current_price: float) -> float:
        avg = self.avg_entry_price
        if avg <= 0:
            return 0.0
        if self.direction == 1:
            return (current_price - avg) / avg
        else:
            return (avg - current_price) / avg


@dataclass
class DCAAction:
    """Action for the bot to execute."""
    type: str          # "safety_order", "take_profit", "stop_loss"
    pair: str
    direction: int
    price: float
    size_gbp: float
    reason: str
    avg_entry: float
    pnl_pct: float


class DCAManager:
    """
    Manages DCA positions with safety orders.
    Call on_tick() on every price update to check triggers.
    """

    def __init__(self, max_safety_orders: int = 3,
                 safety_order_pct: float = 0.02,
                 safety_order_scale: float = 1.5,
                 take_profit_pct: float = 0.015):
        self._positions: dict[str, DCAPosition] = {}
        self.max_safety_orders = max_safety_orders
        self.safety_order_pct = safety_order_pct
        self.safety_order_scale = safety_order_scale
        self.take_profit_pct = take_profit_pct

        # Stats
        self.safety_orders_triggered = 0
        self.tp_closes = 0
        self.sl_closes = 0

    def register_entry(self, pair: str, direction: int, price: float,
                       size_gbp: float) -> DCAPosition:
        """Register a new position entry for DCA tracking."""
        pos = DCAPosition(
            pair=pair,
            direction=direction,
            max_safety_orders=self.max_safety_orders,
            safety_order_pct=self.safety_order_pct,
            safety_order_scale=self.safety_order_scale,
            take_profit_pct=self.take_profit_pct,
        )
        pos.entries.append({
            "price": price,
            "size_gbp": size_gbp,
            "ts": datetime.now(timezone.utc).isoformat(),
            "type": "ENTRY",
        })
        self._positions[pair] = pos
        log.info(
            f"DCA registered {pair} {'LONG' if direction==1 else 'SHORT'} "
            f"@ {price:.6f} size=GBP{size_gbp:.2f} "
            f"(max {self.max_safety_orders} safety orders)"
        )
        return pos

    def add_safety_order(self, pair: str, price: float, size_gbp: float):
        """Record a safety order fill."""
        pos = self._positions.get(pair)
        if not pos:
            return
        pos.entries.append({
            "price": price,
            "size_gbp": size_gbp,
            "ts": datetime.now(timezone.utc).isoformat(),
            "type": f"SAFETY_{pos.safety_order_count + 1}",
        })
        pos.safety_order_count += 1
        self.safety_orders_triggered += 1
        log.info(
            f"DCA Safety {pos.safety_order_count}/{pos.max_safety_orders}: "
            f"{pair} @ {price:.6f} size=GBP{size_gbp:.2f} "
            f"-> avg_entry={pos.avg_entry_price:.6f}"
        )

    def remove_position(self, pair: str):
        """Remove position from DCA tracking (after external close)."""
        self._positions.pop(pair, None)

    def on_tick(self, pair: str, price: float,
                base_size: float = 10.0) -> Optional[DCAAction]:
        """
        Check safety/TP/SL conditions. Returns action if triggered, else None.
        Caller is responsible for executing the action.
        """
        pos = self._positions.get(pair)
        if not pos:
            return None

        avg = pos.avg_entry_price
        if avg <= 0:
            return None

        # ── Take profit check ────────────────────────────────────────
        tp_price = pos.take_profit_price()
        tp_hit = ((pos.direction == 1 and price >= tp_price) or
                  (pos.direction == -1 and price <= tp_price))
        if tp_hit:
            pnl_pct = pos.unrealised_pnl_pct(price)
            self.tp_closes += 1
            del self._positions[pair]
            return DCAAction(
                type="take_profit", pair=pair, direction=pos.direction,
                price=price, size_gbp=pos.total_size_gbp,
                reason=f"DCA TP: avg_entry={avg:.6f} close={price:.6f} "
                       f"({pos.safety_order_count} safety orders)",
                avg_entry=avg, pnl_pct=pnl_pct,
            )

        # ── Stop loss check ──────────────────────────────────────────
        sl_price = pos.stop_loss_price()
        sl_hit = ((pos.direction == 1 and price <= sl_price) or
                  (pos.direction == -1 and price >= sl_price))
        if sl_hit:
            pnl_pct = pos.unrealised_pnl_pct(price)
            self.sl_closes += 1
            del self._positions[pair]
            return DCAAction(
                type="stop_loss", pair=pair, direction=pos.direction,
                price=price, size_gbp=pos.total_size_gbp,
                reason=f"DCA STOP: avg_entry={avg:.6f} price={price:.6f}",
                avg_entry=avg, pnl_pct=pnl_pct,
            )

        # ── Safety order check ───────────────────────────────────────
        next_trigger = pos.next_safety_trigger_price()
        if next_trigger <= 0:
            return None

        triggered = ((pos.direction == 1 and price <= next_trigger) or
                     (pos.direction == -1 and price >= next_trigger))
        if triggered:
            safety_size = pos.next_safety_size_gbp(base_size)
            return DCAAction(
                type="safety_order", pair=pair, direction=pos.direction,
                price=price, size_gbp=safety_size,
                reason=f"DCA Safety {pos.safety_order_count+1}/"
                       f"{pos.max_safety_orders} @ {price:.6f}",
                avg_entry=avg,
                pnl_pct=pos.unrealised_pnl_pct(price),
            )

        return None

    def has_position(self, pair: str) -> bool:
        return pair in self._positions

    def get_position(self, pair: str) -> Optional[DCAPosition]:
        return self._positions.get(pair)

    def stats(self) -> dict:
        return {
            "active_positions": len(self._positions),
            "safety_orders_triggered": self.safety_orders_triggered,
            "tp_closes": self.tp_closes,
            "sl_closes": self.sl_closes,
            "pairs": list(self._positions.keys()),
        }
