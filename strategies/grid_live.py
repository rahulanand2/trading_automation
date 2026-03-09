"""
Live Grid Strategy — tick-level grid trading for range-bound pairs.

How it works:
  Given a price range [lower, upper]:
    1. Divide range into N levels separated by grid_spacing
    2. When price crosses a grid line downward → BUY signal
    3. When price crosses a grid line upward → SELL signal
    4. Each completed buy→sell cycle earns ~grid_spacing% - fees

Market condition: LOW_VOL_RANGE or HIGH_VOL_CHOP (from PairScorer)
Based on 3Commas GRID bot architecture.

Optimal when:
  - Bollinger Band width is narrow (price contained in range)
  - Price oscillates between known S/R levels
  - Grid spacing > 2× fee rate (otherwise unprofitable)

ZERO real orders. ZERO Coinbase API calls. Paper simulation only.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

log = logging.getLogger("grid_live")

MAKER_FEE = 0.004  # 0.4% maker fee per side


@dataclass
class GridLevel:
    price: float
    index: int
    last_triggered: Optional[datetime] = None
    trigger_count: int = 0


@dataclass
class GridSignal:
    pair: str
    action: str          # "BUY" or "SELL"
    price: float         # Current market price
    level_price: float   # Grid level that was crossed
    level_idx: int
    size_gbp: float
    reason: str


class GridLive:
    """
    Tick-driven grid trading for a single pair.

    Usage:
        grid = GridLive("IRYS-USD", allocation_gbp=20.0, num_grids=10)
        grid.initialise_from_candles(candle_list)

        # On every tick:
        grid.on_tick(price)
        while grid.has_signal():
            sig = grid.consume_signal()
            # Open paper position based on sig
    """

    MIN_GRID_SPACING_PCT = 0.012   # 1.2% min — must exceed 2× maker fee (0.8%)
    MAX_GRIDS = 15
    MIN_GRIDS = 5
    DEBOUNCE_SECONDS = 300         # Don't re-trigger same level within 5 min

    def __init__(self, pair: str, allocation_gbp: float = 20.0,
                 num_grids: int = 10):
        self.pair = pair
        self.allocation_gbp = allocation_gbp
        self.num_grids = max(self.MIN_GRIDS, min(self.MAX_GRIDS, num_grids))
        self.lower: float = 0.0
        self.upper: float = 0.0
        self.grid_levels: list[GridLevel] = []
        self._last_price: float = 0.0
        self._pending: deque[GridSignal] = deque(maxlen=20)
        self._active: bool = False
        self._total_cycles: int = 0

    def initialise_from_candles(self, candles: list[dict],
                                fee_rate: float = MAKER_FEE) -> bool:
        """
        Auto-detect grid range from recent candle history.
        candles: list of dicts with 'high', 'low', 'close' keys.
        Returns True if grid was initialised successfully.
        """
        if not candles or len(candles) < 5:
            return False

        recent = candles[-20:] if len(candles) >= 20 else candles
        high = max(c["high"] for c in recent)
        low = min(c["low"] for c in recent)
        mid = (high + low) / 2

        if mid <= 0:
            return False

        range_pct = (high - low) / mid
        if range_pct < 0.03:  # Less than 3% range — too tight
            log.debug(f"Grid {self.pair}: range {range_pct*100:.1f}% too narrow")
            return False

        self.lower = low * 0.995   # Small buffer below
        self.upper = high * 1.005  # Small buffer above

        # Validate profitability: spacing must exceed 2× fee
        spacing_pct = (self.upper - self.lower) / self.num_grids / mid
        min_profitable = 2 * fee_rate + 0.002  # 2× fee + 0.2% min profit
        if spacing_pct < min_profitable:
            # Reduce grid count to increase spacing
            max_grids = int(range_pct / min_profitable)
            self.num_grids = max(self.MIN_GRIDS, min(max_grids, self.MAX_GRIDS))

        self._build_grid()
        self._active = True
        log.info(
            f"GRID INIT {self.pair}: {self.num_grids} levels "
            f"[{self.lower:.6f} -> {self.upper:.6f}] "
            f"spacing={(self.upper-self.lower)/self.num_grids/mid*100:.2f}% "
            f"size=GBP{self.size_per_grid:.2f}/level"
        )
        return True

    def _build_grid(self):
        step = (self.upper - self.lower) / self.num_grids
        self.grid_levels = [
            GridLevel(price=self.lower + i * step, index=i)
            for i in range(self.num_grids + 1)
        ]

    @property
    def size_per_grid(self) -> float:
        return max(3.0, self.allocation_gbp / self.num_grids)

    @property
    def is_active(self) -> bool:
        return self._active

    def on_tick(self, price: float):
        """Called on every tick. Checks for grid level crossings."""
        if not self._active or not self.grid_levels:
            return

        prev = self._last_price
        self._last_price = price

        if prev == 0:
            return

        # Check if price left range — pause grid
        if price < self.lower * 0.99 or price > self.upper * 1.01:
            log.info(
                f"GRID PAUSE {self.pair}: price {price:.6f} outside "
                f"[{self.lower:.6f}-{self.upper:.6f}]"
            )
            self._active = False
            return

        now = datetime.now(timezone.utc)

        for level in self.grid_levels:
            crossed_down = prev > level.price >= price
            crossed_up = prev < level.price <= price

            if not (crossed_down or crossed_up):
                continue

            # Debounce
            if (level.last_triggered and
                    (now - level.last_triggered).total_seconds() < self.DEBOUNCE_SECONDS):
                continue

            level.last_triggered = now
            level.trigger_count += 1

            action = "BUY" if crossed_down else "SELL"
            self._pending.append(GridSignal(
                pair=self.pair,
                action=action,
                price=price,
                level_price=level.price,
                level_idx=level.index,
                size_gbp=self.size_per_grid,
                reason=f"Grid {'fell through' if crossed_down else 'rose through'} "
                       f"level {level.index} @ {level.price:.6f}",
            ))

            if action == "SELL":
                self._total_cycles += 1

    def has_signal(self) -> bool:
        return len(self._pending) > 0

    def consume_signal(self) -> Optional[GridSignal]:
        if self._pending:
            return self._pending.popleft()
        return None

    def stats(self) -> dict:
        return {
            "pair": self.pair,
            "active": self._active,
            "num_grids": self.num_grids,
            "cycles": self._total_cycles,
            "lower": self.lower,
            "upper": self.upper,
            "size_per_grid": self.size_per_grid,
            "triggers": sum(l.trigger_count for l in self.grid_levels),
        }
