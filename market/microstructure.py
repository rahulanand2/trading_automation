"""
Microstructure confirmation monitor.
3-gate confirmation system that checks orderbook quality before entry:
  1. Spread gate: current spread vs rolling median (rejects thin markets)
  2. Depth gate: placeholder for future L2 orderbook depth
  3. OFI gate: Order Flow Imbalance from market_trades (confirms direction)

`get_confirmation(pair, direction)` → MicrostructureSignal
All gates must pass for entry. Individual gate results are exposed for logging.

Thread-safe. Ingests data from ResilientFeed tick + trade callbacks.
"""
from __future__ import annotations

import logging
import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

log = logging.getLogger("microstructure")


@dataclass(frozen=True)
class MicrostructureSignal:
    """Result of microstructure confirmation check."""
    spread_pass: bool
    depth_pass: bool     # Always True for now (placeholder)
    ofi_pass: bool
    all_pass: bool
    spread_ratio: float  # current spread / median spread
    ofi_score: float     # -1.0 (all sells) to +1.0 (all buys)
    reason: str          # Human-readable explanation if blocked


class MicrostructureMonitor:
    """
    Usage:
        micro = MicrostructureMonitor()
        # Register as ResilientFeed callbacks:
        feed.add_tick_callback(lambda p, pr, b, a, v, t: micro.ingest_ticker_tick(p, b, a))
        feed.add_trade_callback(micro.ingest_market_trade)

        signal = micro.get_confirmation("ETH-USD", direction=1)
        if signal.all_pass:
            # proceed with entry
    """

    SPREAD_WINDOW = 200       # Rolling window for median spread
    SPREAD_MAX_RATIO = 2.0    # Reject if spread > 2x median
    OFI_WINDOW = 100          # Market trades window for OFI
    OFI_MIN_SAMPLES = 10      # Need at least 10 trades for OFI
    OFI_MIN_SCORE = 0.05      # OFI must agree with direction by at least 5% (relaxed for paper)

    def __init__(self):
        self._lock = threading.Lock()

        # Spread tracking per pair
        self._spreads: dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self.SPREAD_WINDOW)
        )
        self._current_spread: dict[str, float] = defaultdict(float)

        # Market trade tracking per pair (for OFI)
        self._trades: dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self.OFI_WINDOW)
        )

    # ── Data ingestion ─────────────────────────────────────────────────

    def ingest_ticker_tick(self, pair: str, bid: float, ask: float):
        """Called on every ticker tick. Updates spread tracking."""
        if bid <= 0 or ask <= 0 or ask <= bid:
            return
        spread_bps = ((ask - bid) / ((ask + bid) / 2)) * 10000
        with self._lock:
            self._spreads[pair].append(spread_bps)
            self._current_spread[pair] = spread_bps

    def ingest_market_trade(self, pair: str, side: str, price: float,
                            size: float, ts: datetime):
        """
        Called on every market trade from ResilientFeed trade callback.
        side: "BUY" or "SELL" (taker side)
        """
        with self._lock:
            self._trades[pair].append({
                "side": side.upper(),
                "price": price,
                "size": size,
                "ts": ts,
            })

    # ── Confirmation check ─────────────────────────────────────────────

    def get_confirmation(self, pair: str, direction: int) -> MicrostructureSignal:
        """
        Run all 3 gates and return confirmation signal.
        direction: +1 for long, -1 for short.
        """
        spread_pass, spread_ratio, spread_reason = self._check_spread_gate(pair)
        depth_pass = True  # Placeholder — L2 data not available yet
        ofi_pass, ofi_score, ofi_reason = self._check_ofi_gate(pair, direction)

        all_pass = spread_pass and depth_pass and ofi_pass

        reasons = []
        if not spread_pass:
            reasons.append(spread_reason)
        if not ofi_pass:
            reasons.append(ofi_reason)
        reason = "; ".join(reasons) if reasons else "all gates passed"

        if not all_pass:
            log.info(f"MICROSTRUCTURE BLOCKED {pair}: {reason}")

        return MicrostructureSignal(
            spread_pass=spread_pass,
            depth_pass=depth_pass,
            ofi_pass=ofi_pass,
            all_pass=all_pass,
            spread_ratio=spread_ratio,
            ofi_score=ofi_score,
            reason=reason,
        )

    def _check_spread_gate(self, pair: str) -> tuple[bool, float, str]:
        """Check if current spread is within acceptable range of median."""
        with self._lock:
            spreads = list(self._spreads[pair])
            current = self._current_spread[pair]

        if len(spreads) < 20 or current == 0:
            # Insufficient data — pass by default (conservative: don't block)
            return True, 1.0, ""

        sorted_spreads = sorted(spreads)
        median = sorted_spreads[len(sorted_spreads) // 2]

        if median <= 0:
            return True, 1.0, ""

        ratio = current / median
        passed = ratio <= self.SPREAD_MAX_RATIO

        reason = "" if passed else (
            f"spread {current:.1f}bps > {self.SPREAD_MAX_RATIO}x median {median:.1f}bps"
        )
        return passed, ratio, reason

    def _check_ofi_gate(self, pair: str, direction: int) -> tuple[bool, float, str]:
        """
        Check Order Flow Imbalance agrees with trade direction.
        OFI = (buy_volume - sell_volume) / total_volume
        For longs: OFI must be positive (buyers dominating)
        For shorts: OFI must be negative (sellers dominating)
        """
        with self._lock:
            trades = list(self._trades[pair])

        if len(trades) < self.OFI_MIN_SAMPLES:
            # Insufficient data — pass by default
            return True, 0.0, ""

        buy_vol = sum(t["size"] for t in trades if t["side"] == "BUY")
        sell_vol = sum(t["size"] for t in trades if t["side"] == "SELL")
        total_vol = buy_vol + sell_vol

        if total_vol == 0:
            return True, 0.0, ""

        ofi = (buy_vol - sell_vol) / total_vol  # -1.0 to +1.0

        if direction == 1:
            # Long: OFI must be positive enough
            passed = ofi >= self.OFI_MIN_SCORE
            reason = "" if passed else f"OFI={ofi:+.2f} < +{self.OFI_MIN_SCORE} (buyers weak)"
        else:
            # Short: OFI must be negative enough
            passed = ofi <= -self.OFI_MIN_SCORE
            reason = "" if passed else f"OFI={ofi:+.2f} > -{self.OFI_MIN_SCORE} (sellers weak)"

        return passed, ofi, reason

    # ── Summary ────────────────────────────────────────────────────────

    def summary(self) -> dict:
        with self._lock:
            pairs = set(list(self._spreads.keys()) + list(self._trades.keys()))
        result = {}
        for pair in pairs:
            with self._lock:
                n_spreads = len(self._spreads[pair])
                n_trades = len(self._trades[pair])
                current_spread = self._current_spread[pair]
            result[pair] = {
                "spread_samples": n_spreads,
                "trade_samples": n_trades,
                "current_spread_bps": current_spread,
            }
        return result
