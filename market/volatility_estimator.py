"""
Per-tick rolling volatility estimator.
Computes realised volatility from log returns on a rolling window of ticks.
Produces dynamic thresholds for breakout, SL, TP, and trailing stop —
replacing all hardcoded percentage thresholds with market-adaptive values.

All thresholds have hard min/max bounds (CLAUDE.md Rule 5: conservative choices).
Thread-safe. Registered as a LiveFeed tick callback.
"""
from __future__ import annotations

import logging
import math
import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime

log = logging.getLogger("volatility_estimator")

# Hard bounds — thresholds never exceed these regardless of vol
# (CLAUDE.md Rule 5: conservative choices)
MIN_SL_PCT = 0.005       # SL never < 0.5%
MAX_SL_PCT = 0.05        # SL never > 5%
MIN_TP_PCT = 0.008       # TP never < 0.8%
MAX_TP_PCT = 0.10        # TP never > 10%
MIN_TRAIL_PCT = 0.015    # Trail distance never < 1.5%
MAX_TRAIL_PCT = 0.04     # Trail distance never > 4%
MIN_BREAKOUT_PCT = 0.005 # Breakout threshold never < 0.5%
MAX_BREAKOUT_PCT = 0.03  # Breakout threshold never > 3%
MIN_BREAKEVEN_PCT = 0.015  # Breakeven trigger never < 1.5%
MAX_BREAKEVEN_PCT = 0.025  # Breakeven trigger never > 2.5%
MIN_MOMENTUM_EXIT_PCT = 0.010  # Momentum exit never < 1.0%
MAX_MOMENTUM_EXIT_PCT = 0.025  # Momentum exit never > 2.5%


@dataclass(frozen=True)
class VolThresholds:
    """Dynamic thresholds derived from current volatility."""
    realised_vol: float       # Annualised realised vol (0.0 – 5.0+)
    tick_vol: float           # Per-tick vol (raw stdev of log returns)
    breakout_pct: float       # Breakout detection threshold
    stop_loss_pct: float      # Stop loss distance
    take_profit_pct: float    # Take profit distance
    trail_distance_pct: float # Trailing stop distance
    trail_activation_pct: float  # When to activate trailing stop
    breakeven_pct: float      # When to move SL to breakeven
    momentum_exit_pct: float  # Momentum reversal exit threshold
    momentum_thresh_pct: float  # Momentum confirmation for breakout


class VolatilityEstimator:
    """
    Usage:
        vol = VolatilityEstimator()
        feed.add_tick_callback(vol.on_tick)     # Register FIRST (before detectors)
        thresholds = vol.get_thresholds("ETH-USD")  # → VolThresholds
        vol.get_realised_vol("ETH-USD")         # → annualised vol
    """

    WINDOW = 300          # Rolling window of ticks for vol calculation
    MIN_TICKS = 30        # Minimum ticks before producing estimates
    TICKS_PER_YEAR = 365 * 24 * 3600 / 0.5  # ~63M ticks at 2/sec (approx)

    # Multipliers: how many "sigmas" of vol each threshold represents
    SL_SIGMA = 2.5        # SL = 2.5σ of tick vol, scaled to hourly
    TP_SIGMA = 5.0        # TP = 5σ (1:2 R:R vs SL)
    BREAKOUT_SIGMA = 3.0  # Breakout needs 3σ move
    TRAIL_SIGMA = 1.5     # Trail at 1.5σ behind
    BREAKEVEN_SIGMA = 1.2 # Breakeven at 1.2σ profit
    MOMENTUM_EXIT_SIGMA = 1.5  # Momentum exit at 1.5σ reversal
    MOMENTUM_CONFIRM_SIGMA = 1.5  # Momentum confirmation

    # Scale factor: ticks → hourly. Approx 7200 ticks/hour at 2/sec.
    TICKS_PER_HOUR = 7200

    BASELINE_WINDOW = 3600  # 1 hour of ticks for baseline vol comparison

    def __init__(self, window: int = 300):
        self.WINDOW = window
        self._lock = threading.Lock()
        self._prices: dict[str, deque] = defaultdict(lambda: deque(maxlen=window + 1))
        self._log_returns: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
        self._tick_count: dict[str, int] = defaultdict(int)
        # Longer-window returns for baseline vol (pair-relative vol shock)
        self._baseline_returns: dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self.BASELINE_WINDOW)
        )

    # ── Tick callback (register FIRST in feed) ─────────────────────────

    def on_tick(self, pair: str, price: float, bid: float,
                ask: float, volume: float, ts: datetime):
        """Called on every WebSocket tick. Updates rolling log returns."""
        with self._lock:
            prices = self._prices[pair]
            prices.append(price)
            self._tick_count[pair] += 1

            if len(prices) >= 2:
                prev = prices[-2]
                if prev > 0 and price > 0:
                    lr = math.log(price / prev)
                    self._log_returns[pair].append(lr)
                    self._baseline_returns[pair].append(lr)

    # ── Query methods ──────────────────────────────────────────────────

    def get_tick_vol(self, pair: str) -> float:
        """Standard deviation of log returns (per-tick vol)."""
        with self._lock:
            returns = list(self._log_returns[pair])
        if len(returns) < self.MIN_TICKS:
            return 0.0
        mean = sum(returns) / len(returns)
        variance = sum((r - mean) ** 2 for r in returns) / len(returns)
        return math.sqrt(variance)

    def get_realised_vol(self, pair: str) -> float:
        """
        Annualised realised volatility.
        Scaled from per-tick to annualised using sqrt(ticks_per_year).
        """
        tick_vol = self.get_tick_vol(pair)
        if tick_vol == 0:
            return 0.0
        return tick_vol * math.sqrt(self.TICKS_PER_YEAR)

    def get_hourly_vol(self, pair: str) -> float:
        """Hourly volatility (more intuitive for threshold setting)."""
        tick_vol = self.get_tick_vol(pair)
        if tick_vol == 0:
            return 0.0
        return tick_vol * math.sqrt(self.TICKS_PER_HOUR)

    def get_baseline_vol(self, pair: str) -> float:
        """Long-window hourly vol (1h of ticks) as baseline for vol shock ratio.
        Returns 0.0 if insufficient data."""
        with self._lock:
            returns = list(self._baseline_returns[pair])
        if len(returns) < 60:
            return 0.0
        mean = sum(returns) / len(returns)
        variance = sum((r - mean) ** 2 for r in returns) / len(returns)
        tick_vol = math.sqrt(variance) if variance > 0 else 0.0
        if tick_vol == 0:
            return 0.0
        return tick_vol * math.sqrt(self.TICKS_PER_HOUR)

    def is_ready(self, pair: str) -> bool:
        """True when enough ticks have been collected for reliable estimates."""
        with self._lock:
            return len(self._log_returns[pair]) >= self.MIN_TICKS

    def get_thresholds(self, pair: str) -> VolThresholds:
        """
        Compute dynamic thresholds from current volatility.
        All values clamped to hard min/max bounds.
        Falls back to conservative defaults if insufficient data.
        """
        tick_vol = self.get_tick_vol(pair)
        hourly_vol = self.get_hourly_vol(pair)
        realised_vol = self.get_realised_vol(pair)

        if tick_vol == 0 or hourly_vol == 0:
            # Insufficient data — return conservative defaults
            return VolThresholds(
                realised_vol=0.0,
                tick_vol=0.0,
                breakout_pct=0.007,
                stop_loss_pct=0.015,
                take_profit_pct=0.030,
                trail_distance_pct=0.004,
                trail_activation_pct=0.005,
                breakeven_pct=0.003,
                momentum_exit_pct=0.003,
                momentum_thresh_pct=0.003,
            )

        # Derive thresholds from hourly vol × sigma multipliers
        raw_sl = hourly_vol * self.SL_SIGMA
        raw_tp = hourly_vol * self.TP_SIGMA
        raw_breakout = hourly_vol * self.BREAKOUT_SIGMA
        raw_trail = hourly_vol * self.TRAIL_SIGMA
        raw_breakeven = hourly_vol * self.BREAKEVEN_SIGMA
        raw_momentum_exit = hourly_vol * self.MOMENTUM_EXIT_SIGMA
        raw_momentum_confirm = hourly_vol * self.MOMENTUM_CONFIRM_SIGMA

        # Clamp all to bounds
        sl = max(MIN_SL_PCT, min(MAX_SL_PCT, raw_sl))
        tp = max(MIN_TP_PCT, min(MAX_TP_PCT, raw_tp))
        breakout = max(MIN_BREAKOUT_PCT, min(MAX_BREAKOUT_PCT, raw_breakout))
        trail = max(MIN_TRAIL_PCT, min(MAX_TRAIL_PCT, raw_trail))
        breakeven = max(MIN_BREAKEVEN_PCT, min(MAX_BREAKEVEN_PCT, raw_breakeven))
        momentum_exit = max(MIN_MOMENTUM_EXIT_PCT, min(MAX_MOMENTUM_EXIT_PCT, raw_momentum_exit))
        momentum_confirm = max(MIN_MOMENTUM_EXIT_PCT, min(MAX_MOMENTUM_EXIT_PCT, raw_momentum_confirm))

        # Trail activation = slightly above breakeven
        trail_activation = breakeven * 1.5

        return VolThresholds(
            realised_vol=realised_vol,
            tick_vol=tick_vol,
            breakout_pct=breakout,
            stop_loss_pct=sl,
            take_profit_pct=tp,
            trail_distance_pct=trail,
            trail_activation_pct=trail_activation,
            breakeven_pct=breakeven,
            momentum_exit_pct=momentum_exit,
            momentum_thresh_pct=momentum_confirm,
        )

    # ── Summary ────────────────────────────────────────────────────────

    def summary(self) -> dict:
        """Summary of all tracked pairs."""
        with self._lock:
            pairs = list(self._tick_count.keys())
        result = {}
        for pair in pairs:
            t = self.get_thresholds(pair)
            result[pair] = {
                "ticks": self._tick_count[pair],
                "ready": self.is_ready(pair),
                "realised_vol": t.realised_vol,
                "hourly_vol": self.get_hourly_vol(pair),
                "breakout_pct": t.breakout_pct,
                "sl_pct": t.stop_loss_pct,
                "tp_pct": t.take_profit_pct,
                "trail_pct": t.trail_distance_pct,
            }
        return result
