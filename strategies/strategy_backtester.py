"""Fast candle-level backtester for StrategySpec evaluation.

Walks through historical candle data, computes IndicatorSnapshot via
technical_suite, evaluates entry/exit rules, and simulates trades with
realistic fees and SL/TP.

Performance notes:
  - Skips candles where window < 30 (compute_all returns None)
  - Evaluates every Nth candle (configurable step) for speed
  - Default SL=3%, TP=9% (project convention: 1:3 R:R)
  - Fees applied on both entry and exit (default 0.4% maker)
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from strategies.strategy_spec import StrategySpec, EntryRule, ExitRule
import market.technical_suite as tech_suite_mod

log = logging.getLogger("strategy_backtester")

# ── Project convention: SL/TP defaults ────────────────────────────────
DEFAULT_SL_PCT = 0.03   # 3%
DEFAULT_TP_PCT = 0.09   # 9%
MIN_WARMUP = 50         # minimum candles before evaluating signals
EVAL_STEP = 5           # evaluate every Nth candle for speed


@dataclass
class _Trade:
    """Internal bookkeeping for a simulated trade."""
    entry_bar: int
    entry_price: float
    direction: str          # "long" or "short"
    sl_price: float
    tp_price: float
    exit_bar: int = -1
    exit_price: float = 0.0
    pnl_pct: float = 0.0
    closed: bool = False


class StrategyBacktester:
    """Evaluate a StrategySpec against historical candle data."""

    def __init__(self) -> None:
        # Keep a reference so tests can mock it if needed
        self._tech_suite = tech_suite_mod

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def backtest(
        self,
        spec: StrategySpec,
        candles: list[dict],
        fee_pct: float = 0.004,
        sl_pct: float = DEFAULT_SL_PCT,
        tp_pct: float = DEFAULT_TP_PCT,
        step: int = EVAL_STEP,
    ) -> dict:
        """Run a candle-level backtest of *spec* over *candles*.

        Args:
            spec:     Strategy specification to evaluate.
            candles:  List of OHLCV dicts (keys: open, high, low, close, volume).
            fee_pct:  One-way fee as a fraction (0.004 = 0.4%).
            sl_pct:   Stop-loss distance as a fraction (0.03 = 3%).
            tp_pct:   Take-profit distance as a fraction (0.09 = 9%).
            step:     Evaluate entry rules every *step*-th candle for speed.

        Returns:
            Dict with trade statistics (see module docstring for schema).
        """
        trades: list[_Trade] = []
        open_trade: _Trade | None = None
        signals_generated = 0
        n = len(candles)

        for i in range(MIN_WARMUP, n):
            price = float(candles[i].get("close", 0))
            if price <= 0:
                continue

            bar_open = float(candles[i].get("open", price))

            # ── Manage open trade first (checked every bar) ───────────
            if open_trade is not None and not open_trade.closed:
                bar_high = float(candles[i].get("high", price))
                bar_low = float(candles[i].get("low", price))

                closed = self._check_sl_tp(open_trade, bar_high, bar_low, bar_open, i)

                if not closed:
                    # Check exit rules (only compute snapshot if needed)
                    snap = self._tech_suite.compute_all(candles[: i + 1])
                    if snap is not None and self._check_exit_rules(spec.exit_rules, snap):
                        self._close_trade(open_trade, price, i)

                if open_trade.closed:
                    # Apply round-trip fees
                    open_trade.pnl_pct -= 2 * fee_pct
                    trades.append(open_trade)
                    open_trade = None
                continue  # don't open a new trade on the same bar we're managing one

            # ── Evaluate entry rules (every step-th bar) ──────────────
            if (i - MIN_WARMUP) % step != 0:
                continue

            snap = self._tech_suite.compute_all(candles[: i + 1])
            if snap is None:
                continue

            signal = self._evaluate_entry(spec, snap)
            if not signal:
                continue

            signals_generated += 1

            # Enter trade at *next* bar open (signal delay = 1 bar)
            next_bar = i + 1
            if next_bar >= n:
                break

            entry_price = float(candles[next_bar].get("open", 0))
            if entry_price <= 0:
                continue

            direction = spec.direction if spec.direction in ("long", "short") else "long"

            if direction == "long":
                sl_price = entry_price * (1.0 - sl_pct)
                tp_price = entry_price * (1.0 + tp_pct)
            else:
                sl_price = entry_price * (1.0 + sl_pct)
                tp_price = entry_price * (1.0 - tp_pct)

            open_trade = _Trade(
                entry_bar=next_bar,
                entry_price=entry_price,
                direction=direction,
                sl_price=sl_price,
                tp_price=tp_price,
            )

        # Close any trade still open at end of data
        if open_trade is not None and not open_trade.closed:
            final_price = float(candles[-1].get("close", 0))
            if final_price > 0:
                self._close_trade(open_trade, final_price, n - 1)
                open_trade.pnl_pct -= 2 * fee_pct
                trades.append(open_trade)

        return self._compute_stats(trades, signals_generated)

    # ------------------------------------------------------------------
    # Rule evaluation
    # ------------------------------------------------------------------

    def _evaluate_entry(self, spec: StrategySpec, snap) -> bool:
        """Return True if weighted entry rules pass the minimum score threshold."""
        if not spec.entry_rules:
            return False

        total_weight = 0.0
        passing_weight = 0.0

        for rule in spec.entry_rules:
            total_weight += rule.weight
            if evaluate_rule(rule, snap):
                passing_weight += rule.weight

        if total_weight <= 0:
            return False

        weighted_pass_rate = passing_weight / total_weight
        return weighted_pass_rate >= spec.min_score_pct

    @staticmethod
    def _check_exit_rules(exit_rules: list[ExitRule], snap) -> bool:
        """Return True if any exit rule fires."""
        for rule in exit_rules:
            # Reuse the same evaluate_rule logic (ExitRule has same fields)
            pseudo_entry = EntryRule(
                indicator=rule.indicator,
                condition=rule.condition,
                value=rule.value,
                weight=1.0,
            )
            if evaluate_rule(pseudo_entry, snap):
                return True
        return False

    # ------------------------------------------------------------------
    # Trade management helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_sl_tp(
        trade: _Trade,
        bar_high: float,
        bar_low: float,
        bar_open: float,
        bar_idx: int,
    ) -> bool:
        """Check stop-loss and take-profit using intra-bar high/low.

        Returns True if the trade was closed.
        """
        if trade.direction == "long":
            # SL hit?
            if bar_low <= trade.sl_price:
                trade.exit_price = trade.sl_price
                trade.exit_bar = bar_idx
                trade.pnl_pct = (trade.sl_price - trade.entry_price) / trade.entry_price
                trade.closed = True
                return True
            # TP hit?
            if bar_high >= trade.tp_price:
                trade.exit_price = trade.tp_price
                trade.exit_bar = bar_idx
                trade.pnl_pct = (trade.tp_price - trade.entry_price) / trade.entry_price
                trade.closed = True
                return True
        else:  # short
            # SL hit? (price goes up)
            if bar_high >= trade.sl_price:
                trade.exit_price = trade.sl_price
                trade.exit_bar = bar_idx
                trade.pnl_pct = (trade.entry_price - trade.sl_price) / trade.entry_price
                trade.closed = True
                return True
            # TP hit? (price goes down)
            if bar_low <= trade.tp_price:
                trade.exit_price = trade.tp_price
                trade.exit_bar = bar_idx
                trade.pnl_pct = (trade.entry_price - trade.tp_price) / trade.entry_price
                trade.closed = True
                return True

        return False

    @staticmethod
    def _close_trade(trade: _Trade, price: float, bar_idx: int) -> None:
        """Close a trade at the given price (exit rule or end-of-data)."""
        trade.exit_price = price
        trade.exit_bar = bar_idx
        if trade.direction == "long":
            trade.pnl_pct = (price - trade.entry_price) / trade.entry_price
        else:
            trade.pnl_pct = (trade.entry_price - price) / trade.entry_price
        trade.closed = True

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_stats(trades: list[_Trade], signals_generated: int) -> dict:
        """Compute summary statistics from completed trades."""
        total = len(trades)
        if total == 0:
            return {
                "total_trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
                "total_pnl_pct": 0.0,
                "avg_pnl_pct": 0.0,
                "max_drawdown_pct": 0.0,
                "sharpe": 0.0,
                "profit_factor": 0.0,
                "avg_duration_bars": 0.0,
                "signals_generated": signals_generated,
            }

        returns = [t.pnl_pct for t in trades]
        wins = sum(1 for r in returns if r > 0)
        losses = total - wins

        gross_profit = sum(r for r in returns if r > 0)
        gross_loss = abs(sum(r for r in returns if r <= 0))

        # Profit factor
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (
            float("inf") if gross_profit > 0 else 0.0
        )

        # Max drawdown (equity curve based)
        equity = 1.0
        peak = 1.0
        max_dd = 0.0
        for r in returns:
            equity *= (1.0 + r)
            if equity > peak:
                peak = equity
            dd = (peak - equity) / peak if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd

        # Simplified annualised Sharpe: mean / std * sqrt(252)
        mean_ret = sum(returns) / total
        if total > 1:
            variance = sum((r - mean_ret) ** 2 for r in returns) / (total - 1)
            std_ret = math.sqrt(variance)
        else:
            std_ret = 0.0
        sharpe = (mean_ret / std_ret * math.sqrt(252)) if std_ret > 0 else 0.0

        # Average duration in bars
        durations = [t.exit_bar - t.entry_bar for t in trades if t.exit_bar >= t.entry_bar]
        avg_duration = sum(durations) / len(durations) if durations else 0.0

        return {
            "total_trades": total,
            "wins": wins,
            "losses": losses,
            "win_rate": wins / total if total > 0 else 0.0,
            "total_pnl_pct": sum(returns),
            "avg_pnl_pct": mean_ret,
            "max_drawdown_pct": max_dd,
            "sharpe": sharpe,
            "profit_factor": profit_factor,
            "avg_duration_bars": avg_duration,
            "signals_generated": signals_generated,
        }


# ======================================================================
# Module-level rule evaluator (usable standalone)
# ======================================================================

def evaluate_rule(rule: EntryRule, snap) -> bool:
    """Evaluate a single EntryRule against an IndicatorSnapshot.

    Args:
        rule: The entry rule specifying indicator, condition, and threshold.
        snap: An IndicatorSnapshot from market.technical_suite.compute_all().

    Returns:
        True if the condition is satisfied, False otherwise.
    """
    value = _resolve_indicator(rule.indicator, snap)
    if value is None:
        return False

    return _apply_condition(rule.condition, value, rule.value)


# ── Indicator resolution ──────────────────────────────────────────────

def _resolve_indicator(name: str, snap) -> float | None:
    """Map an indicator name to a numeric value from the snapshot.

    Computed metrics (bb_width, bb_pct_b, bb_squeeze, atr_pct) are derived
    from raw snapshot fields; they are NOT stored on the snapshot itself.
    """
    # --- Direct snapshot fields ---
    if name == "rsi":
        return snap.rsi
    if name == "macd_hist":
        return snap.macd_hist
    if name == "macd_line":
        return snap.macd_line
    if name == "adx":
        return snap.adx
    if name == "cci":
        return snap.cci
    if name in ("stoch_rsi", "stoch_rsi_k"):
        return snap.stoch_rsi_k
    if name == "stoch_rsi_d":
        return snap.stoch_rsi_d
    if name == "rvol":
        return snap.rvol
    if name == "trend_score":
        return snap.trend_score
    if name == "momentum_score":
        return snap.momentum_score

    # --- EMA crosses (derived) ---
    if name == "ema_cross":
        return 1.0 if snap.ema9 > snap.ema20 else -1.0
    if name == "ema_cross_50":
        return 1.0 if snap.ema20 > snap.ema50 else -1.0

    # --- SuperTrend ---
    if name == "supertrend":
        return float(snap.supertrend_direction)

    # --- DI difference ---
    if name == "di_diff":
        return snap.di_plus - snap.di_minus

    # --- Bollinger-derived metrics ---
    if name == "bb_position":
        spread = snap.bb_upper - snap.bb_lower
        if spread > 0:
            return (snap.close - snap.bb_lower) / spread
        return 0.5

    if name == "bb_squeeze":
        if snap.bb_upper < snap.kc_upper and snap.bb_lower > snap.kc_lower:
            return 1.0
        return 0.0

    if name == "bb_width":
        if snap.bb_mid > 0:
            return (snap.bb_upper - snap.bb_lower) / snap.bb_mid
        return 0.0

    # --- ATR as percentage of price ---
    if name == "atr_pct":
        if snap.close > 0:
            return snap.atr / snap.close
        return 0.0

    # --- OBV trend (normalised distance from OBV EMA) ---
    if name == "obv_trend":
        return (snap.obv - snap.obv_ema) / (abs(snap.obv_ema) + 1e-6)

    # --- VWAP position (relative distance) ---
    if name == "vwap_position":
        if snap.vwap > 0:
            return (snap.close - snap.vwap) / snap.vwap
        return 0.0

    # --- Signal count from regime vote ---
    if name == "signal_count":
        if isinstance(snap.regime_vote, dict):
            return float(snap.regime_vote.get("bullish", 0))
        return 0.0

    log.warning("Unknown indicator '%s' — rule will not pass", name)
    return None


# ── Condition application ─────────────────────────────────────────────

def _apply_condition(condition: str, actual: float, threshold: float) -> bool:
    """Apply a comparison condition.

    For cross_above / cross_below we approximate with gt / lt since we
    only have a single snapshot (no previous-bar state).
    """
    if condition == "gt" or condition == "cross_above":
        return actual > threshold
    if condition == "lt" or condition == "cross_below":
        return actual < threshold
    if condition == "gte":
        return actual >= threshold
    if condition == "lte":
        return actual <= threshold
    if condition == "eq":
        return math.isclose(actual, threshold, rel_tol=1e-6)

    log.warning("Unknown condition '%s' — treating as False", condition)
    return False
