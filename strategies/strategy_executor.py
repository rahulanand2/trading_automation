"""Live execution decision engine for StrategySpec evaluation.

Converts a StrategySpec's declarative rules into an ExecutionDecision by
evaluating entry/exit rules against the current IndicatorSnapshot from
market.technical_suite.

This is the live counterpart of strategy_backtester.py — the backtester
simulates trades over history, this module makes a single go/no-go
decision at the current moment.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from strategies.strategy_spec import StrategySpec, EntryRule, ExitRule

log = logging.getLogger("strategy_executor")


# ======================================================================
# Data structures
# ======================================================================

@dataclass
class ExecutionDecision:
    """Result of evaluating a StrategySpec against the current market state."""

    should_enter: bool = False
    direction: int = 0         # +1 long, -1 short
    size_pct: float = 0.01     # portfolio fraction
    stop_loss_pct: float = 0.03
    take_profit_pct: float = 0.09
    strategy_id: str = ""
    strategy_name: str = ""
    confidence: float = 0.0    # weighted pass rate (0.0–1.0)
    reason: str = ""


# ======================================================================
# Indicator resolution
# ======================================================================

def _get_indicator_value(indicator: str, snap) -> float | None:
    """Map an indicator name to a numeric value from the IndicatorSnapshot.

    Computed metrics (bb_width, bb_pct_b, bb_squeeze, atr_pct) are derived
    from raw snapshot fields — they are NOT stored on the snapshot itself.

    Field mappings follow IndicatorSnapshot from market.technical_suite:
      - supertrend_direction (NOT supertrend_dir)
      - stoch_rsi_k, stoch_rsi_d (NOT stoch_k, stoch_d)
      - obv_ema (NOT obv_ema20)
    """
    # --- Direct snapshot fields ---
    if indicator == "rsi":
        return snap.rsi
    if indicator == "macd_hist":
        return snap.macd_hist
    if indicator == "macd_line":
        return snap.macd_line
    if indicator == "adx":
        return snap.adx
    if indicator == "cci":
        return snap.cci
    if indicator in ("stoch_rsi", "stoch_rsi_k"):
        return snap.stoch_rsi_k
    if indicator == "stoch_rsi_d":
        return snap.stoch_rsi_d
    if indicator == "rvol":
        return snap.rvol
    if indicator == "trend_score":
        return snap.trend_score
    if indicator == "momentum_score":
        return snap.momentum_score

    # --- EMA crosses (derived) ---
    if indicator == "ema_cross":
        return 1.0 if snap.ema9 > snap.ema20 else -1.0
    if indicator == "ema_cross_50":
        return 1.0 if snap.ema20 > snap.ema50 else -1.0

    # --- SuperTrend ---
    if indicator == "supertrend":
        return float(snap.supertrend_direction)

    # --- DI difference ---
    if indicator == "di_diff":
        return snap.di_plus - snap.di_minus

    # --- Bollinger-derived metrics (computed from raw fields) ---
    if indicator == "bb_position":
        spread = snap.bb_upper - snap.bb_lower
        if spread > 0:
            return (snap.close - snap.bb_lower) / spread
        return 0.5

    if indicator == "bb_squeeze":
        if snap.bb_upper < snap.kc_upper and snap.bb_lower > snap.kc_lower:
            return 1.0
        return 0.0

    if indicator == "bb_width":
        if snap.bb_mid > 0:
            return (snap.bb_upper - snap.bb_lower) / snap.bb_mid
        return 0.0

    # --- ATR as percentage of price (computed from raw fields) ---
    if indicator == "atr_pct":
        if snap.close > 0:
            return snap.atr / snap.close
        return 0.0

    # --- OBV trend (normalised distance from OBV EMA) ---
    if indicator == "obv_trend":
        return (snap.obv - snap.obv_ema) / (abs(snap.obv_ema) + 1e-6)

    # --- VWAP position (relative distance) ---
    if indicator == "vwap_position":
        if snap.vwap > 0:
            return (snap.close - snap.vwap) / snap.vwap
        return 0.0

    # --- Signal count from regime vote ---
    if indicator == "signal_count":
        if isinstance(snap.regime_vote, dict):
            return float(snap.regime_vote.get("bullish", 0))
        return 0.0

    log.warning("Unknown indicator '%s' — skipping rule", indicator)
    return None


# ======================================================================
# Condition evaluation
# ======================================================================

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


# ======================================================================
# Main executor
# ======================================================================

class StrategyExecutor:
    """Evaluates StrategySpec rules against live IndicatorSnapshots."""

    def __init__(self) -> None:
        pass

    def evaluate(
        self,
        spec: StrategySpec,
        snap,
        regime: str = "",
    ) -> ExecutionDecision:
        """Evaluate all entry rules and produce an ExecutionDecision.

        Args:
            spec:   Declarative strategy specification.
            snap:   IndicatorSnapshot from market.technical_suite.compute_all().
            regime: Current market regime (e.g. "BULL_TREND"). Used for logging
                    context but not for filtering — the caller should pre-filter
                    by regime_targets before calling evaluate.

        Returns:
            ExecutionDecision with should_enter, direction, sizing, and confidence.
        """
        decision = ExecutionDecision(
            strategy_id=spec.id,
            strategy_name=spec.name,
        )

        if not spec.entry_rules:
            decision.reason = "no entry rules defined"
            return decision

        # ── Evaluate all entry rules ──────────────────────────────────
        total_weight = 0.0
        passing_weight = 0.0
        passing_rules: list[str] = []
        failing_rules: list[str] = []

        for rule in spec.entry_rules:
            total_weight += rule.weight
            value = _get_indicator_value(rule.indicator, snap)
            if value is not None and _apply_condition(rule.condition, value, rule.value):
                passing_weight += rule.weight
                passing_rules.append(rule.indicator)
            else:
                failing_rules.append(rule.indicator)

        if total_weight <= 0:
            decision.reason = "total entry rule weight is zero"
            return decision

        weighted_pass_rate = passing_weight / total_weight
        decision.confidence = weighted_pass_rate

        # ── Check minimum score threshold ─────────────────────────────
        if weighted_pass_rate < spec.min_score_pct:
            decision.reason = (
                f"score {weighted_pass_rate:.2f} < min {spec.min_score_pct:.2f} "
                f"(passed: {', '.join(passing_rules) or 'none'}; "
                f"failed: {', '.join(failing_rules) or 'none'})"
            )
            return decision

        # ── Entry signal confirmed ────────────────────────────────────
        decision.should_enter = True

        # Direction
        if spec.direction == "long":
            decision.direction = 1
        elif spec.direction == "short":
            decision.direction = -1
        else:
            # "both" — use trend_score sign to decide
            # Conservative choice: default to long if trend_score is exactly 0
            decision.direction = 1 if snap.trend_score >= 0 else -1

        # Sizing from spec
        decision.size_pct = spec.sizing.base_pct

        # Scale sizing by confidence if configured
        if spec.sizing.scale_with == "confidence":
            # Linear scale: base at min_score_pct, max at 1.0
            scale_range = 1.0 - spec.min_score_pct
            if scale_range > 0:
                scale_factor = (weighted_pass_rate - spec.min_score_pct) / scale_range
            else:
                scale_factor = 1.0
            decision.size_pct = spec.sizing.base_pct + (
                (spec.sizing.max_pct - spec.sizing.base_pct) * scale_factor
            )
        elif spec.sizing.scale_with == "atr":
            # ATR-based: smaller size when ATR is high (more volatile)
            atr_pct = _get_indicator_value("atr_pct", snap)
            if atr_pct is not None and atr_pct > 0:
                # Inverse relationship: higher vol = smaller position
                # Target risk = base_pct; actual size = target_risk / atr_pct
                raw_size = spec.sizing.base_pct / atr_pct
                decision.size_pct = min(raw_size, spec.sizing.max_pct)
            else:
                decision.size_pct = spec.sizing.base_pct

        # Clamp to max
        decision.size_pct = min(decision.size_pct, spec.sizing.max_pct)

        decision.reason = (
            f"ENTER {'LONG' if decision.direction == 1 else 'SHORT'} "
            f"score={weighted_pass_rate:.2f} "
            f"(passed: {', '.join(passing_rules)})"
        )

        log.info(
            "Strategy '%s' [%s] → %s (confidence=%.2f, regime=%s)",
            spec.name,
            spec.id[:8],
            "ENTER" if decision.should_enter else "SKIP",
            decision.confidence,
            regime or "unknown",
        )

        return decision

    def check_exit(
        self,
        spec: StrategySpec,
        snap,
        direction: int,
    ) -> bool:
        """Check whether any exit rule fires for the current position.

        Args:
            spec:      Strategy specification containing exit_rules.
            snap:      Current IndicatorSnapshot.
            direction: Position direction (+1 long, -1 short).

        Returns:
            True if ANY exit rule condition is satisfied — position should close.
        """
        for rule in spec.exit_rules:
            value = _get_indicator_value(rule.indicator, snap)
            if value is None:
                continue
            if _apply_condition(rule.condition, value, rule.value):
                log.info(
                    "Exit rule fired: %s %s %.4f (actual=%.4f, dir=%+d)",
                    rule.indicator,
                    rule.condition,
                    rule.value,
                    value,
                    direction,
                )
                return True
        return False
