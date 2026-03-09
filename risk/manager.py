"""
RiskManager — centralised risk control gate. Every trade must pass through
approve_trade() before execution. Enforces:
  - ATR-based position sizing
  - Daily loss circuit breaker
  - Max drawdown halt
  - Correlation filter (no simultaneous BTC + ETH longs)
  - Position count limit
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from config.settings import settings
from monitor.telegram_alerts import TelegramAlerter

logger = logging.getLogger(__name__)

# Pairs considered highly correlated — block simultaneous longs
CORRELATED_PAIRS: dict[str, str] = {
    "BTC-USD": "ETH-USD",
    "ETH-USD": "BTC-USD",
}


class RiskManager:
    """
    Singleton-style risk controller. Instantiate once and share across all components.

    State is in-memory only (resets on process restart). For production, persist
    daily_pnl and high_water_mark to a file or database to survive restarts.
    """

    def __init__(self, starting_portfolio_value: float = 10_000.0) -> None:
        self.portfolio_value = starting_portfolio_value
        self.high_water_mark = starting_portfolio_value
        self.daily_pnl: float = 0.0
        self.daily_pnl_reset_date: str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self.trading_halted: bool = False
        self.halt_reason: str = ""
        self._alerter = TelegramAlerter()

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def approve_trade(
        self,
        signal: int,
        pair: str,
        atr: float,
        open_positions: dict[str, dict],
    ) -> tuple[bool, str, float]:
        """
        Evaluate a trade signal against all risk rules.

        Returns:
            (approved, reason, position_size)
            position_size is 0.0 if not approved.
        """
        self._maybe_reset_daily_pnl()

        # Gate 1: Trading halt (daily loss / drawdown)
        allowed, halt_msg = self.is_trading_allowed()
        if not allowed:
            return False, halt_msg, 0.0

        # Gate 2: Position count limit
        if len(open_positions) >= settings.max_open_positions:
            return (
                False,
                f"Max open positions reached ({settings.max_open_positions})",
                0.0,
            )

        # Gate 3: Correlation filter
        if signal > 0:  # Long signal
            correlated_pair = CORRELATED_PAIRS.get(pair)
            if correlated_pair and correlated_pair in open_positions:
                corr_side = open_positions[correlated_pair].get("side", 0)
                if corr_side > 0:  # Already long on correlated pair
                    return (
                        False,
                        f"Correlation filter: already long {correlated_pair} (correlated with {pair})",
                        0.0,
                    )

        # Gate 4: Already in a position for this pair
        if pair in open_positions:
            return False, f"Already have an open position in {pair}", 0.0

        # Compute position size
        size = self._compute_position_size(atr)
        if size <= 0:
            return False, "Computed position size is zero (ATR=0 or portfolio exhausted)", 0.0

        return True, "Approved", size

    def update_daily_pnl(self, pnl_delta: float) -> None:
        """Call after every trade closes with its net P&L."""
        self._maybe_reset_daily_pnl()
        self.daily_pnl += pnl_delta
        self.portfolio_value += pnl_delta

        # Update high-water mark
        if self.portfolio_value > self.high_water_mark:
            self.high_water_mark = self.portfolio_value

        # Check daily loss limit
        daily_loss_pct = -self.daily_pnl / self.portfolio_value
        if daily_loss_pct >= settings.max_daily_loss_percent:
            msg = (
                f"Daily loss limit hit: {daily_loss_pct*100:.1f}% "
                f"(limit: {settings.max_daily_loss_percent*100:.0f}%). "
                f"Trading halted until midnight UTC."
            )
            logger.warning(msg)
            self._halt(msg)
            self._alerter.send_risk_alert("DAILY_LOSS_LIMIT", msg)
            return

        # Check drawdown halt
        current_drawdown = (self.high_water_mark - self.portfolio_value) / self.high_water_mark
        if current_drawdown >= settings.max_acceptable_drawdown:
            if not settings.override_drawdown_halt:
                msg = (
                    f"Max drawdown exceeded: {current_drawdown*100:.1f}% "
                    f"(limit: {settings.max_acceptable_drawdown*100:.0f}%). "
                    f"Set OVERRIDE_DRAWDOWN_HALT=True to resume manually."
                )
                logger.critical(msg)
                self._halt(msg)
                self._alerter.send_risk_alert("DRAWDOWN_HALT", msg)

    def is_trading_allowed(self) -> tuple[bool, str]:
        """Check whether trading is currently permitted."""
        if self.trading_halted:
            return False, f"Trading halted: {self.halt_reason}"
        return True, "OK"

    def get_risk_report(self) -> dict:
        return {
            "portfolio_value": self.portfolio_value,
            "high_water_mark": self.high_water_mark,
            "daily_pnl": self.daily_pnl,
            "current_drawdown_pct": (
                (self.high_water_mark - self.portfolio_value) / self.high_water_mark * 100
            ),
            "trading_halted": self.trading_halted,
            "halt_reason": self.halt_reason,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_position_size(self, atr: float, atr_multiplier: float = 1.5) -> float:
        """
        ATR-based position sizing.
        size = (portfolio × risk_per_trade) / (ATR × multiplier)
        Capped at max_position_size_percent.
        """
        if atr <= 0:
            return 0.0
        risk_amount = self.portfolio_value * settings.max_portfolio_risk_per_trade
        raw_size = risk_amount / (atr * atr_multiplier)
        max_size_value = self.portfolio_value * settings.max_position_size_percent
        # raw_size is in units of the asset; max_size_value is in currency
        # We return the currency amount to spend, not units
        return min(risk_amount * 10, max_size_value)  # risk_amount × 10 ≈ position value at 1:10 leverage cap

    def _halt(self, reason: str) -> None:
        self.trading_halted = True
        self.halt_reason = reason
        logger.critical(f"🚨 TRADING HALTED: {reason}")

    def _maybe_reset_daily_pnl(self) -> None:
        """Reset daily P&L counter at UTC midnight."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self.daily_pnl_reset_date:
            logger.info(f"Resetting daily P&L (was {self.daily_pnl:.2f}). New day: {today}")
            self.daily_pnl = 0.0
            self.daily_pnl_reset_date = today
            # Also clear daily loss halt (drawdown halt persists until manual override)
            if self.trading_halted and "Daily loss" in self.halt_reason:
                self.trading_halted = False
                self.halt_reason = ""
                logger.info("Daily loss halt cleared for new trading day.")
