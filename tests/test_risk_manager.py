"""
Tests for RiskManager.

Validates circuit breakers, position sizing, correlation filter,
drawdown halt, and daily reset behaviour.
"""
from __future__ import annotations

import pytest
from unittest.mock import patch

from risk.manager import RiskManager
from config.settings import settings


@pytest.fixture
def rm():
    """Fresh RiskManager with £10,000 starting portfolio."""
    return RiskManager(starting_portfolio_value=10_000.0)


# ─────────────────────────────────────────────────────────────────────────────
# Approve trade — basic gates
# ─────────────────────────────────────────────────────────────────────────────

def test_approve_valid_trade(rm):
    """A clean trade with no constraints should be approved."""
    approved, reason, size = rm.approve_trade(
        signal=1, pair="BTC-USD", atr=500.0, open_positions={}
    )
    assert approved, f"Expected approval but got: {reason}"
    assert size > 0


def test_reject_when_trading_halted(rm):
    """No trade should be approved when trading is halted."""
    rm.trading_halted = True
    rm.halt_reason = "Test halt"
    approved, reason, size = rm.approve_trade(
        signal=1, pair="BTC-USD", atr=500.0, open_positions={}
    )
    assert not approved
    assert size == 0.0
    assert "halted" in reason.lower()


def test_reject_max_positions_reached(rm):
    """Reject if open position count equals max."""
    fake_positions = {f"PAIR{i}-USD": {} for i in range(settings.max_open_positions)}
    approved, reason, size = rm.approve_trade(
        signal=1, pair="BTC-USD", atr=500.0, open_positions=fake_positions
    )
    assert not approved
    assert "Max open positions" in reason


def test_reject_duplicate_pair(rm):
    """Reject if already in a position for the same pair."""
    approved, reason, size = rm.approve_trade(
        signal=1, pair="BTC-USD", atr=500.0, open_positions={"BTC-USD": {"side": 1}}
    )
    assert not approved
    assert "open position" in reason.lower()


def test_reject_zero_atr(rm):
    """Zero ATR should result in rejected trade (cannot size)."""
    approved, reason, size = rm.approve_trade(
        signal=1, pair="BTC-USD", atr=0.0, open_positions={}
    )
    assert not approved
    assert size == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Daily loss circuit breaker
# ─────────────────────────────────────────────────────────────────────────────

def test_daily_loss_limit_triggers(rm):
    """Trading should halt after daily loss exceeds threshold."""
    portfolio = rm.portfolio_value
    loss = portfolio * settings.max_daily_loss_percent * 1.1  # 10% over limit
    with patch.object(rm._alerter, "send_risk_alert"):
        rm.update_daily_pnl(-loss)
    assert rm.trading_halted
    assert "Daily loss" in rm.halt_reason


def test_daily_loss_below_threshold_does_not_halt(rm):
    """Small loss below threshold should not halt trading."""
    loss = rm.portfolio_value * settings.max_daily_loss_percent * 0.5  # Half the limit
    rm.update_daily_pnl(-loss)
    assert not rm.trading_halted


def test_daily_pnl_resets_on_new_day(rm):
    """Daily P&L counter and halt should reset at midnight."""
    with patch.object(rm._alerter, "send_risk_alert"):
        rm.update_daily_pnl(-(rm.portfolio_value * 0.05))
    assert rm.trading_halted

    # Simulate new day
    rm.daily_pnl_reset_date = "2020-01-01"  # Force stale date
    rm._maybe_reset_daily_pnl()
    assert not rm.trading_halted
    assert rm.daily_pnl == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Drawdown circuit breaker
# ─────────────────────────────────────────────────────────────────────────────

def test_drawdown_halt_triggers(rm):
    """Trading should halt when drawdown exceeds max_acceptable_drawdown."""
    loss = rm.portfolio_value * (settings.max_acceptable_drawdown + 0.01)
    with patch("config.settings.settings.override_drawdown_halt", False):
        with patch.object(rm._alerter, "send_risk_alert"):
            rm.update_daily_pnl(-loss)
    # Drawdown halt may take precedence
    assert rm.trading_halted


def test_position_size_never_exceeds_max(rm):
    """Position size must never exceed max_position_size_percent of portfolio."""
    _, _, size = rm.approve_trade(signal=1, pair="BTC-USD", atr=500.0, open_positions={})
    max_allowed = rm.portfolio_value * settings.max_position_size_percent
    assert size <= max_allowed, f"Size ${size:.2f} exceeds max ${max_allowed:.2f}"


# ─────────────────────────────────────────────────────────────────────────────
# Correlation filter
# ─────────────────────────────────────────────────────────────────────────────

def test_correlation_filter_blocks_btc_when_eth_long(rm):
    """Should not allow long BTC when already long ETH (correlated)."""
    open_positions = {"ETH-USD": {"side": 1}}
    approved, reason, _ = rm.approve_trade(
        signal=1, pair="BTC-USD", atr=500.0, open_positions=open_positions
    )
    assert not approved
    assert "correlation" in reason.lower()


def test_correlation_filter_allows_btc_short_when_eth_long(rm):
    """Should allow shorting BTC even if long ETH (opposite directions)."""
    open_positions = {"ETH-USD": {"side": 1}}
    approved, reason, _ = rm.approve_trade(
        signal=-1, pair="BTC-USD", atr=500.0, open_positions=open_positions
    )
    # Short BTC + long ETH is allowed (not the same direction)
    assert approved, f"Expected short BTC to be allowed. Got: {reason}"


# ─────────────────────────────────────────────────────────────────────────────
# Risk report
# ─────────────────────────────────────────────────────────────────────────────

def test_get_risk_report_structure(rm):
    report = rm.get_risk_report()
    required_keys = {"portfolio_value", "high_water_mark", "daily_pnl",
                     "current_drawdown_pct", "trading_halted", "halt_reason"}
    assert required_keys.issubset(set(report.keys()))


def test_high_water_mark_updates_on_profit(rm):
    """High-water mark should increase when portfolio value rises."""
    original_hwm = rm.high_water_mark
    rm.update_daily_pnl(1000.0)  # Gain
    assert rm.high_water_mark > original_hwm
