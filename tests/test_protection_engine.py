"""Tests for risk/protection_engine.py — 5-layer protection."""
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock
import pytest
from risk.protection_engine import ProtectionEngine


def make_portfolio(dd=0.0, halted=False):
    p = MagicMock()
    p.drawdown = dd
    p.halted = halted
    p.total_value = 200.0
    p.starting = 200.0
    return p


@pytest.fixture
def engine():
    return ProtectionEngine(brain=None, vol_estimator=None)


class TestProtectionEngine:
    def test_all_pass_clean_state(self, engine):
        """All layers pass with clean state."""
        portfolio = make_portfolio(dd=0.01)
        result = engine.check_new_entry("ETH-USD", portfolio)
        assert result.allowed
        assert result.failed_layer == ""
        assert result.layers_checked == 5

    def test_max_drawdown_blocks(self, engine):
        """Layer 1: Blocks when drawdown exceeds threshold."""
        portfolio = make_portfolio(dd=0.09)  # 9% > 8% limit
        result = engine.check_new_entry("ETH-USD", portfolio)
        assert not result.allowed
        assert result.failed_layer == "max_drawdown"
        assert "drawdown" in result.reason

    def test_stoploss_guard_blocks(self, engine):
        """Layer 2: Blocks when SL rate is too high."""
        # Record 5 SL closes
        for _ in range(5):
            engine.record_trade_close({"reason": "STOP_LOSS"})

        portfolio = make_portfolio(dd=0.01)
        result = engine.check_new_entry("ETH-USD", portfolio)
        assert not result.allowed
        assert result.failed_layer == "stoploss_guard"

    def test_stoploss_guard_passes_with_mixed_exits(self, engine):
        """Layer 2: Passes when SL rate is below threshold."""
        engine.record_trade_close({"reason": "STOP_LOSS"})
        engine.record_trade_close({"reason": "TAKE_PROFIT"})
        engine.record_trade_close({"reason": "TAKE_PROFIT"})
        engine.record_trade_close({"reason": "TAKE_PROFIT"})
        engine.record_trade_close({"reason": "TAKE_PROFIT"})

        # Disable cooldown for this test (we're testing SL rate, not cooldown)
        engine.COOLDOWN_MINUTES = 0

        portfolio = make_portfolio(dd=0.01)
        result = engine.check_new_entry("ETH-USD", portfolio)
        assert result.allowed  # SL rate 20% < 70%

    def test_quarantine_blocks(self):
        """Layer 3: Blocks when brain says pair is quarantined."""
        brain = MagicMock()
        brain.is_quarantined.return_value = (True, "3 consecutive losses")
        engine = ProtectionEngine(brain=brain)

        portfolio = make_portfolio(dd=0.01)
        result = engine.check_new_entry("ETH-USD", portfolio)
        assert not result.allowed
        assert result.failed_layer == "quarantine"

    def test_cooldown_blocks(self, engine):
        """Layer 4: Blocks within cooldown period after last close."""
        engine.record_trade_close({"reason": "TAKE_PROFIT"})
        # Immediately try to enter — should be blocked
        portfolio = make_portfolio(dd=0.01)
        result = engine.check_new_entry("ETH-USD", portfolio)
        assert not result.allowed
        assert result.failed_layer == "cooldown"

    def test_frequency_limit_blocks(self, engine):
        """Layer 5: Blocks when too many trades opened recently."""
        for _ in range(10):
            engine.record_trade_open()

        portfolio = make_portfolio(dd=0.01)
        result = engine.check_new_entry("ETH-USD", portfolio)
        assert not result.allowed
        assert result.failed_layer == "frequency_limit"

    def test_first_failure_semantics(self):
        """First failing layer is reported, not the last."""
        brain = MagicMock()
        brain.is_quarantined.return_value = (False, "")
        engine = ProtectionEngine(brain=brain)

        # Both DD and frequency should fail
        portfolio = make_portfolio(dd=0.15)  # Layer 1 fails
        for _ in range(10):
            engine.record_trade_open()  # Layer 5 also fails

        result = engine.check_new_entry("ETH-USD", portfolio)
        assert not result.allowed
        assert result.failed_layer == "max_drawdown"  # First failure wins

    def test_stats(self, engine):
        portfolio = make_portfolio(dd=0.01)
        engine.check_new_entry("ETH-USD", portfolio)
        s = engine.stats()
        assert s["total_checks"] == 1
        assert "blocks_by_layer" in s

    def test_all_reasons_populated(self, engine):
        """All 5 layers produce results regardless of pass/fail."""
        portfolio = make_portfolio(dd=0.01)
        result = engine.check_new_entry("ETH-USD", portfolio)
        assert len(result.all_reasons) == 5
