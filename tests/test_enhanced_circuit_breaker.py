"""Tests for risk/enhanced_circuit_breaker.py — Multi-tier circuit breaker."""
import time
import pytest
from risk.enhanced_circuit_breaker import (
    EnhancedCircuitBreaker, BreakerState, CONSECUTIVE_LOSS_SUSPEND,
)


@pytest.fixture
def ecb():
    return EnhancedCircuitBreaker(portfolio_value=10_000.0)


class TestStateTransitions:
    def test_starts_in_normal(self, ecb):
        status = ecb.get_status()
        assert status.state == BreakerState.NORMAL
        assert status.size_multiplier == 1.0

    def test_daily_loss_triggers_halted(self, ecb):
        state = ecb.check_circuit_breakers({"daily_pnl_pct": -0.025})
        assert state == "HALTED"
        assert ecb.get_size_multiplier() == 0.0

    def test_weekly_loss_triggers_reduced(self, ecb):
        state = ecb.check_circuit_breakers({"weekly_pnl_pct": -0.06})
        assert state == "REDUCED"
        assert ecb.get_size_multiplier() == 0.50

    def test_drawdown_8pct_triggers_reduced(self, ecb):
        state = ecb.check_circuit_breakers({"drawdown_pct": 0.09})
        assert state == "REDUCED"

    def test_drawdown_12pct_triggers_capital_preservation(self, ecb):
        state = ecb.check_circuit_breakers({"drawdown_pct": 0.13})
        assert state == "CAPITAL_PRESERVATION"
        assert ecb.get_size_multiplier() == 0.0

    def test_normal_state_stays_normal(self, ecb):
        state = ecb.check_circuit_breakers({"daily_pnl_pct": -0.005})
        assert state == "NORMAL"

    def test_severity_order_capital_preservation_wins(self, ecb):
        # Both daily loss and drawdown trigger — highest severity wins
        state = ecb.check_circuit_breakers({
            "daily_pnl_pct": -0.03,
            "drawdown_pct": 0.15,
        })
        assert state == "CAPITAL_PRESERVATION"


class TestTradeAllowance:
    def test_normal_allows_trade(self, ecb):
        assert ecb.should_allow_trade({"asset_class": "crypto"}) is True

    def test_halted_blocks_trade(self, ecb):
        ecb.check_circuit_breakers({"daily_pnl_pct": -0.025})
        assert ecb.should_allow_trade({"asset_class": "crypto"}) is False

    def test_capital_preservation_blocks_trade(self, ecb):
        ecb.check_circuit_breakers({"drawdown_pct": 0.15})
        assert ecb.should_allow_trade({"asset_class": "crypto"}) is False

    def test_prediction_halt_independent(self, ecb):
        ecb.check_circuit_breakers({"prediction_budget_exhausted": True})
        # Prediction blocked
        assert ecb.should_allow_trade({"asset_class": "prediction"}) is False
        # Crypto still allowed
        assert ecb.should_allow_trade({"asset_class": "crypto"}) is True


class TestStrategySuspension:
    def test_consecutive_losses_suspend_strategy(self, ecb):
        for _ in range(CONSECUTIVE_LOSS_SUSPEND):
            ecb.record_trade_result("macd", pnl_pct=-0.005)

        assert ecb.should_allow_trade({"strategy": "macd"}) is False
        # Other strategies still allowed
        assert ecb.should_allow_trade({"strategy": "rsi"}) is True

    def test_win_breaks_consecutive_losses(self, ecb):
        ecb.record_trade_result("macd", pnl_pct=-0.005)
        ecb.record_trade_result("macd", pnl_pct=-0.005)
        ecb.record_trade_result("macd", pnl_pct=0.01)  # Win breaks streak
        ecb.record_trade_result("macd", pnl_pct=-0.005)
        assert ecb.should_allow_trade({"strategy": "macd"}) is True

    def test_single_trade_loss_flagged(self, ecb):
        action = ecb.record_trade_result("rsi", pnl_pct=-0.015)
        assert action == "KILL_TRADE"

    def test_normal_loss_not_flagged(self, ecb):
        action = ecb.record_trade_result("rsi", pnl_pct=-0.005)
        assert action is None


class TestAutoRecovery:
    def test_halted_recovers_after_cooldown(self):
        ecb = EnhancedCircuitBreaker(
            portfolio_value=10_000.0,
            halt_cooldown_s=0.1,  # 100ms for testing
        )
        ecb.check_circuit_breakers({"daily_pnl_pct": -0.025})
        assert ecb.get_status().state == BreakerState.HALTED

        time.sleep(0.15)
        ecb.check_circuit_breakers({"daily_pnl_pct": 0})
        assert ecb.get_status().state.value < BreakerState.HALTED.value

    def test_cooldown_remaining_reported(self, ecb):
        ecb.check_circuit_breakers({"daily_pnl_pct": -0.025})
        status = ecb.get_status()
        assert status.cooldown_remaining_s > 0


class TestStatusReport:
    def test_status_has_all_fields(self, ecb):
        status = ecb.get_status()
        assert hasattr(status, "state")
        assert hasattr(status, "state_name")
        assert hasattr(status, "size_multiplier")
        assert hasattr(status, "prediction_halted")
        assert hasattr(status, "suspended_strategies")

    def test_triggers_logged(self, ecb):
        ecb.check_circuit_breakers({"daily_pnl_pct": -0.025})
        status = ecb.get_status()
        assert len(status.recent_triggers) >= 1
        assert status.recent_triggers[0]["to"] == "HALTED"
