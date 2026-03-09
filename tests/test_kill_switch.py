"""Tests for risk/kill_switch.py — 5-trigger kill switch with paper/live modes."""
import os
import time
import tempfile
from datetime import datetime, timezone
from unittest.mock import MagicMock, PropertyMock
import pytest
from risk.kill_switch import KillSwitch, KILL_FILE


def make_portfolio(value=200.0):
    p = MagicMock()
    type(p).total_value = PropertyMock(return_value=value)
    type(p).open_positions = PropertyMock(return_value=[])
    p.halted = False
    p.halt_reason = ""
    return p


@pytest.fixture
def ks():
    """Default kill switch in LIVE mode for testing hard kills."""
    portfolio = make_portfolio()
    k = KillSwitch(portfolio, feed=None, vol_estimator=None,
                    ledger=None, paper_mode=False)
    yield k
    k.stop()


@pytest.fixture
def paper_ks():
    """Kill switch in PAPER mode — log + pause, no halt."""
    portfolio = make_portfolio()
    k = KillSwitch(portfolio, feed=None, vol_estimator=None,
                    ledger=None, paper_mode=True)
    yield k
    k.stop()


class TestKillSwitch:
    def test_not_fired_initially(self, ks):
        assert not ks.is_fired
        assert ks.trigger is None

    def test_fire_idempotent(self, ks):
        """Firing twice only records the first trigger."""
        ks._fire("test1", "first reason")
        ks._fire("test2", "second reason")

        assert ks.is_fired
        assert ks.trigger.trigger == "test1"
        assert ks.trigger.reason == "first reason"

    def test_slippage_anomaly_trigger(self, ks):
        """3 slippage anomalies within 10 min fires the switch."""
        for i in range(3):
            ks.report_slippage_anomaly("ETH-USD", 50.0, 5.0)

        assert ks.is_fired
        assert ks.trigger.trigger == "slippage_anomaly"

    def test_slippage_below_threshold_no_fire(self, ks):
        """2 anomalies (below threshold) don't fire."""
        ks.report_slippage_anomaly("ETH-USD", 50.0, 5.0)
        ks.report_slippage_anomaly("ETH-USD", 50.0, 5.0)
        assert not ks.is_fired

    def test_connectivity_trigger(self, ks):
        """Low connectivity score fires the switch."""
        feed = MagicMock()
        feed.connectivity_score.return_value = 0.05
        ks._feed = feed

        ks._check_all_triggers()
        assert ks.is_fired
        assert ks.trigger.trigger == "connectivity_degradation"

    def test_rapid_loss_trigger(self, ks):
        """5%+ loss in 30 minutes fires the switch."""
        now = datetime.now(timezone.utc)
        from datetime import timedelta
        ks._value_history.append({"value": 200.0, "ts": now - timedelta(minutes=5)})
        ks._value_history.append({"value": 195.0, "ts": now - timedelta(minutes=3)})
        ks._value_history.append({"value": 188.0, "ts": now})  # -6% from 200

        ks._check_rapid_loss(now)
        assert ks.is_fired
        assert ks.trigger.trigger == "rapid_loss"

    def test_manual_kill_file(self, ks):
        """Touch data/KILL_SWITCH fires immediately."""
        os.makedirs("data", exist_ok=True)
        try:
            with open(KILL_FILE, "w") as f:
                f.write("manual kill")
            ks._check_all_triggers()
            assert ks.is_fired
            assert ks.trigger.trigger == "manual_kill_file"
        finally:
            if os.path.exists(KILL_FILE):
                os.remove(KILL_FILE)

    def test_vol_shock_trigger(self):
        """Extreme volatility fires when vol exceeds baseline × multiplier."""
        pos = MagicMock()
        pos.pair = "ETH-USD"
        portfolio = make_portfolio()
        type(portfolio).open_positions = PropertyMock(return_value=[pos])

        vol = MagicMock()
        vol.is_ready.return_value = True
        vol.get_hourly_vol.return_value = 0.08    # 8%
        vol.get_baseline_vol.return_value = 0.01   # 1% baseline → 8x = fires
        ks = KillSwitch(portfolio, vol_estimator=vol, paper_mode=False)

        ks._check_vol_shock()
        assert ks.is_fired
        assert ks.trigger.trigger == "vol_shock"

    def test_vol_shock_no_fire_normal_vol(self):
        """Vol shock doesn't fire if vol is within baseline multiplier."""
        pos = MagicMock()
        pos.pair = "IRYS-USD"
        portfolio = make_portfolio()
        type(portfolio).open_positions = PropertyMock(return_value=[pos])

        vol = MagicMock()
        vol.is_ready.return_value = True
        vol.get_hourly_vol.return_value = 0.12    # 12% hourly — high but normal for micro-cap
        vol.get_baseline_vol.return_value = 0.04   # 4% baseline → 3x ratio (under 5x threshold)
        ks = KillSwitch(portfolio, vol_estimator=vol, paper_mode=False)

        ks._check_vol_shock()
        assert not ks.is_fired

    def test_vol_shock_no_fire_without_position(self, ks):
        """Vol shock on a pair we don't hold doesn't fire."""
        vol = MagicMock()
        vol.is_ready.return_value = True
        vol.get_hourly_vol.return_value = 0.10
        vol.get_baseline_vol.return_value = 0.01
        ks._vol_estimator = vol

        ks._check_vol_shock()
        assert not ks.is_fired

    def test_fire_closes_positions(self):
        """Kill switch (live mode) closes all open positions."""
        portfolio = make_portfolio()
        feed = MagicMock()
        ks = KillSwitch(portfolio, feed=feed, paper_mode=False)

        ks._fire("test", "test reason")
        portfolio.close_all.assert_called_once()

    def test_fire_halts_portfolio(self):
        """Kill switch (live mode) halts the portfolio."""
        portfolio = make_portfolio()
        ks = KillSwitch(portfolio, paper_mode=False)

        ks._fire("test", "reason")
        assert portfolio.halted

    def test_stats(self, ks):
        s = ks.stats()
        assert s["fired"] is False
        assert s["trigger"] is None

    def test_stats_after_fire(self, ks):
        ks._fire("test", "reason")
        s = ks.stats()
        assert s["fired"] is True
        assert s["trigger"] == "test"

    def test_ledger_records_fire(self):
        """Kill switch records event in ledger when fired (live mode)."""
        ledger = MagicMock()
        portfolio = make_portfolio()
        ks = KillSwitch(portfolio, ledger=ledger, paper_mode=False)

        ks._fire("test", "reason")
        ledger.record.assert_called_once_with("kill_switch", data={
            "trigger": "test", "reason": "reason",
        })


class TestKillSwitchPaperMode:
    """Paper mode: log + pause, auto-reset, never close positions."""

    def test_paper_fire_does_not_close_positions(self, paper_ks):
        """Paper mode does NOT close positions."""
        portfolio = paper_ks._portfolio
        paper_ks._fire("vol_shock", "test vol spike")
        portfolio.close_all.assert_not_called()

    def test_paper_fire_does_not_halt_portfolio(self, paper_ks):
        """Paper mode does NOT permanently halt the portfolio."""
        paper_ks._fire("connectivity_degradation", "score 0.05")
        assert not paper_ks._portfolio.halted

    def test_paper_fire_sets_fired_flag(self, paper_ks):
        """Paper mode still sets the fired flag (pauses new entries)."""
        paper_ks._fire("vol_shock", "test")
        assert paper_ks.is_fired

    def test_paper_auto_reset(self, paper_ks):
        """Paper mode auto-resets after pause period."""
        paper_ks.PAPER_PAUSE_SECONDS = 1  # 1 second for testing
        paper_ks._fire("vol_shock", "test spike")
        assert paper_ks.is_fired
        time.sleep(1.5)
        assert not paper_ks.is_fired  # Auto-reset

    def test_paper_records_event(self, paper_ks):
        """Paper mode records event in paper_events list."""
        paper_ks._fire("connectivity_degradation", "score 0.08")
        assert len(paper_ks._paper_events) == 1
        assert paper_ks._paper_events[0]["trigger"] == "connectivity_degradation"

    def test_paper_manual_kill_still_halts(self):
        """Manual kill file always causes real halt, even in paper mode."""
        portfolio = make_portfolio()
        ks = KillSwitch(portfolio, paper_mode=True)
        ks._fire("manual_kill_file", "manual kill")
        assert ks.is_fired
        assert portfolio.halted  # Manual kill = real halt

    def test_paper_ledger_uses_paper_event_type(self):
        """Paper mode uses 'kill_switch_paper' event type in ledger."""
        ledger = MagicMock()
        portfolio = make_portfolio()
        ks = KillSwitch(portfolio, ledger=ledger, paper_mode=True)
        ks._fire("vol_shock", "test")
        ledger.record.assert_called_once_with("kill_switch_paper", data={
            "trigger": "vol_shock", "reason": "test",
            "action": "pause_30min",
        })
