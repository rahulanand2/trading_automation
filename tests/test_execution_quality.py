"""Tests for execution/execution_quality.py — spread-aware sizing, slippage."""
from unittest.mock import MagicMock
import pytest
from execution.execution_quality import ExecutionQualityMonitor


@pytest.fixture
def eq():
    return ExecutionQualityMonitor(vol_estimator=None, kill_switch=None)


class TestExecutionQualityMonitor:
    def test_no_penalty_below_threshold(self, eq):
        """No size reduction when spread is narrow."""
        size = eq.compute_position_size("ETH-USD", 20.0, spread_bps=5.0)
        assert size == 20.0

    def test_penalty_above_threshold(self, eq):
        """Size reduced when spread is wide."""
        size = eq.compute_position_size("ETH-USD", 20.0, spread_bps=30.0)
        assert size < 20.0

    def test_penalty_capped(self, eq):
        """Size reduction capped at SPREAD_MAX_PENALTY."""
        size = eq.compute_position_size("ETH-USD", 20.0, spread_bps=100.0)
        assert size >= 20.0 * (1 - eq.SPREAD_MAX_PENALTY)

    def test_minimum_size(self, eq):
        """Size never goes below 5.0 GBP."""
        size = eq.compute_position_size("ETH-USD", 6.0, spread_bps=100.0)
        assert size >= 5.0

    def test_record_entry_slippage(self, eq):
        """Slippage is tracked correctly."""
        eq.record_entry("ETH-USD", 2000.0, 2001.0, direction=1)
        metrics = eq.get_metrics("ETH-USD")
        assert metrics.fill_count == 1
        assert metrics.avg_slippage_bps > 0

    def test_no_anomaly_with_normal_slippage(self, eq):
        """No anomaly when slippage is consistent."""
        for _ in range(10):
            eq.record_entry("ETH-USD", 2000.0, 2000.5, direction=1)
        metrics = eq.get_metrics("ETH-USD")
        assert not metrics.has_anomaly

    def test_anomaly_with_spike(self, eq):
        """Anomaly detected when slippage spikes."""
        # Build baseline
        for _ in range(10):
            eq.record_entry("ETH-USD", 2000.0, 2000.10, direction=1)  # ~0.5bps
        # Big slippage spike
        eq.record_entry("ETH-USD", 2000.0, 2010.0, direction=1)  # ~50bps

        metrics = eq.get_metrics("ETH-USD")
        assert metrics.has_anomaly

    def test_anomaly_notifies_kill_switch(self):
        """Kill switch is notified of slippage anomalies."""
        ks = MagicMock()
        eq = ExecutionQualityMonitor(kill_switch=ks)

        # Build baseline
        for _ in range(10):
            eq.record_entry("ETH-USD", 2000.0, 2000.10, direction=1)
        # Spike
        eq.record_entry("ETH-USD", 2000.0, 2010.0, direction=1)

        ks.report_slippage_anomaly.assert_called()

    def test_summary(self, eq):
        eq.record_entry("ETH-USD", 100.0, 100.05, 1)
        s = eq.summary()
        assert "ETH-USD" in s
        assert s["total_anomalies"] == 0

    def test_metrics_empty_pair(self, eq):
        m = eq.get_metrics("UNKNOWN")
        assert m.fill_count == 0
        assert m.avg_slippage_bps == 0.0
        assert not m.has_anomaly

    def test_spread_penalty_at_threshold(self, eq):
        """Exactly at threshold → no penalty."""
        size = eq.compute_position_size("X", 20.0, spread_bps=15.0)
        assert size == 20.0
