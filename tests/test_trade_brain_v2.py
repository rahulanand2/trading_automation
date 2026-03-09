"""Tests for execution/trade_brain.py — quarantine system (v2 upgrade)."""
import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
import pytest
from execution.trade_brain import TradeBrain, QUARANTINE_DURATION_H


@pytest.fixture
def brain():
    return TradeBrain()


class TestTradeBrainQuarantine:
    def test_no_quarantine_initially(self, brain):
        assert not brain.should_skip_pair("ETH-USD")
        quarantined, reason = brain.is_quarantined("ETH-USD")
        assert not quarantined
        assert reason == ""

    def test_quarantine_on_consecutive_losses(self, brain):
        """3 consecutive losses quarantines the pair."""
        for i in range(3):
            brain.record_trade({
                "pair": "ETH-USD", "pnl_gbp": -1.0, "pnl_pct": -0.01,
                "strategy": "test", "regime": "BEAR", "reason": "STOP_LOSS",
                "duration_min": 10, "entry_price": 2000, "exit_price": 1980,
                "opened_at": datetime.now(timezone.utc).isoformat(),
            })

        assert brain.should_skip_pair("ETH-USD")
        quarantined, reason = brain.is_quarantined("ETH-USD")
        assert quarantined
        assert "consecutive losses" in reason

    def test_quarantine_auto_expires(self, brain):
        """Quarantine expires after QUARANTINE_DURATION_H hours."""
        # Manually set quarantine with past expiry
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        brain._quarantine["ETH-USD"] = {
            "reason": "test", "until": past, "losses": 3,
        }

        # Should auto-clear on check
        assert not brain.should_skip_pair("ETH-USD")

    def test_ev_based_quarantine(self, brain):
        """EV-based quarantine: negative EV AND low win rate over 5+ trades.
        Uses alternating W/L pattern to avoid consecutive loss quarantine."""
        # Raise consecutive loss threshold so it doesn't fire first
        brain.QUARANTINE_LOSS_STREAK = 99

        # 5 trades: 1 win, 4 losses → WR=20%, negative EV
        # Interleave to avoid consecutive loss trigger
        brain.record_trade({
            "pair": "BAD-USD", "pnl_gbp": 0.5, "pnl_pct": 0.01,
            "strategy": "test", "regime": "BEAR", "reason": "TP",
            "duration_min": 10, "entry_price": 100, "exit_price": 101,
            "opened_at": datetime.now(timezone.utc).isoformat(),
        })
        for _ in range(4):
            brain.record_trade({
                "pair": "BAD-USD", "pnl_gbp": -1.0, "pnl_pct": -0.01,
                "strategy": "test", "regime": "BEAR", "reason": "SL",
                "duration_min": 10, "entry_price": 100, "exit_price": 99,
                "opened_at": datetime.now(timezone.utc).isoformat(),
            })

        quarantined, reason = brain.is_quarantined("BAD-USD")
        assert quarantined
        assert "EV" in reason

    def test_win_resets_consecutive_losses(self, brain):
        """A win resets consecutive loss counter — no quarantine."""
        brain.record_trade({
            "pair": "X-USD", "pnl_gbp": -1.0, "pnl_pct": -0.01,
            "strategy": "t", "regime": "R", "reason": "SL",
            "duration_min": 10, "entry_price": 100, "exit_price": 99,
            "opened_at": datetime.now(timezone.utc).isoformat(),
        })
        brain.record_trade({
            "pair": "X-USD", "pnl_gbp": -1.0, "pnl_pct": -0.01,
            "strategy": "t", "regime": "R", "reason": "SL",
            "duration_min": 10, "entry_price": 100, "exit_price": 99,
            "opened_at": datetime.now(timezone.utc).isoformat(),
        })
        # Win breaks the streak
        brain.record_trade({
            "pair": "X-USD", "pnl_gbp": 2.0, "pnl_pct": 0.02,
            "strategy": "t", "regime": "R", "reason": "TP",
            "duration_min": 10, "entry_price": 100, "exit_price": 102,
            "opened_at": datetime.now(timezone.utc).isoformat(),
        })
        assert not brain.should_skip_pair("X-USD")

    def test_save_load_quarantine(self, brain, tmp_path):
        """Quarantine state persists across save/load."""
        import execution.trade_brain as tb
        old_file = tb.BRAIN_FILE
        tb.BRAIN_FILE = str(tmp_path / "brain.json")
        try:
            # Set up quarantine
            brain._quarantine["ETH-USD"] = {
                "reason": "test",
                "until": (datetime.now(timezone.utc) +
                          timedelta(hours=2)).isoformat(),
                "losses": 3,
            }
            brain.save()

            # Load in new brain
            brain2 = TradeBrain()
            brain2.load()
            assert brain2.should_skip_pair("ETH-USD")
        finally:
            tb.BRAIN_FILE = old_file

    def test_load_migrates_old_blacklist(self, brain, tmp_path):
        """Old blacklist format is migrated to quarantine on load."""
        import execution.trade_brain as tb
        old_file = tb.BRAIN_FILE
        tb.BRAIN_FILE = str(tmp_path / "brain.json")
        try:
            # Write old-format file with blacklist
            data = {
                "trades": [], "pair_stats": {}, "strategy_stats": {},
                "regime_stats": {}, "hour_stats": {},
                "breakout_thresh": {}, "blacklist": ["ETH-USD", "SOL-USD"],
                "total_trades": 10, "total_wins": 3, "total_pnl": -5.0,
                "saved_at": datetime.now(timezone.utc).isoformat(),
            }
            with open(tb.BRAIN_FILE, "w") as f:
                json.dump(data, f)

            brain2 = TradeBrain()
            brain2.load()
            # Old blacklisted pairs should now be quarantined
            assert brain2.should_skip_pair("ETH-USD")
            assert brain2.should_skip_pair("SOL-USD")
        finally:
            tb.BRAIN_FILE = old_file

    def test_summary_shows_quarantine(self, brain):
        brain._quarantine["ETH-USD"] = {
            "reason": "test", "until": "2099-01-01T00:00:00+00:00", "losses": 3,
        }
        s = brain.summary()
        assert "quarantined_pairs" in s
        assert "ETH-USD" in s["quarantined_pairs"]

    def test_sizing_multiplier_zero_when_quarantined(self, brain):
        """Quarantined pairs get 0.0 multiplier."""
        brain._quarantine["ETH-USD"] = {
            "reason": "test", "until": "2099-01-01T00:00:00+00:00", "losses": 3,
        }
        assert brain.get_sizing_multiplier("ETH-USD") == 0.0

    def test_sizing_delegates_to_learner(self, brain):
        """When learner is attached, sizing uses Wilson score."""
        from unittest.mock import MagicMock
        learner = MagicMock()
        learner.get_sizing_multiplier.return_value = 1.3
        brain._learner = learner

        mult = brain.get_sizing_multiplier("ETH-USD", "BULL")
        assert mult == 1.3
        learner.get_sizing_multiplier.assert_called_with("ETH-USD", "BULL")
