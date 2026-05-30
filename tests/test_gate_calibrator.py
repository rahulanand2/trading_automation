"""Tests for core.optimisation.gate_calibrator — GateCalibrator."""
import os
import tempfile
import pytest

from core.optimisation.gate_calibrator import (
    GateCalibrator, GateEffectiveness, _HARD_BOUNDS, _STEP_SIZES, MIN_DECISIONS,
)


@pytest.fixture
def cal(tmp_path):
    db = str(tmp_path / "test_cal.db")
    c = GateCalibrator(db_path=db)
    yield c
    c.close()


def _fill_gate(cal, gate, threshold, n_pass, n_reject,
               pass_profitable=None, reject_profitable=None):
    """Helper: fill gate with N pass + N reject decisions."""
    for i in range(n_pass):
        trade_id = f"t_{gate}_{i}" if pass_profitable is not None else ""
        cal.record(gate, value=threshold + 0.01, threshold=threshold,
                   passed=True, pair="ETH-USD", trade_id=trade_id)
        if pass_profitable is not None:
            if isinstance(pass_profitable, list):
                won = pass_profitable[i % len(pass_profitable)]
            else:
                won = pass_profitable
            cal.record_outcome(trade_id, profitable=won)

    for i in range(n_reject):
        # Use unique pair per rejection so record_rejected_outcome targets correctly
        pair = f"REJ-{i}"
        cal.record(gate, value=threshold - 0.01, threshold=threshold,
                   passed=False, pair=pair)
        if reject_profitable is not None:
            if isinstance(reject_profitable, list):
                won = reject_profitable[i % len(reject_profitable)]
            else:
                won = reject_profitable
            cal.record_rejected_outcome(gate, pair, won)


# ==============================================================
# Basic recording
# ==============================================================

class TestRecording:
    def test_record_decision(self, cal):
        cal.record("min_signal_strength", 0.45, 0.50, passed=False, pair="ETH-USD")
        s = cal.stats()
        assert s["total_decisions"] == 1
        assert s["gates_tracked"] == 1

    def test_record_multiple_gates(self, cal):
        cal.record("min_signal_strength", 0.55, 0.50, passed=True)
        cal.record("min_score", 65, 60, passed=True)
        cal.record("spread_reject_bps", 40, 60, passed=True)
        s = cal.stats()
        assert s["total_decisions"] == 3
        assert s["gates_tracked"] == 3

    def test_record_outcome(self, cal):
        cal.record("min_signal_strength", 0.55, 0.50, passed=True,
                   trade_id="t1")
        cal.record_outcome("t1", profitable=True)
        # Should update the row
        results = cal.calibrate()
        assert len(results) == 1

    def test_record_rejected_outcome(self, cal):
        cal.record("min_score", 55, 60, passed=False, pair="SOL-USD")
        cal.record_rejected_outcome("min_score", "SOL-USD", True)
        results = cal.calibrate()
        assert len(results) == 1


# ==============================================================
# Effectiveness computation
# ==============================================================

class TestEffectiveness:
    def test_pass_win_rate(self, cal):
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=8, n_reject=0,
                   pass_profitable=[True, True, True, False])  # 6/8 = 75%
        results = cal.calibrate()
        r = results[0]
        assert r.pass_win_rate == pytest.approx(0.75, abs=0.01)

    def test_reject_would_win_rate(self, cal):
        _fill_gate(cal, "min_score", 60.0,
                   n_pass=5, n_reject=10,
                   reject_profitable=[True, False])  # 50% would-win
        results = cal.calibrate()
        r = results[0]
        assert r.reject_would_win_rate == pytest.approx(0.50)

    def test_total_counts(self, cal):
        _fill_gate(cal, "spread_reject_bps", 60.0,
                   n_pass=15, n_reject=10)
        results = cal.calibrate()
        r = results[0]
        assert r.total_decisions == 25
        assert r.total_passed == 15
        assert r.total_rejected == 10

    def test_no_outcome_data(self, cal):
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=15, n_reject=10)
        results = cal.calibrate()
        r = results[0]
        assert r.pass_win_rate == 0.0
        assert r.reject_would_win_rate == 0.0


# ==============================================================
# Threshold suggestions
# ==============================================================

class TestSuggestions:
    def test_hold_with_insufficient_data(self, cal):
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=5, n_reject=5,
                   pass_profitable=True, reject_profitable=False)
        results = cal.calibrate()
        r = results[0]
        assert r.adjustment_direction == "hold"
        assert "insufficient" in r.reason

    def test_tighten_when_pass_wr_low(self, cal):
        # Many losers passing — should tighten
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=20, n_reject=5,
                   pass_profitable=[True, False, False, False])  # 25% WR
        results = cal.calibrate()
        r = results[0]
        assert r.adjustment_direction == "tighten"
        # For signal strength, higher = stricter
        assert r.suggested_threshold > 0.50

    def test_loosen_when_reject_wwr_high(self, cal):
        # Many rejected signals would have been profitable — should loosen
        _fill_gate(cal, "min_score", 60.0,
                   n_pass=15, n_reject=10,
                   pass_profitable=True,
                   reject_profitable=[True, True, True, False])  # 75% would-win
        results = cal.calibrate()
        r = results[0]
        assert r.adjustment_direction == "loosen"
        # For min_score, higher = stricter, so loosen = decrease
        assert r.suggested_threshold < 60.0

    def test_hold_when_balanced(self, cal):
        # Good pass WR, low reject would-win — gate is well calibrated
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=15, n_reject=10,
                   pass_profitable=[True, True, True, False],  # 75% pass WR
                   reject_profitable=[False, False, True])      # 33% reject wwr
        results = cal.calibrate()
        r = results[0]
        assert r.adjustment_direction == "hold"

    def test_spread_gate_loosen_direction(self, cal):
        # For spread_reject_bps, higher = looser
        _fill_gate(cal, "spread_reject_bps", 60.0,
                   n_pass=15, n_reject=10,
                   pass_profitable=True,
                   reject_profitable=[True, True, True, False])  # 75% would-win
        results = cal.calibrate()
        r = results[0]
        assert r.adjustment_direction == "loosen"
        # Higher threshold = looser for spread
        assert r.suggested_threshold > 60.0

    def test_step_size_respected(self, cal):
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=20, n_reject=5,
                   pass_profitable=[True, False, False, False])  # 25% WR → tighten
        results = cal.calibrate()
        r = results[0]
        step = _STEP_SIZES["min_signal_strength"]
        assert r.suggested_threshold == pytest.approx(0.50 + step)


# ==============================================================
# Hard bounds enforcement
# ==============================================================

class TestHardBounds:
    def test_cannot_exceed_upper_bound(self, cal):
        # Start at 0.79 (near max 0.80), try to tighten
        _fill_gate(cal, "min_signal_strength", 0.79,
                   n_pass=20, n_reject=5,
                   pass_profitable=[True, False, False, False])
        results = cal.calibrate()
        r = results[0]
        assert r.suggested_threshold <= _HARD_BOUNDS["min_signal_strength"][1]

    def test_cannot_go_below_lower_bound(self, cal):
        # Start at 0.31 (near min 0.30), try to loosen
        _fill_gate(cal, "min_signal_strength", 0.31,
                   n_pass=15, n_reject=10,
                   pass_profitable=True,
                   reject_profitable=[True, True, True, False])
        results = cal.calibrate()
        r = results[0]
        assert r.suggested_threshold >= _HARD_BOUNDS["min_signal_strength"][0]

    def test_score_bounds(self, cal):
        _fill_gate(cal, "min_score", 84.0,
                   n_pass=20, n_reject=5,
                   pass_profitable=[True, False, False, False])
        results = cal.calibrate()
        r = results[0]
        assert r.suggested_threshold <= _HARD_BOUNDS["min_score"][1]


# ==============================================================
# Confidence levels
# ==============================================================

class TestConfidence:
    def test_low_confidence(self, cal):
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=8, n_reject=5)
        results = cal.calibrate()
        assert results[0].confidence == "low"

    def test_medium_confidence(self, cal):
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=15, n_reject=10)
        results = cal.calibrate()
        assert results[0].confidence == "medium"

    def test_high_confidence(self, cal):
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=40, n_reject=30)
        results = cal.calibrate()
        assert results[0].confidence == "high"


# ==============================================================
# Report and helpers
# ==============================================================

class TestReportAndHelpers:
    def test_generate_report_empty(self, cal):
        report = cal.generate_report()
        assert "No gate data" in report

    def test_generate_report_with_data(self, cal):
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=15, n_reject=10,
                   pass_profitable=True)
        report = cal.generate_report()
        assert "min_signal_strength" in report
        assert "Current threshold" in report

    def test_get_suggested_thresholds(self, cal):
        # Tighten signal strength
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=20, n_reject=5,
                   pass_profitable=[True, False, False, False])
        suggestions = cal.get_suggested_thresholds()
        assert "min_signal_strength" in suggestions

    def test_get_suggested_thresholds_empty_when_hold(self, cal):
        # Balanced gate — should not appear in suggestions
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=15, n_reject=10,
                   pass_profitable=[True, True, True, False],
                   reject_profitable=[False, False, True])
        suggestions = cal.get_suggested_thresholds()
        assert "min_signal_strength" not in suggestions

    def test_stats(self, cal):
        _fill_gate(cal, "min_signal_strength", 0.50, n_pass=5, n_reject=3)
        _fill_gate(cal, "min_score", 60.0, n_pass=3, n_reject=2)
        s = cal.stats()
        assert s["total_decisions"] == 13
        assert s["gates_tracked"] == 2


# ==============================================================
# Persistence
# ==============================================================

class TestPersistence:
    def test_data_survives_reopen(self, tmp_path):
        db = str(tmp_path / "persist.db")
        c1 = GateCalibrator(db_path=db)
        _fill_gate(c1, "min_signal_strength", 0.50, n_pass=10, n_reject=5)
        c1.close()

        c2 = GateCalibrator(db_path=db)
        s = c2.stats()
        assert s["total_decisions"] == 15
        c2.close()


# ==============================================================
# Edge cases
# ==============================================================

class TestEdgeCases:
    def test_empty_calibrate(self, cal):
        results = cal.calibrate()
        assert results == []

    def test_unknown_gate_uses_default_bounds(self, cal):
        _fill_gate(cal, "custom_gate", 0.50,
                   n_pass=20, n_reject=5,
                   pass_profitable=[True, False, False, False])
        results = cal.calibrate()
        assert len(results) == 1
        # Should still produce a result with default bounds

    def test_all_passed_no_rejections(self, cal):
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=25, n_reject=0,
                   pass_profitable=True)
        results = cal.calibrate()
        r = results[0]
        assert r.total_rejected == 0
        assert r.reject_would_win_rate == 0.0

    def test_all_rejected_no_passes(self, cal):
        _fill_gate(cal, "min_signal_strength", 0.50,
                   n_pass=0, n_reject=25,
                   reject_profitable=[True, True, True, False])
        results = cal.calibrate()
        r = results[0]
        assert r.total_passed == 0
        assert r.pass_win_rate == 0.0

    def test_record_outcome_nonexistent_trade(self, cal):
        # Should not raise
        cal.record_outcome("nonexistent", profitable=True)
