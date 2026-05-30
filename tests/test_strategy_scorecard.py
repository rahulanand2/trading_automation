"""Tests for core.strategy.strategy_scorecard — StrategyScorecard."""
import os
import sqlite3
import tempfile
import threading

import pytest

from core.strategy.strategy_scorecard import (
    StrategyMetrics,
    StrategyScorecard,
    RegimeMetrics,
)


@pytest.fixture
def sc(tmp_path):
    """Fresh scorecard with temp DB."""
    db = str(tmp_path / "test_scorecard.db")
    return StrategyScorecard(db_path=db, session_id="test-session-1")


def _trade(strategy="ADX Trend Strength", pair="ETH-USD", regime="BULL_TREND",
           pnl_gbp=0.20, pnl_pct=0.01, direction="LONG", size_gbp=10.0,
           total_fees=0.06, duration_min=30.0, reason="TP1_PARTIAL",
           entry_price=100.0, exit_price=101.0):
    """Helper: build a trade summary dict."""
    return {
        "strategy": strategy,
        "pair": pair,
        "regime": regime,
        "direction": direction,
        "pnl_gbp": pnl_gbp,
        "pnl_pct": pnl_pct,
        "size_gbp": size_gbp,
        "total_fees": total_fees,
        "duration_min": duration_min,
        "reason": reason,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "closed_at": "2026-03-14T12:00:00+00:00",
    }


# ==============================================================
# Recording
# ==============================================================

class TestRecording:
    def test_record_single_trade(self, sc):
        sc.record_trade(_trade())
        assert sc.trade_count() == 1
        assert sc.trade_count("ADX Trend Strength") == 1

    def test_record_multiple_strategies(self, sc):
        sc.record_trade(_trade(strategy="ADX Trend Strength"))
        sc.record_trade(_trade(strategy="CCI Extreme"))
        sc.record_trade(_trade(strategy="CCI Extreme"))
        assert sc.trade_count() == 3
        assert sc.trade_count("ADX Trend Strength") == 1
        assert sc.trade_count("CCI Extreme") == 2

    def test_skip_unknown_strategy(self, sc):
        sc.record_trade(_trade(strategy="unknown"))
        sc.record_trade(_trade(strategy=""))
        assert sc.trade_count() == 0

    def test_strategies_list(self, sc):
        sc.record_trade(_trade(strategy="A"))
        sc.record_trade(_trade(strategy="B"))
        sc.record_trade(_trade(strategy="A"))
        assert sc.strategies() == ["A", "B"]

    def test_session_id_persisted(self, sc):
        sc.record_trade(_trade())
        conn = sc._conn()
        row = conn.execute("SELECT session_id FROM scorecard_trades").fetchone()
        assert row["session_id"] == "test-session-1"


# ==============================================================
# Metrics
# ==============================================================

class TestMetrics:
    def test_empty_metrics(self, sc):
        m = sc.get_metrics("nonexistent")
        assert m.trades == 0
        assert m.win_rate == 0.0
        assert m.composite_score == 0.0

    def test_win_rate(self, sc):
        for i in range(6):
            sc.record_trade(_trade(pnl_gbp=0.20))
        for i in range(4):
            sc.record_trade(_trade(pnl_gbp=-0.10))
        m = sc.get_metrics("ADX Trend Strength")
        assert m.trades == 10
        assert m.wins == 6
        assert m.losses == 4
        assert m.win_rate == pytest.approx(0.6)

    def test_profit_factor(self, sc):
        # 3 wins of 0.30 = 0.90 gross profit
        for _ in range(3):
            sc.record_trade(_trade(pnl_gbp=0.30))
        # 2 losses of -0.15 = 0.30 gross loss
        for _ in range(2):
            sc.record_trade(_trade(pnl_gbp=-0.15))
        m = sc.get_metrics("ADX Trend Strength")
        assert m.gross_profit == pytest.approx(0.90)
        assert m.gross_loss == pytest.approx(0.30)
        assert m.profit_factor == pytest.approx(3.0)

    def test_profit_factor_no_losses(self, sc):
        for _ in range(5):
            sc.record_trade(_trade(pnl_gbp=0.10))
        m = sc.get_metrics("ADX Trend Strength")
        assert m.profit_factor == float("inf")

    def test_profit_factor_no_wins(self, sc):
        for _ in range(5):
            sc.record_trade(_trade(pnl_gbp=-0.10))
        m = sc.get_metrics("ADX Trend Strength")
        assert m.profit_factor == 0.0

    def test_avg_pnl(self, sc):
        sc.record_trade(_trade(pnl_gbp=0.50))
        sc.record_trade(_trade(pnl_gbp=-0.10))
        sc.record_trade(_trade(pnl_gbp=0.20))
        sc.record_trade(_trade(pnl_gbp=-0.30))
        sc.record_trade(_trade(pnl_gbp=0.40))
        m = sc.get_metrics("ADX Trend Strength")
        assert m.avg_pnl == pytest.approx(0.14)

    def test_avg_duration(self, sc):
        sc.record_trade(_trade(duration_min=10.0))
        sc.record_trade(_trade(duration_min=30.0))
        sc.record_trade(_trade(duration_min=50.0))
        sc.record_trade(_trade(duration_min=20.0))
        sc.record_trade(_trade(duration_min=40.0))
        m = sc.get_metrics("ADX Trend Strength")
        assert m.avg_duration_min == pytest.approx(30.0)

    def test_consecutive_losses(self, sc):
        sc.record_trade(_trade(pnl_gbp=0.10))
        sc.record_trade(_trade(pnl_gbp=-0.10))
        sc.record_trade(_trade(pnl_gbp=-0.10))
        sc.record_trade(_trade(pnl_gbp=-0.10))
        sc.record_trade(_trade(pnl_gbp=0.10))
        sc.record_trade(_trade(pnl_gbp=-0.10))
        sc.record_trade(_trade(pnl_gbp=-0.10))
        m = sc.get_metrics("ADX Trend Strength")
        assert m.max_consecutive_losses == 3

    def test_sharpe_positive(self, sc):
        for _ in range(5):
            sc.record_trade(_trade(pnl_gbp=0.20))
        for _ in range(5):
            sc.record_trade(_trade(pnl_gbp=0.10))
        m = sc.get_metrics("ADX Trend Strength")
        # All positive P&L, low variance → positive sharpe
        assert m.sharpe > 0

    def test_sharpe_single_trade(self, sc):
        sc.record_trade(_trade(pnl_gbp=0.50))
        m = sc.get_metrics("ADX Trend Strength")
        assert m.sharpe == 0.0  # Can't compute with 1 trade

    def test_total_fees(self, sc):
        sc.record_trade(_trade(total_fees=0.05))
        sc.record_trade(_trade(total_fees=0.08))
        sc.record_trade(_trade(total_fees=0.03))
        sc.record_trade(_trade(total_fees=0.04))
        sc.record_trade(_trade(total_fees=0.06))
        m = sc.get_metrics("ADX Trend Strength")
        assert m.total_fees == pytest.approx(0.26)

    def test_get_all_metrics(self, sc):
        for _ in range(6):
            sc.record_trade(_trade(strategy="Winner", pnl_gbp=0.30))
        for _ in range(6):
            sc.record_trade(_trade(strategy="Loser", pnl_gbp=-0.20))
        all_m = sc.get_all_metrics()
        assert len(all_m) == 2
        # Winner should be first (higher score)
        assert all_m[0].strategy == "Winner"
        assert all_m[0].composite_score > all_m[1].composite_score


# ==============================================================
# Regime metrics
# ==============================================================

class TestRegimeMetrics:
    def test_regime_breakdown(self, sc):
        for _ in range(3):
            sc.record_trade(_trade(regime="BULL_TREND", pnl_gbp=0.20))
        for _ in range(2):
            sc.record_trade(_trade(regime="BEAR_TREND", pnl_gbp=-0.15))
        for _ in range(5):
            # Need enough total trades for meaningful data
            sc.record_trade(_trade(regime="LOW_VOL_RANGE", pnl_gbp=0.05))

        regimes = sc.get_regime_metrics("ADX Trend Strength")
        assert len(regimes) == 3

        bull = next(r for r in regimes if r.regime == "BULL_TREND")
        assert bull.trades == 3
        assert bull.wins == 3
        assert bull.win_rate == pytest.approx(1.0)

        bear = next(r for r in regimes if r.regime == "BEAR_TREND")
        assert bear.trades == 2
        assert bear.wins == 0
        assert bear.total_pnl == pytest.approx(-0.30)

    def test_empty_regime_metrics(self, sc):
        regimes = sc.get_regime_metrics("nonexistent")
        assert regimes == []


# ==============================================================
# Composite scoring
# ==============================================================

class TestComposite:
    def test_insufficient_data_score(self, sc):
        for _ in range(3):
            sc.record_trade(_trade(pnl_gbp=0.20))
        m = sc.get_metrics("ADX Trend Strength")
        assert m.composite_score == 50.0  # Neutral

    def test_perfect_strategy_high_score(self, sc):
        # 10 consecutive wins with good EV
        for _ in range(10):
            sc.record_trade(_trade(pnl_gbp=0.25))
        m = sc.get_metrics("ADX Trend Strength")
        assert m.composite_score >= 80.0

    def test_terrible_strategy_low_score(self, sc):
        # 10 consecutive losses
        for _ in range(10):
            sc.record_trade(_trade(pnl_gbp=-0.25))
        m = sc.get_metrics("ADX Trend Strength")
        assert m.composite_score <= 20.0

    def test_mediocre_strategy_mid_score(self, sc):
        # 50/50 win rate, break-even
        for _ in range(5):
            sc.record_trade(_trade(pnl_gbp=0.10))
        for _ in range(5):
            sc.record_trade(_trade(pnl_gbp=-0.10))
        m = sc.get_metrics("ADX Trend Strength")
        assert 30.0 <= m.composite_score <= 70.0

    def test_high_wr_low_pf(self, sc):
        # 80% WR but tiny wins, big losses
        for _ in range(8):
            sc.record_trade(_trade(pnl_gbp=0.01))
        for _ in range(2):
            sc.record_trade(_trade(pnl_gbp=-0.50))
        m = sc.get_metrics("ADX Trend Strength")
        # High WR but bad overall — should be moderate
        assert m.win_rate == pytest.approx(0.8)
        assert m.total_pnl < 0
        assert m.composite_score < 60.0


# ==============================================================
# Dynamic weighting
# ==============================================================

class TestWeighting:
    def test_neutral_weight_insufficient_data(self, sc):
        sc.record_trade(_trade(pnl_gbp=0.50))
        w = sc.get_weight("ADX Trend Strength")
        assert w == 1.0

    def test_good_strategy_boosted(self, sc):
        for _ in range(10):
            sc.record_trade(_trade(pnl_gbp=0.25))
        w = sc.get_weight("ADX Trend Strength")
        assert w > 1.0

    def test_bad_strategy_penalised(self, sc):
        for _ in range(10):
            sc.record_trade(_trade(pnl_gbp=-0.25))
        w = sc.get_weight("ADX Trend Strength")
        assert w < 1.0

    def test_weight_bounds(self, sc):
        # Perfect strategy
        for _ in range(10):
            sc.record_trade(_trade(strategy="perfect", pnl_gbp=0.30))
        # Terrible strategy
        for _ in range(10):
            sc.record_trade(_trade(strategy="terrible", pnl_gbp=-0.30))

        weights = sc.get_weights()
        assert weights["perfect"] <= 2.0
        assert weights["terrible"] >= 0.3

    def test_get_weights_all(self, sc):
        for _ in range(6):
            sc.record_trade(_trade(strategy="A", pnl_gbp=0.20))
        for _ in range(6):
            sc.record_trade(_trade(strategy="B", pnl_gbp=-0.10))
        weights = sc.get_weights()
        assert "A" in weights
        assert "B" in weights
        assert weights["A"] > weights["B"]


# ==============================================================
# Reporting
# ==============================================================

class TestReport:
    def test_empty_report(self, sc):
        report = sc.generate_report()
        assert "No strategy data" in report

    def test_report_contains_strategies(self, sc):
        for _ in range(6):
            sc.record_trade(_trade(strategy="Winner", pnl_gbp=0.20))
        for _ in range(6):
            sc.record_trade(_trade(strategy="Loser", pnl_gbp=-0.15))
        report = sc.generate_report()
        assert "Winner" in report
        assert "Loser" in report
        assert "Strategy Scorecard" in report

    def test_report_recommendations(self, sc):
        # Strong strategy
        for _ in range(10):
            sc.record_trade(_trade(strategy="StrongStrat", pnl_gbp=0.25))
        # Weak strategy
        for _ in range(10):
            sc.record_trade(_trade(strategy="WeakStrat", pnl_gbp=-0.25))
        report = sc.generate_report()
        assert "BOOST" in report
        assert "DISABLE" in report


# ==============================================================
# Thread safety
# ==============================================================

class TestThreadSafety:
    def test_concurrent_writes(self, sc):
        errors = []

        def writer(strategy, count):
            try:
                for _ in range(count):
                    sc.record_trade(_trade(strategy=strategy, pnl_gbp=0.01))
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=writer, args=(f"strat_{i}", 50))
            for i in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert sc.trade_count() == 200


# ==============================================================
# Persistence
# ==============================================================

class TestPersistence:
    def test_data_persists_across_instances(self, tmp_path):
        db = str(tmp_path / "persist.db")
        sc1 = StrategyScorecard(db_path=db, session_id="s1")
        for _ in range(5):
            sc1.record_trade(_trade(pnl_gbp=0.20))
        sc1.close()

        sc2 = StrategyScorecard(db_path=db, session_id="s2")
        assert sc2.trade_count() == 5
        m = sc2.get_metrics("ADX Trend Strength")
        assert m.wins == 5
        sc2.close()

    def test_close_and_reopen(self, tmp_path):
        db = str(tmp_path / "close_test.db")
        sc = StrategyScorecard(db_path=db)
        sc.record_trade(_trade())
        sc.close()
        # After close, new connection should still work
        sc2 = StrategyScorecard(db_path=db)
        assert sc2.trade_count() == 1
        sc2.close()
