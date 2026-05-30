"""Tests for analysis.session_analyzer — post-session analysis."""
import pytest
from datetime import datetime, timezone

from analysis.session_store import SessionStore
from analysis.session_analyzer import SessionAnalyzer


@pytest.fixture
def store():
    s = SessionStore(db_path=":memory:")
    s.start_session(capital_gbp=200.0, config={"sl": 0.03}, watchlist=["BTC-USD"])
    yield s
    s.close()


def _trade(pair="ETH-USD", pnl=1.0, strategy="tiered_signal",
           regime="BULL_TREND", reason="TAKE_PROFIT", hour=14, **kw):
    ts = datetime(2026, 3, 10, hour, 0, 0, tzinfo=timezone.utc).isoformat()
    return {
        "id": f"T{hash((pair, pnl, hour)) % 999:03d}",
        "pair": pair,
        "direction": "LONG",
        "size_gbp": 10.0,
        "entry_price": 2000.0,
        "exit_price": 2000 + pnl * 100,
        "pnl_gbp": pnl,
        "pnl_pct": pnl / 10.0,
        "entry_fee": 0.04,
        "exit_fee": 0.04,
        "total_fees": 0.08,
        "reason": reason,
        "opened_at": ts,
        "closed_at": ts,
        "duration_min": 30.0,
        "strategy": strategy,
        "regime": regime,
        **kw,
    }


class TestBasicAnalysis:
    def test_empty_store(self, store):
        analyzer = SessionAnalyzer(store)
        report = analyzer.analyze()
        assert report.total_trades == 0
        assert report.total_pnl == 0.0

    def test_basic_stats(self, store):
        for _ in range(3):
            store.record_trade(_trade(pnl=1.0))
        for _ in range(2):
            store.record_trade(_trade(pnl=-0.5, reason="STOP_LOSS"))
        analyzer = SessionAnalyzer(store)
        report = analyzer.analyze()
        assert report.total_trades == 5
        assert report.win_rate == 0.6

    def test_pnl_sum(self, store):
        store.record_trade(_trade(pnl=5.0))
        store.record_trade(_trade(pnl=-2.0))
        analyzer = SessionAnalyzer(store)
        report = analyzer.analyze()
        assert abs(report.total_pnl - 3.0) < 0.01


class TestComboDetection:
    def test_losing_combo(self, store):
        # 6 trades, 1 win (16.7% WR) — should be flagged as losing
        store.record_trade(_trade("BTC-USD", pnl=1.0, strategy="ADX", regime="BEAR_TREND"))
        for _ in range(5):
            store.record_trade(_trade("BTC-USD", pnl=-1.0, strategy="ADX", regime="BEAR_TREND", reason="STOP_LOSS"))
        analyzer = SessionAnalyzer(store)
        report = analyzer.analyze(min_combo_trades=5)
        assert len(report.losing_combos) >= 1
        assert report.losing_combos[0]["pair"] == "BTC-USD"

    def test_winning_combo(self, store):
        for _ in range(6):
            store.record_trade(_trade("ETH-USD", pnl=2.0, strategy="RSI", regime="BULL_TREND"))
        store.record_trade(_trade("ETH-USD", pnl=-0.5, strategy="RSI", regime="BULL_TREND", reason="STOP_LOSS"))
        analyzer = SessionAnalyzer(store)
        report = analyzer.analyze(min_combo_trades=5)
        assert len(report.winning_combos) >= 1
        assert report.winning_combos[0]["wr"] > 0.6


class TestDecayDetection:
    def test_no_decay_with_few_trades(self, store):
        for i in range(20):
            store.record_trade(_trade(pnl=1.0))
        analyzer = SessionAnalyzer(store)
        report = analyzer.analyze(decay_window=50)
        assert len(report.decaying_strategies) == 0

    def test_decay_detected(self, store):
        # First 40 trades: all wins (early timestamps)
        for i in range(40):
            t = _trade(pnl=1.0, strategy="Decaying", hour=10 + (i % 12))
            t["closed_at"] = f"2026-03-01T{i:02d}:00:00+00:00"
            store.record_trade(t)
        # Next 50 trades: mostly losses (later timestamps, only 5 wins = 10% WR)
        for i in range(50):
            pnl = 1.0 if i < 5 else -1.0
            t = _trade(pnl=pnl, strategy="Decaying", reason="STOP_LOSS" if pnl < 0 else "TAKE_PROFIT", hour=10 + (i % 12))
            t["closed_at"] = f"2026-03-02T{i:02d}:00:00+00:00"
            store.record_trade(t)
        analyzer = SessionAnalyzer(store)
        report = analyzer.analyze(decay_window=50)
        assert len(report.decaying_strategies) >= 1
        assert report.decaying_strategies[0]["strategy"] == "Decaying"


class TestSessionTrend:
    def test_insufficient_data(self, store):
        analyzer = SessionAnalyzer(store)
        report = analyzer.analyze()
        assert report.session_trend == "insufficient_data"

    def test_improving(self, store):
        # Create 3 completed sessions with improving P&L
        for i, pnl in enumerate([1.0, 5.0, 10.0]):
            sid = f"test_s{i}"
            with store._lock:
                store._conn.execute(
                    """INSERT INTO sessions
                       (session_id, started_at, ended_at, capital_gbp,
                        final_value, total_pnl, total_trades, win_rate,
                        max_drawdown, verdict)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (sid, f"2026-03-{10+i}T00:00:00+00:00",
                     f"2026-03-{10+i}T12:00:00+00:00",
                     200.0, 200.0 + pnl, pnl, 10, 60.0, 2.0, "completed"),
                )
                store._conn.commit()
        analyzer = SessionAnalyzer(store)
        report = analyzer.analyze()
        assert report.session_trend == "improving"


class TestInsightSaving:
    def test_save_losing_combos(self, store):
        for _ in range(6):
            store.record_trade(_trade("BTC-USD", pnl=-1.0, strategy="ADX", regime="BEAR_TREND", reason="STOP_LOSS"))
        analyzer = SessionAnalyzer(store)
        report = analyzer.analyze(min_combo_trades=5)
        count = analyzer.save_insights(report)
        assert count >= 1
        insights = store.get_latest_insights("combo_blacklist")
        assert len(insights) >= 1

    def test_save_hour_skips(self, store):
        # 5+ losing trades at hour 3
        for _ in range(6):
            store.record_trade(_trade(pnl=-1.0, hour=3, reason="STOP_LOSS"))
        analyzer = SessionAnalyzer(store)
        report = analyzer.analyze()
        count = analyzer.save_insights(report)
        # Should have saved hour_skip insight
        insights = store.get_latest_insights("hour_skip")
        assert len(insights) >= 1


class TestReportGeneration:
    def test_report_text(self, store):
        for _ in range(5):
            store.record_trade(_trade(pnl=1.0))
        analyzer = SessionAnalyzer(store)
        report = analyzer.analyze()
        text = analyzer.generate_report_text(report)
        assert "Post-Session Analysis" in text
        assert "Total trades" in text
