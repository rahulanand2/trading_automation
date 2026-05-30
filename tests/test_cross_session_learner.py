"""Tests for analysis.cross_session_learner — startup insight loading."""
import pytest
from datetime import datetime, timezone

from analysis.session_store import SessionStore
from analysis.cross_session_learner import CrossSessionLearner


@pytest.fixture
def store():
    s = SessionStore(db_path=":memory:")
    s.start_session(capital_gbp=200.0)
    yield s
    s.close()


def _trade(pair="ETH-USD", pnl=1.0, strategy="tiered_signal", regime="BULL_TREND"):
    return {
        "id": f"T{hash((pair, pnl)) % 999:03d}",
        "pair": pair, "direction": "LONG", "size_gbp": 10.0,
        "entry_price": 2000.0, "exit_price": 2000 + pnl * 100,
        "pnl_gbp": pnl, "pnl_pct": pnl / 10.0,
        "entry_fee": 0.04, "exit_fee": 0.04, "total_fees": 0.08,
        "reason": "TAKE_PROFIT" if pnl > 0 else "STOP_LOSS",
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "closed_at": datetime.now(timezone.utc).isoformat(),
        "duration_min": 30.0, "strategy": strategy, "regime": regime,
    }


class TestEmptyHistory:
    def test_no_trades(self, store):
        learner = CrossSessionLearner(store)
        insights = learner.load_insights()
        assert insights.total_historical_trades == 0
        assert len(insights.pair_blacklist) == 0
        assert insights.session_trend == "insufficient_data"


class TestPairBlacklist:
    def test_losing_pair_blacklisted(self, store):
        # 12 trades on DOGE-USD, only 2 wins (16.7% WR < 25%)
        for i in range(12):
            pnl = 1.0 if i < 2 else -1.0
            store.record_trade(_trade("DOGE-USD", pnl=pnl))
        learner = CrossSessionLearner(store)
        insights = learner.load_insights()
        assert "DOGE-USD" in insights.pair_blacklist

    def test_winning_pair_not_blacklisted(self, store):
        for _ in range(10):
            store.record_trade(_trade("BTC-USD", pnl=1.0))
        learner = CrossSessionLearner(store)
        insights = learner.load_insights()
        assert "BTC-USD" not in insights.pair_blacklist


class TestInsightLoading:
    def test_loads_blacklist_insights(self, store):
        store.save_insight(
            "combo_blacklist", "Skip X",
            pair="X-USD", strategy="ADX", regime="BEAR",
            metric_name="wr", metric_value=0.1,
        )
        learner = CrossSessionLearner(store)
        insights = learner.load_insights()
        assert len(insights.combo_blacklist) == 1
        assert insights.combo_blacklist[0]["pair"] == "X-USD"

    def test_loads_boost_insights(self, store):
        store.save_insight(
            "combo_boost", "Boost Y",
            pair="Y-USD", strategy="RSI", regime="BULL",
            metric_name="wr", metric_value=0.8,
        )
        learner = CrossSessionLearner(store)
        insights = learner.load_insights()
        assert len(insights.combo_boost) == 1
        assert insights.sizing_overrides.get("Y-USD") == 1.2


class TestMarkApplied:
    def test_mark_insights_applied(self, store):
        store.save_insight("combo_blacklist", "test1")
        store.save_insight("combo_boost", "test2")
        learner = CrossSessionLearner(store)
        learner.load_insights()
        count = learner.mark_insights_applied()
        assert count == 2
        assert len(store.get_unapplied_insights()) == 0


class TestSessionTrend:
    def test_trend_with_sessions(self, store):
        # Create 3 completed sessions
        for i, pnl in enumerate([5.0, 8.0, 12.0]):
            with store._lock:
                store._conn.execute(
                    """INSERT INTO sessions
                       (session_id, started_at, ended_at, capital_gbp,
                        total_pnl, verdict)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (f"s{i}", f"2026-03-{10+i}T00:00:00+00:00",
                     f"2026-03-{10+i}T12:00:00+00:00", 200.0, pnl, "ok"),
                )
                store._conn.commit()
        learner = CrossSessionLearner(store)
        insights = learner.load_insights()
        assert insights.session_trend == "improving"
