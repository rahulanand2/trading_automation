"""Tests for analysis.strategy_improver — auto-improvement from insights."""
import pytest
from analysis.session_store import SessionStore
from analysis.strategy_improver import StrategyImprover


@pytest.fixture
def store():
    s = SessionStore(db_path=":memory:")
    s.start_session(capital_gbp=200.0)
    yield s
    s.close()


class TestBuildPlan:
    def test_empty_insights(self, store):
        improver = StrategyImprover(store)
        plan = improver.build_plan()
        assert plan.applied_count == 0
        assert len(plan.combo_blacklist) == 0

    def test_blacklist_from_insights(self, store):
        store.save_insight(
            insight_type="combo_blacklist",
            recommendation="Skip BTC-USD + ADX in BEAR",
            pair="BTC-USD", strategy="ADX", regime="BEAR_TREND",
            metric_name="wr", metric_value=0.15,
        )
        improver = StrategyImprover(store)
        plan = improver.build_plan()
        assert len(plan.combo_blacklist) == 1
        assert plan.combo_blacklist[0]["pair"] == "BTC-USD"
        assert plan.combo_blacklist[0]["wr"] == 0.15

    def test_boost_from_insights(self, store):
        store.save_insight(
            insight_type="combo_boost",
            recommendation="Boost ETH-USD + RSI in BULL",
            pair="ETH-USD", strategy="RSI", regime="BULL_TREND",
            metric_name="wr", metric_value=0.75,
        )
        improver = StrategyImprover(store)
        plan = improver.build_plan()
        assert len(plan.combo_boost) == 1
        assert plan.sizing_overrides.get("ETH-USD") == 1.2

    def test_hour_skip(self, store):
        store.save_insight(
            insight_type="hour_skip",
            recommendation="Skip hour 3: WR=20%",
            metric_name="wr", metric_value=0.20,
        )
        improver = StrategyImprover(store)
        plan = improver.build_plan()
        assert 3 in plan.hour_skips

    def test_strategy_decay(self, store):
        store.save_insight(
            insight_type="strategy_decay",
            recommendation="ADX decaying: 15.0pp drop",
            strategy="ADX",
            metric_name="wr_drop_pp", metric_value=15.0,
        )
        improver = StrategyImprover(store)
        plan = improver.build_plan()
        assert "ADX" in plan.decaying_strategies


class TestMarkApplied:
    def test_mark_applied(self, store):
        store.save_insight("combo_blacklist", "test")
        store.save_insight("combo_boost", "test2")
        improver = StrategyImprover(store)
        assert len(store.get_unapplied_insights()) == 2
        count = improver.mark_applied()
        assert count == 2
        assert len(store.get_unapplied_insights()) == 0

    def test_mixed_insights(self, store):
        store.save_insight("combo_blacklist", "Skip A", pair="A")
        store.save_insight("combo_boost", "Boost B", pair="B")
        store.save_insight("hour_skip", "Skip hour 14: WR=10%")
        store.save_insight("strategy_decay", "X decaying", strategy="X")
        improver = StrategyImprover(store)
        plan = improver.build_plan()
        assert plan.applied_count == 4
        assert len(plan.combo_blacklist) == 1
        assert len(plan.combo_boost) == 1
        assert 14 in plan.hour_skips
        assert "X" in plan.decaying_strategies
