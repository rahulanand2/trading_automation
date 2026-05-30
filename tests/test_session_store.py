"""Tests for analysis.session_store — central session database."""
import threading
import pytest
from datetime import datetime, timezone

from analysis.session_store import SessionStore


@pytest.fixture
def store():
    s = SessionStore(db_path=":memory:", session_id="test_s1")
    s.start_session(capital_gbp=200.0, config={"sl": 0.03}, watchlist=["BTC-USD"])
    yield s
    s.close()


def _make_trade(pair="ETH-USD", pnl=1.0, strategy="tiered_signal",
                regime="BULL_TREND", reason="TAKE_PROFIT", **kw):
    return {
        "id": f"T{hash(pair) % 999:03d}",
        "pair": pair,
        "direction": "LONG",
        "size_gbp": 10.0,
        "entry_price": 2000.0,
        "exit_price": 2000 + pnl * 100,
        "pnl_gbp": pnl,
        "pnl_pct": pnl / 10.0 * 100,
        "entry_fee": 0.04,
        "exit_fee": 0.04,
        "total_fees": 0.08,
        "reason": reason,
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "closed_at": datetime.now(timezone.utc).isoformat(),
        "duration_min": 30.0,
        "strategy": strategy,
        "regime": regime,
        **kw,
    }


class TestSessionLifecycle:
    def test_start_session(self, store):
        sessions = store.get_session_list()
        assert len(sessions) == 1
        assert sessions[0]["capital_gbp"] == 200.0
        assert sessions[0]["session_id"].startswith("s_")

    def test_end_session(self, store):
        store.end_session(final_value=210.0, total_pnl=10.0,
                          total_trades=5, win_rate=60.0,
                          max_drawdown=2.0, verdict="good")
        sessions = store.get_session_list()
        assert sessions[0]["total_pnl"] == 10.0
        assert sessions[0]["verdict"] == "good"
        assert sessions[0]["ended_at"] is not None


class TestTradeRecording:
    def test_record_and_query(self, store):
        store.record_trade(_make_trade("BTC-USD", pnl=5.0))
        store.record_trade(_make_trade("ETH-USD", pnl=-2.0, reason="STOP_LOSS"))
        trades = store.get_all_trades()
        assert len(trades) == 2
        assert trades[0]["pnl_gbp"] == -2.0  # DESC order
        assert trades[1]["pnl_gbp"] == 5.0

    def test_filter_by_pair(self, store):
        store.record_trade(_make_trade("BTC-USD", pnl=5.0))
        store.record_trade(_make_trade("ETH-USD", pnl=-2.0))
        trades = store.get_all_trades(pair="BTC-USD")
        assert len(trades) == 1
        assert trades[0]["pair"] == "BTC-USD"

    def test_filter_by_strategy(self, store):
        store.record_trade(_make_trade(strategy="ADX Trend"))
        store.record_trade(_make_trade(strategy="RSI Bounce"))
        trades = store.get_all_trades(strategy="ADX Trend")
        assert len(trades) == 1

    def test_trade_count(self, store):
        assert store.trade_count() == 0
        store.record_trade(_make_trade())
        assert store.trade_count() == 1


class TestSignalRecording:
    def test_record_and_query(self, store):
        store.record_signal({
            "pair": "BTC-USD", "price": 70000, "regime": "BULL_TREND",
            "signal": "BUY", "strength": 0.7, "strategy": "tiered_signal",
            "trigger": "CANDLE_CLOSE", "action": "TAKEN", "reason": "GBP25",
        })
        store.record_signal({
            "pair": "ETH-USD", "price": 1800, "regime": "BEAR_TREND",
            "signal": "BUY", "strength": 0.3, "strategy": "tiered_signal",
            "trigger": "CANDLE_CLOSE", "action": "REJECTED", "reason": "WEAK_SIGNAL",
        })
        all_sigs = store.get_all_signals()
        assert len(all_sigs) == 2
        rejected = store.get_all_signals(action="REJECTED")
        assert len(rejected) == 1
        assert rejected[0]["pair"] == "ETH-USD"

    def test_no_500_cap(self, store):
        for i in range(600):
            store.record_signal({
                "pair": "BTC-USD", "price": 70000 + i, "signal": "HOLD",
                "strength": 0.1, "action": "REJECTED", "reason": "HOLD",
            })
        all_sigs = store.get_all_signals(limit=1000)
        assert len(all_sigs) == 600


class TestRegimeChanges:
    def test_record_and_query(self, store):
        store.record_regime_change("BTC-USD", "BULL_TREND", "BEAR_TREND",
                                   {"bullish": 2, "bearish": 5})
        history = store.get_regime_history("BTC-USD")
        assert len(history) == 1
        assert history[0]["old_regime"] == "BULL_TREND"
        assert history[0]["new_regime"] == "BEAR_TREND"
        assert history[0]["bear_signals"] == 5


class TestForecasts:
    def test_record_forecast(self, store):
        store.record_forecast(
            pair="BTC-USD", signal="ENTRY_BOOST", direction="UP",
            confidence=0.8, size_factor=1.2, garch_regime="NORMAL",
            model_votes={"lstm": "UP", "xgb": "UP"}, ta_direction=1,
        )
        with store._lock:
            rows = store._conn.execute("SELECT * FROM forecasts").fetchall()
        assert len(rows) == 1
        assert rows[0]["confidence"] == 0.8


class TestStrategyDecisions:
    def test_record_decision(self, store):
        store.record_strategy_decision(
            pair="ETH-USD", regime="BULL_TREND", strategy="ADX Trend",
            source="v9_pipeline", confidence=0.9, reason="highest score",
        )
        with store._lock:
            rows = store._conn.execute("SELECT * FROM strategy_decisions").fetchall()
        assert len(rows) == 1
        assert rows[0]["selected_strategy"] == "ADX Trend"


class TestAggregateQueries:
    def test_win_rate_by_pair(self, store):
        for _ in range(3):
            store.record_trade(_make_trade("BTC-USD", pnl=1.0))
        for _ in range(2):
            store.record_trade(_make_trade("BTC-USD", pnl=-0.5))
        stats = store.win_rate_by("pair", min_trades=3)
        assert "BTC-USD" in stats
        assert stats["BTC-USD"]["wr"] == 3 / 5

    def test_win_rate_by_strategy(self, store):
        for _ in range(4):
            store.record_trade(_make_trade(strategy="ADX", pnl=2.0))
        store.record_trade(_make_trade(strategy="ADX", pnl=-1.0))
        stats = store.win_rate_by("strategy", min_trades=3)
        assert stats["ADX"]["wr"] == 0.8

    def test_combo_performance(self, store):
        for _ in range(3):
            store.record_trade(_make_trade("BTC-USD", strategy="ADX", regime="BULL_TREND", pnl=1.0))
        combos = store.combo_performance(min_trades=3)
        assert len(combos) == 1
        assert combos[0]["pair"] == "BTC-USD"
        assert combos[0]["wr"] == 1.0

    def test_hour_performance(self, store):
        for _ in range(5):
            store.record_trade(_make_trade(pnl=1.0))
        stats = store.hour_performance(min_trades=3)
        assert len(stats) >= 1


class TestInsights:
    def test_save_and_load(self, store):
        store.save_insight(
            insight_type="combo_blacklist",
            recommendation="Skip BTC-USD + ADX in BEAR",
            pair="BTC-USD", strategy="ADX", regime="BEAR_TREND",
            metric_name="wr", metric_value=0.2,
        )
        insights = store.get_latest_insights("combo_blacklist")
        assert len(insights) == 1
        assert insights[0]["pair"] == "BTC-USD"
        assert insights[0]["applied"] == 0

    def test_mark_applied(self, store):
        store.save_insight("test_type", "test recommendation")
        insights = store.get_unapplied_insights()
        assert len(insights) == 1
        store.mark_insight_applied(insights[0]["id"])
        unapplied = store.get_unapplied_insights()
        assert len(unapplied) == 0


class TestThreadSafety:
    def test_concurrent_writes(self, store):
        errors = []

        def write_trades(n):
            try:
                for i in range(n):
                    store.record_trade(_make_trade(f"PAIR-{i}", pnl=float(i)))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=write_trades, args=(20,)) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert store.trade_count() == 80
