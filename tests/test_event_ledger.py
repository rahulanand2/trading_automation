"""Tests for data/event_ledger.py — SQLite append-only event log."""
import threading
import pytest
from data.event_ledger import EventLedger


@pytest.fixture
def ledger():
    """In-memory ledger for tests."""
    l = EventLedger(db_path=":memory:", session_id="test_session")
    yield l
    l.close()


class TestEventLedger:
    def test_record_and_query_round_trip(self, ledger):
        ledger.record("trade_open", pair="ETH-USD", data={"size": 10.0})
        ledger.record("trade_close", pair="ETH-USD", data={"pnl": 1.5})
        ledger.record("trade_open", pair="SOL-USD", data={"size": 5.0})

        all_events = ledger.query()
        assert len(all_events) == 3

        opens = ledger.query(event_type="trade_open")
        assert len(opens) == 2

        eth = ledger.query(pair="ETH-USD")
        assert len(eth) == 2

    def test_query_limit(self, ledger):
        for i in range(10):
            ledger.record("tick", data={"i": i})
        result = ledger.query(limit=3)
        assert len(result) == 3

    def test_count(self, ledger):
        ledger.record("a", pair="X")
        ledger.record("a", pair="Y")
        ledger.record("b", pair="X")
        assert ledger.count(event_type="a") == 2
        assert ledger.count(pair="X") == 2
        assert ledger.count(event_type="a", pair="X") == 1

    def test_data_json_parsing(self, ledger):
        ledger.record("test", data={"nested": {"key": [1, 2, 3]}})
        result = ledger.query(event_type="test")
        assert result[0]["data"]["nested"]["key"] == [1, 2, 3]

    def test_session_id(self, ledger):
        assert ledger.session_id == "test_session"
        result = ledger.query()
        # No events yet after fixture creation
        ledger.record("test")
        result = ledger.query()
        assert result[0]["session_id"] == "test_session"

    def test_config_snapshot(self, ledger):
        ledger.save_config_snapshot({"sl": 0.03, "tp": 0.09})
        # Just verify it doesn't crash — config snapshots are in separate table

    def test_learning_state_round_trip(self, ledger):
        ledger.save_learning_state(
            pair="ETH-USD", regime="BULL_TREND",
            wins=5, losses=3, total_pnl=12.5,
            wilson_lower=0.35, ev_per_trade=1.56,
        )
        state = ledger.get_latest_learning_state("ETH-USD", "BULL_TREND")
        assert state is not None
        assert state["wins"] == 5
        assert state["losses"] == 3
        assert abs(state["wilson_lower"] - 0.35) < 0.01

    def test_get_all_learning_states(self, ledger):
        ledger.save_learning_state("ETH-USD", "BULL", 5, 3, 10.0)
        ledger.save_learning_state("SOL-USD", "BEAR", 2, 8, -5.0)
        # Overwrite ETH-USD BULL with newer data
        ledger.save_learning_state("ETH-USD", "BULL", 7, 4, 15.0)

        states = ledger.get_all_learning_states()
        assert len(states) == 2  # Latest per pair+regime
        eth_state = [s for s in states if s["pair"] == "ETH-USD"][0]
        assert eth_state["wins"] == 7

    def test_thread_safety(self, ledger):
        """Concurrent writes should not corrupt the database."""
        errors = []

        def writer(n):
            try:
                for i in range(50):
                    ledger.record(f"thread_{n}", data={"i": i})
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert ledger.count() == 200  # 4 threads × 50 events

    def test_record_without_data(self, ledger):
        ledger.record("heartbeat")
        result = ledger.query(event_type="heartbeat")
        assert len(result) == 1
        assert result[0]["data"] is None

    def test_record_without_pair(self, ledger):
        ledger.record("system_start", data={"version": "1.0"})
        result = ledger.query(event_type="system_start")
        assert result[0]["pair"] is None
