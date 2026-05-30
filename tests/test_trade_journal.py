"""Tests for Trade Outcome Journal — Phase 1, Task 1.1."""
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from core.journal.trade_journal import (
    FILLED_15M, FILLED_1H, FILLED_4H, FILLED_24H, FILLED_ALL,
    HORIZONS, JournalEntry, TradeJournal,
)
from core.journal.outcome_filler import OutcomeFiller


# ── TradeJournal Tests ──────────────────────────────────────────────────


class TestJournalRecord:
    @pytest.fixture
    def journal(self):
        j = TradeJournal(db_path=":memory:", session_id="test_session")
        yield j
        j.close()

    def test_record_taken_signal(self, journal):
        entry = JournalEntry(
            pair="BTC-USD", price=50000.0, action="TAKEN",
            direction=1, signal_strength=0.75,
            regime="BULL_TREND", strategy="tiered_signal",
            trigger_type="candle_close",
            pair_score=85.0, size_gbp=15.0,
            position_count=2, portfolio_value=195.0,
            cash_available=100.0, drawdown_pct=0.02,
            trade_id="T001",
        )
        entry_id = journal.record(entry)
        assert entry_id.startswith("j_")
        assert journal.count() == 1
        assert journal.count("TAKEN") == 1

    def test_record_rejected_signal(self, journal):
        entry = JournalEntry(
            pair="ETH-USD", price=3000.0, action="REJECTED",
            direction=1, signal_strength=0.3,
            regime="BEAR_TREND", strategy="tiered_signal",
            rejection_reason="WEAK_SIGNAL",
            pair_score=45.0,
        )
        entry_id = journal.record(entry)
        assert entry_id.startswith("j_")
        assert journal.count("REJECTED") == 1
        assert journal.count("TAKEN") == 0

    def test_record_with_context(self, journal):
        entry = JournalEntry(
            pair="SOL-USD", price=150.0, action="TAKEN",
            direction=-1, signal_strength=0.6,
            context={"v9_strategy": "momentum_breakout", "score": 72},
            trade_id="T002",
        )
        entry_id = journal.record(entry)
        entries = journal.get_entries(pair="SOL-USD")
        assert len(entries) == 1
        assert entries[0]["direction"] == -1
        assert '"v9_strategy"' in entries[0]["context_json"]

    def test_multiple_entries(self, journal):
        for i in range(10):
            journal.record(JournalEntry(
                pair=f"PAIR{i}-USD", price=100.0 + i,
                action="TAKEN" if i % 3 == 0 else "REJECTED",
                rejection_reason="LOW_SCORE" if i % 3 != 0 else "",
            ))
        assert journal.count() == 10
        assert journal.count("TAKEN") == 4  # 0,3,6,9
        assert journal.count("REJECTED") == 6


class TestJournalQueries:
    @pytest.fixture
    def journal(self):
        j = TradeJournal(db_path=":memory:", session_id="test_session")
        # Seed with diverse entries
        entries = [
            JournalEntry(pair="BTC-USD", price=50000, action="TAKEN",
                         direction=1, strategy="tiered_signal", regime="BULL_TREND",
                         trade_id="T001"),
            JournalEntry(pair="ETH-USD", price=3000, action="REJECTED",
                         direction=1, strategy="tiered_signal", regime="BEAR_TREND",
                         rejection_reason="BEAR_TREND"),
            JournalEntry(pair="SOL-USD", price=150, action="REJECTED",
                         direction=1, strategy="multi_strategy", regime="BULL_TREND",
                         rejection_reason="WEAK_SIGNAL"),
            JournalEntry(pair="BTC-USD", price=51000, action="TAKEN",
                         direction=1, strategy="tiered_signal", regime="BULL_TREND",
                         trade_id="T002"),
            JournalEntry(pair="ETH-USD", price=3100, action="REJECTED",
                         direction=-1, strategy="tiered_signal", regime="BEAR_TREND",
                         rejection_reason="SHORT_BLOCKED:no_indicators"),
        ]
        for e in entries:
            j.record(e)
        yield j
        j.close()

    def test_filter_by_action(self, journal):
        taken = journal.get_entries(action="TAKEN")
        assert len(taken) == 2
        rejected = journal.get_entries(action="REJECTED")
        assert len(rejected) == 3

    def test_filter_by_pair(self, journal):
        btc = journal.get_entries(pair="BTC-USD")
        assert len(btc) == 2
        assert all(e["pair"] == "BTC-USD" for e in btc)

    def test_filter_by_strategy(self, journal):
        multi = journal.get_entries(strategy="multi_strategy")
        assert len(multi) == 1
        assert multi[0]["pair"] == "SOL-USD"

    def test_filter_by_regime(self, journal):
        bear = journal.get_entries(regime="BEAR_TREND")
        assert len(bear) == 2

    def test_filter_by_rejection_reason(self, journal):
        weak = journal.get_entries(rejection_reason="WEAK_SIGNAL")
        assert len(weak) == 1
        assert weak[0]["pair"] == "SOL-USD"

    def test_combined_filters(self, journal):
        result = journal.get_entries(action="REJECTED", pair="ETH-USD")
        assert len(result) == 2

    def test_limit(self, journal):
        result = journal.get_entries(limit=2)
        assert len(result) == 2


class TestOutcomeFilling:
    @pytest.fixture
    def journal(self):
        j = TradeJournal(db_path=":memory:", session_id="test_session")
        yield j
        j.close()

    def test_fill_single_horizon(self, journal):
        entry_id = journal.record(JournalEntry(
            pair="BTC-USD", price=50000.0, action="TAKEN",
            direction=1,
        ))
        journal.fill_outcome(entry_id, "15m", 50500.0)

        entries = journal.get_entries(pair="BTC-USD")
        assert len(entries) == 1
        e = entries[0]
        assert e["price_15m"] == 50500.0
        assert e["outcome_15m"] == pytest.approx(0.01)  # 1% up, long = +1%
        assert e["outcome_filled"] == FILLED_15M

    def test_fill_multiple_horizons(self, journal):
        entry_id = journal.record(JournalEntry(
            pair="ETH-USD", price=3000.0, action="REJECTED",
            direction=1,
        ))
        journal.fill_outcome(entry_id, "15m", 3030.0)  # +1%
        journal.fill_outcome(entry_id, "1h", 3090.0)   # +3%

        entries = journal.get_entries(pair="ETH-USD")
        e = entries[0]
        assert e["outcome_15m"] == pytest.approx(0.01)
        assert e["outcome_1h"] == pytest.approx(0.03)
        assert e["outcome_filled"] == FILLED_15M | FILLED_1H

    def test_fill_all_horizons(self, journal):
        entry_id = journal.record(JournalEntry(
            pair="SOL-USD", price=100.0, action="TAKEN", direction=1,
        ))
        journal.fill_outcome(entry_id, "15m", 101.0)
        journal.fill_outcome(entry_id, "1h", 102.0)
        journal.fill_outcome(entry_id, "4h", 105.0)
        journal.fill_outcome(entry_id, "24h", 110.0)

        entries = journal.get_entries(pair="SOL-USD")
        e = entries[0]
        assert e["outcome_filled"] == FILLED_ALL
        assert e["outcome_24h"] == pytest.approx(0.10)

    def test_short_direction_outcome(self, journal):
        entry_id = journal.record(JournalEntry(
            pair="BTC-USD", price=50000.0, action="TAKEN",
            direction=-1,  # SHORT
        ))
        # Price drops 2% — good for short
        journal.fill_outcome(entry_id, "1h", 49000.0)

        entries = journal.get_entries(pair="BTC-USD")
        e = entries[0]
        # raw_pct = -2%, direction = -1, outcome = +2%
        assert e["outcome_1h"] == pytest.approx(0.02)

    def test_pending_outcomes_query(self, journal):
        # Record 3 entries
        id1 = journal.record(JournalEntry(pair="A-USD", price=100, action="TAKEN"))
        id2 = journal.record(JournalEntry(pair="B-USD", price=200, action="REJECTED"))
        id3 = journal.record(JournalEntry(pair="C-USD", price=300, action="TAKEN"))

        # Fill all horizons for id1
        for label, _, _ in HORIZONS:
            journal.fill_outcome(id1, label, 105.0)

        # Only id2 and id3 should be pending
        pending = journal.get_pending_outcomes()
        assert len(pending) == 2
        pending_ids = {p["entry_id"] for p in pending}
        assert id2 in pending_ids
        assert id3 in pending_ids


class TestTradeOutcome:
    @pytest.fixture
    def journal(self):
        j = TradeJournal(db_path=":memory:", session_id="test_session")
        yield j
        j.close()

    def test_record_trade_outcome(self, journal):
        journal.record(JournalEntry(
            pair="BTC-USD", price=50000, action="TAKEN",
            trade_id="T001",
        ))
        journal.record_trade_outcome(
            trade_id="T001",
            pnl_gbp=2.50,
            pnl_pct=0.05,
            exit_reason="TAKE_PROFIT",
            duration_min=45.0,
        )

        entries = journal.get_entries(pair="BTC-USD")
        e = entries[0]
        assert e["trade_pnl_gbp"] == pytest.approx(2.50)
        assert e["trade_pnl_pct"] == pytest.approx(0.05)
        assert e["trade_exit_reason"] == "TAKE_PROFIT"
        assert e["trade_duration_min"] == pytest.approx(45.0)

    def test_trade_outcome_only_updates_taken(self, journal):
        journal.record(JournalEntry(
            pair="ETH-USD", price=3000, action="REJECTED",
            trade_id="T001",
        ))
        journal.record_trade_outcome(
            trade_id="T001", pnl_gbp=1.0, pnl_pct=0.01,
            exit_reason="TP", duration_min=10,
        )
        entries = journal.get_entries(pair="ETH-USD")
        assert entries[0]["trade_pnl_gbp"] is None  # Not updated (REJECTED)


class TestAnalytics:
    @pytest.fixture
    def journal(self):
        j = TradeJournal(db_path=":memory:", session_id="test_session")
        # Create entries with filled outcomes
        # TAKEN signals
        for i in range(10):
            eid = j.record(JournalEntry(
                pair="BTC-USD", price=50000, action="TAKEN",
                direction=1, strategy="tiered_signal",
                trade_id=f"T{i:03d}",
            ))
            j.fill_outcome(eid, "1h", 50000 + (i * 100))  # varying outcomes

        # REJECTED signals — WEAK_SIGNAL (would have been profitable)
        for i in range(8):
            eid = j.record(JournalEntry(
                pair="ETH-USD", price=3000, action="REJECTED",
                direction=1, rejection_reason="WEAK_SIGNAL",
            ))
            j.fill_outcome(eid, "1h", 3060.0)  # +2% each

        # REJECTED signals — BEAR_TREND (correctly rejected)
        for i in range(6):
            eid = j.record(JournalEntry(
                pair="SOL-USD", price=100, action="REJECTED",
                direction=1, rejection_reason="BEAR_TREND",
            ))
            j.fill_outcome(eid, "1h", 97.0)  # -3% each

        yield j
        j.close()

    def test_rejection_analysis(self, journal):
        analysis = journal.rejection_analysis(min_entries=3)
        assert len(analysis) == 2

        # WEAK_SIGNAL should have positive avg outcome (over-filtering)
        weak = next(a for a in analysis if a["rejection_reason"] == "WEAK_SIGNAL")
        assert weak["total"] == 8
        assert weak["avg_outcome_1h"] > 0  # Would have been profitable

        # BEAR_TREND should have negative avg outcome (correct rejection)
        bear = next(a for a in analysis if a["rejection_reason"] == "BEAR_TREND")
        assert bear["total"] == 6
        assert bear["avg_outcome_1h"] < 0  # Correctly blocked

    def test_gate_effectiveness(self, journal):
        gates = journal.gate_effectiveness()
        assert len(gates) >= 1

        # WEAK_SIGNAL gate should show OVER_FILTERING
        weak_gate = next((g for g in gates if g["gate"] == "WEAK_SIGNAL"), None)
        if weak_gate:
            assert weak_gate["verdict"] == "OVER_FILTERING"

        # BEAR_TREND gate should show EFFECTIVE
        bear_gate = next((g for g in gates if g["gate"] == "BEAR_TREND"), None)
        if bear_gate:
            assert bear_gate["verdict"] == "EFFECTIVE"

    def test_strategy_forward_returns(self, journal):
        returns = journal.strategy_forward_returns(min_entries=3)
        assert len(returns) >= 1
        ts = next(r for r in returns if r["strategy"] == "tiered_signal")
        assert ts["total"] == 10

    def test_generate_report(self, journal):
        report = journal.generate_report()
        assert report["total_entries"] == 24
        assert report["taken"] == 10
        assert report["rejected"] == 14
        assert 0 < report["take_rate"] < 1
        assert isinstance(report["rejection_analysis"], list)
        assert isinstance(report["gate_effectiveness"], list)
        assert isinstance(report["strategy_returns"], list)


# ── OutcomeFiller Tests ─────────────────────────────────────────────────


class TestOutcomeFiller:
    @pytest.fixture
    def setup(self):
        journal = TradeJournal(db_path=":memory:", session_id="test_session")
        prices = {"BTC-USD": 51000.0, "ETH-USD": 3100.0}
        get_price = MagicMock(side_effect=lambda pair: prices.get(pair))
        filler = OutcomeFiller(journal, get_price, check_interval_s=0.1)
        yield journal, filler, get_price
        filler.stop()
        journal.close()

    def test_filler_stats_initial(self, setup):
        _, filler, _ = setup
        stats = filler.stats()
        assert stats["checks"] == 0
        assert stats["filled"] == 0
        assert stats["errors"] == 0

    def test_fill_now_no_pending(self, setup):
        journal, filler, _ = setup
        filler.fill_now()
        stats = filler.stats()
        assert stats["checks"] == 1
        assert stats["filled"] == 0

    def test_fill_now_with_old_entries(self, setup):
        journal, filler, _ = setup
        # Insert an entry with a timestamp far in the past
        entry_id = journal.record(JournalEntry(
            pair="BTC-USD", price=50000.0, action="TAKEN", direction=1,
        ))
        # Manually set ts to 2 hours ago so 15m and 1h horizons are eligible
        journal._conn.execute(
            "UPDATE journal_entries SET ts=? WHERE entry_id=?",
            (
                (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
                entry_id,
            ),
        )
        journal._conn.commit()

        filler.fill_now()
        stats = filler.stats()
        assert stats["filled"] >= 2  # 15m and 1h should be filled

        entries = journal.get_entries(pair="BTC-USD")
        e = entries[0]
        assert e["price_15m"] == 51000.0
        assert e["price_1h"] == 51000.0
        assert e["outcome_15m"] == pytest.approx(0.02)  # 50000→51000 = +2%

    def test_fill_now_respects_horizon_timing(self, setup):
        journal, filler, _ = setup
        entry_id = journal.record(JournalEntry(
            pair="ETH-USD", price=3000.0, action="REJECTED", direction=1,
        ))
        # Set ts to 30 minutes ago — only 15m should fill, not 1h
        journal._conn.execute(
            "UPDATE journal_entries SET ts=? WHERE entry_id=?",
            (
                (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat(),
                entry_id,
            ),
        )
        journal._conn.commit()

        filler.fill_now()
        entries = journal.get_entries(pair="ETH-USD")
        e = entries[0]
        assert e["price_15m"] == 3100.0
        assert e["outcome_15m"] is not None
        assert e["price_1h"] is None  # Not yet eligible
        assert e["outcome_filled"] == FILLED_15M

    def test_fill_now_handles_missing_price(self, setup):
        journal, filler, get_price = setup
        entry_id = journal.record(JournalEntry(
            pair="UNKNOWN-USD", price=100.0, action="TAKEN", direction=1,
        ))
        journal._conn.execute(
            "UPDATE journal_entries SET ts=? WHERE entry_id=?",
            (
                (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
                entry_id,
            ),
        )
        journal._conn.commit()

        filler.fill_now()
        entries = journal.get_entries(pair="UNKNOWN-USD")
        e = entries[0]
        assert e["price_15m"] is None  # Price not available
        assert e["outcome_filled"] == 0

    def test_start_stop(self, setup):
        _, filler, _ = setup
        filler.start()
        time.sleep(0.05)
        assert filler._thread is not None
        assert filler._thread.is_alive()
        filler.stop()
        assert not filler._thread.is_alive()

    def test_idempotent_start(self, setup):
        _, filler, _ = setup
        filler.start()
        thread1 = filler._thread
        filler.start()  # Second start should be no-op
        assert filler._thread is thread1
        filler.stop()


class TestJournalThreadSafety:
    def test_concurrent_writes(self):
        journal = TradeJournal(db_path=":memory:", session_id="test")
        errors = []

        def write_entries(start_idx):
            for i in range(50):
                try:
                    journal.record(JournalEntry(
                        pair=f"PAIR{start_idx + i}-USD",
                        price=100.0 + i,
                        action="TAKEN" if i % 2 == 0 else "REJECTED",
                    ))
                except Exception as e:
                    errors.append(e)

        threads = [
            threading.Thread(target=write_entries, args=(i * 100,))
            for i in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert journal.count() == 200
        journal.close()


import threading
