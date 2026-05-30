"""Tests for execution/fill_tracker.py — Unified fill tracking."""
import os
import pytest
from execution.fill_tracker import FillTracker


@pytest.fixture
def ft(tmp_path):
    db_path = str(tmp_path / "test_fills.db")
    tracker = FillTracker(db_path=db_path)
    yield tracker
    tracker.close()


class TestRecordFill:
    def test_record_basic_fill(self, ft):
        fill_id = ft.record_fill({
            "platform": "coinbase", "instrument": "BTC-USD",
            "direction": 1, "requested_price": 65000.0,
            "fill_price": 65010.0, "quantity": 0.01,
            "fees": 3.90,
        })
        assert fill_id is not None
        fills = ft.get_fills_today()
        assert len(fills) == 1
        assert fills[0]["instrument"] == "BTC-USD"

    def test_slippage_computed_correctly(self, ft):
        ft.record_fill({
            "platform": "coinbase", "instrument": "BTC-USD",
            "direction": 1, "requested_price": 100.0,
            "fill_price": 100.10, "quantity": 1.0,
        })
        fills = ft.get_fills_today()
        # Slippage = |1 * (100.10 - 100.0) / 100.0| * 10000 = 10 bps
        assert fills[0]["slippage_bps"] == pytest.approx(10.0, abs=0.5)

    def test_zero_slippage_when_no_requested_price(self, ft):
        ft.record_fill({
            "platform": "polymarket", "instrument": "BTC>100K",
            "direction": 1, "fill_price": 0.65, "quantity": 100,
        })
        fills = ft.get_fills_today()
        assert fills[0]["slippage_bps"] == 0.0

    def test_multiple_fills(self, ft):
        for i in range(5):
            ft.record_fill({
                "platform": "coinbase", "instrument": f"PAIR-{i}",
                "direction": 1, "fill_price": 100.0, "quantity": 1.0,
            })
        fills = ft.get_fills_today()
        assert len(fills) == 5


class TestSlippageStats:
    def test_empty_platform(self, ft):
        stats = ft.get_slippage_stats("coinbase")
        assert stats["fill_count"] == 0
        assert stats["avg_slippage_bps"] == 0.0

    def test_stats_computed(self, ft):
        for price in [100.05, 100.10, 100.15]:
            ft.record_fill({
                "platform": "coinbase", "instrument": "BTC-USD",
                "direction": 1, "requested_price": 100.0,
                "fill_price": price, "quantity": 1.0,
                "fees": 0.50, "execution_latency_ms": 50,
            })
        stats = ft.get_slippage_stats("coinbase")
        assert stats["fill_count"] == 3
        assert stats["avg_slippage_bps"] > 0
        assert stats["max_slippage_bps"] >= stats["avg_slippage_bps"]
        assert stats["total_fees"] == pytest.approx(1.50)
        assert stats["avg_latency_ms"] == pytest.approx(50.0)


class TestExecutionQualityReport:
    def test_empty_report(self, ft):
        report = ft.get_execution_quality_report()
        assert report["total_fills"] == 0
        assert report["total_fees"] == 0.0

    def test_multi_platform_report(self, ft):
        ft.record_fill({
            "platform": "coinbase", "instrument": "BTC-USD",
            "direction": 1, "fill_price": 65000.0, "quantity": 0.01,
            "fees": 3.90,
        })
        ft.record_fill({
            "platform": "polymarket", "instrument": "BTC>100K",
            "direction": 1, "fill_price": 0.65, "quantity": 100,
            "fees": 0.0,
        })
        report = ft.get_execution_quality_report()
        assert report["total_fills"] == 2
        assert "coinbase" in report["platforms"]
        assert "polymarket" in report["platforms"]


class TestFiltering:
    def test_filter_by_platform(self, ft):
        ft.record_fill({"platform": "coinbase", "instrument": "BTC-USD",
                         "direction": 1, "fill_price": 100, "quantity": 1})
        ft.record_fill({"platform": "polymarket", "instrument": "X",
                         "direction": 1, "fill_price": 0.5, "quantity": 100})
        coinbase_fills = ft.get_fills(platform="coinbase")
        assert len(coinbase_fills) == 1
        assert coinbase_fills[0]["platform"] == "coinbase"
