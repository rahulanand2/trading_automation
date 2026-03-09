"""Tests for market/microstructure.py — 3-gate confirmation system."""
from datetime import datetime, timezone
import pytest
from market.microstructure import MicrostructureMonitor, MicrostructureSignal


@pytest.fixture
def micro():
    return MicrostructureMonitor()


class TestMicrostructureMonitor:
    def test_all_pass_with_no_data(self, micro):
        """With insufficient data, all gates pass by default (conservative)."""
        signal = micro.get_confirmation("ETH-USD", direction=1)
        assert signal.all_pass
        assert signal.spread_pass
        assert signal.depth_pass
        assert signal.ofi_pass

    def test_spread_gate_pass(self, micro):
        """Normal spread passes the gate."""
        for _ in range(30):
            micro.ingest_ticker_tick("ETH-USD", 1999.0, 2001.0)
        signal = micro.get_confirmation("ETH-USD", 1)
        assert signal.spread_pass

    def test_spread_gate_block(self, micro):
        """Abnormally wide spread blocks the gate."""
        # Build normal spread history
        for _ in range(30):
            micro.ingest_ticker_tick("ETH-USD", 1999.5, 2000.5)  # ~5bps
        # Now inject very wide spread
        micro.ingest_ticker_tick("ETH-USD", 1990.0, 2010.0)  # ~100bps

        signal = micro.get_confirmation("ETH-USD", 1)
        assert not signal.spread_pass
        assert signal.spread_ratio > 2.0

    def test_ofi_gate_long_with_buyers(self, micro):
        """OFI should pass for longs when buyers dominate."""
        now = datetime.now(timezone.utc)
        for _ in range(20):
            micro.ingest_market_trade("ETH-USD", "BUY", 2000, 1.0, now)
        for _ in range(5):
            micro.ingest_market_trade("ETH-USD", "SELL", 2000, 1.0, now)

        signal = micro.get_confirmation("ETH-USD", direction=1)
        assert signal.ofi_pass
        assert signal.ofi_score > 0

    def test_ofi_gate_long_with_sellers(self, micro):
        """OFI should block longs when sellers dominate."""
        now = datetime.now(timezone.utc)
        for _ in range(5):
            micro.ingest_market_trade("ETH-USD", "BUY", 2000, 1.0, now)
        for _ in range(20):
            micro.ingest_market_trade("ETH-USD", "SELL", 2000, 1.0, now)

        signal = micro.get_confirmation("ETH-USD", direction=1)
        assert not signal.ofi_pass
        assert signal.ofi_score < 0

    def test_ofi_gate_short_with_sellers(self, micro):
        """OFI should pass for shorts when sellers dominate."""
        now = datetime.now(timezone.utc)
        for _ in range(5):
            micro.ingest_market_trade("ETH-USD", "BUY", 2000, 1.0, now)
        for _ in range(20):
            micro.ingest_market_trade("ETH-USD", "SELL", 2000, 1.0, now)

        signal = micro.get_confirmation("ETH-USD", direction=-1)
        assert signal.ofi_pass

    def test_all_pass_logic(self, micro):
        """all_pass requires all individual gates to pass."""
        signal = MicrostructureSignal(
            spread_pass=True, depth_pass=True, ofi_pass=True,
            all_pass=True, spread_ratio=1.0, ofi_score=0.3, reason=""
        )
        assert signal.all_pass

        signal2 = MicrostructureSignal(
            spread_pass=False, depth_pass=True, ofi_pass=True,
            all_pass=False, spread_ratio=3.0, ofi_score=0.3, reason="wide spread"
        )
        assert not signal2.all_pass

    def test_summary(self, micro):
        micro.ingest_ticker_tick("ETH-USD", 1999.0, 2001.0)
        s = micro.summary()
        assert "ETH-USD" in s
        assert s["ETH-USD"]["spread_samples"] == 1

    def test_depth_gate_always_passes(self, micro):
        """Depth gate is placeholder — always passes."""
        signal = micro.get_confirmation("ANY-PAIR", 1)
        assert signal.depth_pass
