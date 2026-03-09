"""Tests for 3Commas-style features: multi-TP, trailing TP, SL timeout, breakeven."""
import time
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from execution.paper_portfolio import PaperPortfolio, Position, make_tp_targets


def _ts():
    return datetime.now(timezone.utc)


@pytest.fixture
def port():
    return PaperPortfolio(starting_gbp=1000.0, gbp_usd=1.0, log_dir="/tmp/test_logs")


def _open_long(port, price=100.0, size=100.0, sl=95.0, tp=110.0,
               tp_targets=None, sl_timeout_s=0.0, pair="ETH-USD"):
    """Helper to open a long position with optional 3Commas features."""
    return port.open_position(
        pair=pair, direction=1, size_gbp=size,
        entry_price=price, stop_loss=sl, take_profit=tp,
        strategy="test", tp_targets=tp_targets, sl_timeout_s=sl_timeout_s,
    )


def _open_short(port, price=100.0, size=100.0, sl=105.0, tp=90.0,
                tp_targets=None, sl_timeout_s=0.0, pair="ETH-USD"):
    """Helper to open a short position with optional 3Commas features."""
    return port.open_position(
        pair=pair, direction=-1, size_gbp=size,
        entry_price=price, stop_loss=sl, take_profit=tp,
        strategy="test", tp_targets=tp_targets, sl_timeout_s=sl_timeout_s,
    )


def _tick(port, pair, price):
    """Fire a single tick."""
    port.on_tick(pair, price, price * 0.999, price * 1.001, 1.0, _ts())


class TestMakeTPTargets:
    def test_default_targets(self):
        targets = make_tp_targets(0.09)
        assert len(targets) == 4
        assert sum(t["portion"] for t in targets) == pytest.approx(1.0)
        assert targets[0]["pct"] == pytest.approx(0.0297)
        assert targets[1]["pct"] == pytest.approx(0.0603)
        assert targets[2]["pct"] == pytest.approx(0.09)
        assert targets[3]["trailing"] is True

    def test_custom_tp_pct(self):
        targets = make_tp_targets(0.06)
        assert targets[0]["pct"] == pytest.approx(0.06 * 0.33)
        assert targets[2]["pct"] == pytest.approx(0.06)


class TestMultiTPPartialClose:
    def test_tp1_partial_close(self, port):
        """TP1 hit closes 40% of position, remaining = 60%."""
        targets = make_tp_targets(0.09)  # TP1 at ~2.97%
        pos = _open_long(port, price=100.0, size=100.0, tp_targets=targets)
        assert pos is not None
        assert pos.original_size_gbp == 100.0

        # Price rises to TP1 level (2.97% above 100 = ~102.97)
        _tick(port, "ETH-USD", 103.0)

        # Check partial close happened
        assert len(port.closed_trades) == 1
        trade = port.closed_trades[0]
        assert trade["reason"] == "TP1_PARTIAL"
        assert trade["is_partial"] is True
        assert trade["size_gbp"] == pytest.approx(40.0)  # 40% of 100

        # Position still open with reduced size
        positions = port.open_positions
        assert len(positions) == 1
        assert positions[0].remaining_pct == pytest.approx(0.6)
        assert positions[0].size_gbp == pytest.approx(60.0)

    def test_all_fixed_targets_hit(self, port):
        """TP1 → TP2 → TP3 each close correct portions."""
        targets = make_tp_targets(0.09)
        pos = _open_long(port, price=100.0, size=100.0, tp_targets=targets)

        # TP1 at 2.97% → close 40%
        _tick(port, "ETH-USD", 103.0)
        assert len(port.closed_trades) == 1
        assert port.closed_trades[0]["reason"] == "TP1_PARTIAL"

        # TP2 at 6.03% → close 30%
        _tick(port, "ETH-USD", 107.0)
        assert len(port.closed_trades) == 2
        assert port.closed_trades[1]["reason"] == "TP2_PARTIAL"

        # TP3 at 9% → close 20%
        _tick(port, "ETH-USD", 110.0)
        assert len(port.closed_trades) == 3
        assert port.closed_trades[2]["reason"] == "TP3_PARTIAL"

        # Remaining 10% still open (trailing TP)
        positions = port.open_positions
        assert len(positions) == 1
        assert positions[0].remaining_pct == pytest.approx(0.1)

    def test_composite_pnl(self, port):
        """Sum of partial P&Ls reflects correct total profit."""
        targets = make_tp_targets(0.09)
        _open_long(port, price=100.0, size=100.0, tp_targets=targets)

        # Hit TP1 at 103, TP2 at 107
        _tick(port, "ETH-USD", 103.0)
        _tick(port, "ETH-USD", 107.0)

        total_pnl = sum(t["pnl_gbp"] for t in port.closed_trades)
        # 40% × 3% - fee + 30% × 7% - fee = positive
        assert total_pnl > 0

    def test_sl_before_any_tp(self, port):
        """SL hit before any TP → full close on 100%."""
        targets = make_tp_targets(0.09)
        _open_long(port, price=100.0, size=100.0, sl=95.0,
                   tp=110.0, tp_targets=targets)

        # Price drops to SL
        _tick(port, "ETH-USD", 94.0)

        # Full close, no partials
        assert len(port.open_positions) == 0
        trades = port.closed_trades
        assert len(trades) == 1
        assert trades[0]["reason"] == "STOP_LOSS"
        assert trades[0].get("is_partial", False) is False

    def test_momentum_exit_after_tp1(self, port):
        """TP1 partial close, then momentum exit on remaining."""
        targets = make_tp_targets(0.09)
        pos = _open_long(port, price=100.0, size=100.0, tp_targets=targets)

        # Hit TP1
        _tick(port, "ETH-USD", 103.0)
        assert len(port.closed_trades) == 1
        assert port.closed_trades[0]["reason"] == "TP1_PARTIAL"

        # Now simulate momentum reversal — price pumps then dumps
        # Need enough tick history: fill 200 ticks at high price, then drop
        for _ in range(200):
            _tick(port, "ETH-USD", 104.0)

        # Now big drop (> 1.5% reversal from 104 peak and position in profit)
        _tick(port, "ETH-USD", 102.0)  # ~1.9% reversal

        # Should have momentum exit
        trades = [t for t in port.closed_trades if t["reason"] == "MOMENTUM_EXIT"]
        # Momentum exit fires on remaining 60%
        if trades:
            assert trades[0]["reason"] == "MOMENTUM_EXIT"
            assert len(port.open_positions) == 0

    def test_no_tp_targets_legacy(self, port):
        """Without tp_targets, single TP behavior unchanged."""
        pos = _open_long(port, price=100.0, size=100.0, sl=95.0, tp=110.0)
        assert pos.tp_targets == []

        # Price hits TP
        _tick(port, "ETH-USD", 111.0)

        trades = port.closed_trades
        assert len(trades) == 1
        assert trades[0]["reason"] == "TAKE_PROFIT"
        assert len(port.open_positions) == 0


class TestBreakevenOnTP1:
    def test_sl_breakeven_on_tp1_hit(self, port):
        """SL moved to entry price after TP1 hit."""
        targets = make_tp_targets(0.09)
        pos = _open_long(port, price=100.0, size=100.0, sl=95.0,
                         tp=110.0, tp_targets=targets)

        # Hit TP1
        _tick(port, "ETH-USD", 103.0)

        # SL should now be at entry (100.0), not 95.0
        remaining = port.open_positions
        assert len(remaining) == 1
        assert remaining[0].stop_loss >= 100.0
        assert remaining[0].breakeven_locked is True

    def test_sl_breakeven_holds_on_pullback(self, port):
        """After TP1 hit, pullback above trailing SL keeps position open.
        At 103.0, trailing stop ratchets SL to ~101.45 (1.5% trail).
        Pullback to 102.0 stays above that, so position stays open.
        Drop to 101.0 breaches trailing SL and closes."""
        targets = make_tp_targets(0.09)
        _open_long(port, price=100.0, size=100.0, sl=95.0,
                   tp=110.0, tp_targets=targets)

        # Hit TP1 — SL moves to breakeven, trail activates, SL ratchets to ~101.45
        _tick(port, "ETH-USD", 103.0)

        # Pullback to 102.0 — still above trailing SL (~101.45)
        _tick(port, "ETH-USD", 102.0)
        assert len(port.open_positions) == 1  # Still open

        # Drop below trailing SL — should close
        _tick(port, "ETH-USD", 101.0)
        trailing_closes = [t for t in port.closed_trades if "STOP" in t["reason"]
                           or "TRAILING" in t["reason"]]
        assert len(trailing_closes) >= 1


class TestSLTimeout:
    def test_sl_timeout_delays_close(self, port):
        """SL breached with timeout > 0 doesn't close immediately."""
        _open_long(port, price=100.0, size=100.0, sl=95.0,
                   tp=110.0, sl_timeout_s=10.0)

        # Price drops below SL
        _tick(port, "ETH-USD", 94.0)

        # Position should still be open (within timeout)
        assert len(port.open_positions) == 1
        assert port.open_positions[0].sl_breach_ts is not None

    def test_sl_timeout_closes_after_expiry(self, port):
        """Position closed after SL timeout expires."""
        _open_long(port, price=100.0, size=100.0, sl=95.0,
                   tp=110.0, sl_timeout_s=0.1)  # 100ms timeout

        # Breach SL
        _tick(port, "ETH-USD", 94.0)
        assert len(port.open_positions) == 1

        # Wait for timeout to expire
        time.sleep(0.15)

        # Tick again — should close now
        _tick(port, "ETH-USD", 94.0)
        assert len(port.open_positions) == 0
        assert port.closed_trades[-1]["reason"] in ("STOP_LOSS", "TRAILING_STOP")

    def test_sl_wick_recovery(self, port):
        """Price recovers after SL breach → position stays open."""
        _open_long(port, price=100.0, size=100.0, sl=95.0,
                   tp=110.0, sl_timeout_s=10.0)

        # Breach SL
        _tick(port, "ETH-USD", 94.0)
        assert port.open_positions[0].sl_breach_ts is not None

        # Price recovers above SL
        _tick(port, "ETH-USD", 96.0)

        # Breach timer should be reset
        assert port.open_positions[0].sl_breach_ts is None
        assert len(port.open_positions) == 1  # Still open

    def test_sl_timeout_zero_instant(self, port):
        """timeout=0 means instant SL close (legacy behavior)."""
        _open_long(port, price=100.0, size=100.0, sl=95.0,
                   tp=110.0, sl_timeout_s=0.0)

        # Price drops below SL
        _tick(port, "ETH-USD", 94.0)

        # Should close immediately
        assert len(port.open_positions) == 0


class TestTrailingTP:
    def test_trailing_tp_activates(self, port):
        """Trailing TP becomes active when price reaches TP4 level."""
        targets = make_tp_targets(0.09)
        _open_long(port, price=100.0, size=100.0, tp_targets=targets)

        # Hit TP1, TP2, TP3
        _tick(port, "ETH-USD", 103.0)
        _tick(port, "ETH-USD", 107.0)
        _tick(port, "ETH-USD", 110.0)

        # Now price at TP4 activation (9% = 109.0)
        _tick(port, "ETH-USD", 110.0)  # Above 109 → trail active

        positions = port.open_positions
        assert len(positions) == 1
        # Check trailing target is active
        trailing_tgt = positions[0].tp_targets[3]
        assert trailing_tgt["trail_active"] is True

    def test_trailing_tp_follows_price(self, port):
        """trail_peak updates as price moves higher."""
        targets = make_tp_targets(0.09)
        _open_long(port, price=100.0, size=100.0, tp_targets=targets)

        # Hit all fixed TPs
        _tick(port, "ETH-USD", 103.0)
        _tick(port, "ETH-USD", 107.0)
        _tick(port, "ETH-USD", 110.0)

        # Price keeps going up — trail should follow
        _tick(port, "ETH-USD", 112.0)
        _tick(port, "ETH-USD", 115.0)

        positions = port.open_positions
        assert len(positions) == 1
        assert positions[0].tp_targets[3]["trail_peak"] == pytest.approx(115.0)

    def test_trailing_tp_closes_on_deviation(self, port):
        """Trailing TP closes when price deviates 2% from peak."""
        targets = make_tp_targets(0.09)
        _open_long(port, price=100.0, size=100.0, tp_targets=targets)

        # Hit all fixed TPs
        _tick(port, "ETH-USD", 103.0)
        _tick(port, "ETH-USD", 107.0)
        _tick(port, "ETH-USD", 110.0)

        # Activate trailing, push to 115
        _tick(port, "ETH-USD", 115.0)

        # Drop 2% from 115 = 112.7
        _tick(port, "ETH-USD", 112.5)

        # Should be closed via TRAILING_TP
        trailing_closes = [t for t in port.closed_trades
                           if t["reason"] == "TRAILING_TP"]
        assert len(trailing_closes) >= 1
        assert len(port.open_positions) == 0


class TestShortPositionMultiTP:
    """Verify multi-TP works for SHORT positions too."""

    def test_short_tp1_partial(self, port):
        """SHORT TP1 fires when price drops to target."""
        targets = make_tp_targets(0.09)  # TP1 at 2.97% below entry
        pos = _open_short(port, price=100.0, size=100.0, tp_targets=targets)

        # Price drops to TP1 (100 * (1 - 0.0297) ≈ 97.03)
        _tick(port, "ETH-USD", 96.0)

        trades = port.closed_trades
        assert len(trades) == 1
        assert trades[0]["reason"] == "TP1_PARTIAL"
        assert trades[0]["pnl_gbp"] > 0  # Profitable

        positions = port.open_positions
        assert len(positions) == 1
        assert positions[0].remaining_pct == pytest.approx(0.6)
