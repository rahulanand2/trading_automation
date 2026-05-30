"""Tests for core.execution.smart_order_router — SmartOrderRouter."""
import threading

import pytest

from core.execution.smart_order_router import (
    ExecutionPlan,
    FillRecord,
    SmartOrderRouter,
)


@pytest.fixture
def router():
    return SmartOrderRouter()


# ==============================================================
# Execution plan basics
# ==============================================================

class TestPlanBasics:
    def test_approved_normal_trade(self, router):
        plan = router.plan_execution(
            pair="ETH-USD", direction=1, base_size_gbp=15.0,
            live_price=2000.0, spread_bps=10.0,
        )
        assert plan.approved
        assert plan.adjusted_size_gbp == 15.0
        assert plan.rejection_reason == ""

    def test_fill_price_above_mid_for_long(self, router):
        plan = router.plan_execution(
            pair="ETH-USD", direction=1, base_size_gbp=15.0,
            live_price=2000.0, spread_bps=10.0,
        )
        assert plan.fill_price > 2000.0

    def test_fill_price_below_mid_for_short(self, router):
        plan = router.plan_execution(
            pair="ETH-USD", direction=-1, base_size_gbp=15.0,
            live_price=2000.0, spread_bps=10.0,
        )
        assert plan.fill_price < 2000.0

    def test_estimated_fees_positive(self, router):
        plan = router.plan_execution(
            pair="ETH-USD", direction=1, base_size_gbp=15.0,
            live_price=2000.0, spread_bps=10.0,
        )
        assert plan.estimated_fee_gbp > 0
        assert plan.estimated_slippage_pct > 0
        assert plan.estimated_round_trip_cost_pct > 0


# ==============================================================
# Spread gate
# ==============================================================

class TestSpreadGate:
    def test_reject_wide_spread(self, router):
        plan = router.plan_execution(
            pair="ILLIQUID-USD", direction=1, base_size_gbp=15.0,
            live_price=1.0, spread_bps=70.0,
        )
        assert not plan.approved
        assert "SPREAD_TOO_WIDE" in plan.rejection_reason

    def test_accept_tight_spread(self, router):
        plan = router.plan_execution(
            pair="BTC-USD", direction=1, base_size_gbp=15.0,
            live_price=50000.0, spread_bps=5.0,
        )
        assert plan.approved

    def test_borderline_spread_accepted(self, router):
        plan = router.plan_execution(
            pair="ALT-USD", direction=1, base_size_gbp=15.0,
            live_price=10.0, spread_bps=59.0,
        )
        # 59 < 60 threshold → should be approved (unless cost gate rejects)
        # With default TP=9%, cost at 59bps is manageable
        assert plan.approved or "COST_EXCEEDS_EDGE" in plan.rejection_reason


# ==============================================================
# Spread-adjusted sizing
# ==============================================================

class TestSpreadSizing:
    def test_no_penalty_below_threshold(self, router):
        plan = router.plan_execution(
            pair="ETH-USD", direction=1, base_size_gbp=20.0,
            live_price=2000.0, spread_bps=10.0,
        )
        assert plan.adjusted_size_gbp == 20.0

    def test_penalty_above_threshold(self, router):
        plan = router.plan_execution(
            pair="ALT-USD", direction=1, base_size_gbp=20.0,
            live_price=5.0, spread_bps=30.0,
        )
        # 30bps: 15bps excess / 30 scale = 0.50 → capped at 0.50
        # → 20 × (1 - 0.50) = 10.0
        assert plan.approved
        assert plan.adjusted_size_gbp < 20.0
        assert plan.adjusted_size_gbp == pytest.approx(10.0)

    def test_max_penalty_cap(self, router):
        plan = router.plan_execution(
            pair="ALT-USD", direction=1, base_size_gbp=20.0,
            live_price=5.0, spread_bps=50.0,
        )
        # 50bps: 35bps excess / 30 scale = 1.17 → capped at 0.50
        # → 20 × 0.50 = 10.0
        assert plan.adjusted_size_gbp == pytest.approx(10.0)

    def test_min_size_enforced(self, router):
        # Very wide spread on small position → should hit min
        plan = router.plan_execution(
            pair="MICRO-USD", direction=1, base_size_gbp=8.0,
            live_price=0.01, spread_bps=50.0,
        )
        assert plan.adjusted_size_gbp >= router.MIN_SIZE_GBP

    def test_size_too_small_rejected(self, router):
        # Use a base size so small that even after min clamp it won't help
        # The _adjust_size clamps at MIN_SIZE_GBP=5.0, so we need base < 5.0
        # AND spread penalty to bring it below 5.0 before clamp
        # Actually, _adjust_size always returns max(adjusted, MIN_SIZE_GBP)
        # So we need base_size < MIN_SIZE_GBP to trigger SIZE_TOO_SMALL
        plan = router.plan_execution(
            pair="MICRO-USD", direction=1, base_size_gbp=4.0,
            live_price=0.01, spread_bps=5.0,  # No penalty, size stays 4.0
        )
        assert not plan.approved
        assert "SIZE_TOO_SMALL" in plan.rejection_reason


# ==============================================================
# Order type selection
# ==============================================================

class TestOrderType:
    def test_candle_always_maker(self, router):
        plan = router.plan_execution(
            pair="ETH-USD", direction=1, base_size_gbp=15.0,
            live_price=2000.0, spread_bps=30.0, signal_type="candle",
        )
        assert plan.order_type == "MAKER"
        assert plan.fee_rate == router.MAKER_FEE_RATE

    def test_breakout_tight_spread_maker(self, router):
        plan = router.plan_execution(
            pair="BTC-USD", direction=1, base_size_gbp=15.0,
            live_price=50000.0, spread_bps=10.0, signal_type="breakout",
        )
        assert plan.order_type == "MAKER"

    def test_breakout_wide_spread_taker(self, router):
        plan = router.plan_execution(
            pair="ALT-USD", direction=1, base_size_gbp=15.0,
            live_price=5.0, spread_bps=25.0, signal_type="breakout",
        )
        assert plan.order_type == "TAKER"
        assert plan.fee_rate == router.TAKER_FEE_RATE


# ==============================================================
# Min-profit gate (cost vs edge)
# ==============================================================

class TestMinProfitGate:
    def test_reject_when_cost_too_high(self, router):
        # Very small TP with wide spread → cost should exceed edge
        plan = router.plan_execution(
            pair="ALT-USD", direction=1, base_size_gbp=15.0,
            live_price=5.0, spread_bps=40.0,
            take_profit_pct=0.01,  # Only 1% TP
        )
        # Round-trip cost ≈ 0.4%+0.4%+slippage×2 ≈ 1.2% vs 1% TP
        assert not plan.approved
        assert "COST_EXCEEDS_EDGE" in plan.rejection_reason

    def test_accept_when_edge_sufficient(self, router):
        plan = router.plan_execution(
            pair="ETH-USD", direction=1, base_size_gbp=15.0,
            live_price=2000.0, spread_bps=10.0,
            take_profit_pct=0.09,  # 9% TP — plenty of room
        )
        assert plan.approved

    def test_round_trip_cost_realistic(self, router):
        plan = router.plan_execution(
            pair="ETH-USD", direction=1, base_size_gbp=15.0,
            live_price=2000.0, spread_bps=10.0,
        )
        # With 10bps spread and MAKER fees:
        # Entry fee: 0.4%, exit fee: 0.4%, slippage: ~0.05% × 2
        # Total ≈ 0.9%
        assert 0.005 < plan.estimated_round_trip_cost_pct < 0.02


# ==============================================================
# Slippage model
# ==============================================================

class TestSlippageModel:
    def test_slippage_proportional_to_spread(self, router):
        plan_tight = router.plan_execution(
            pair="BTC-USD", direction=1, base_size_gbp=15.0,
            live_price=50000.0, spread_bps=5.0,
        )
        plan_wide = router.plan_execution(
            pair="ALT-USD", direction=1, base_size_gbp=15.0,
            live_price=5.0, spread_bps=30.0,
        )
        assert plan_wide.estimated_slippage_pct > plan_tight.estimated_slippage_pct

    def test_larger_orders_get_more_slippage(self, router):
        plan_small = router.plan_execution(
            pair="ETH-USD", direction=1, base_size_gbp=10.0,
            live_price=2000.0, spread_bps=15.0,
        )
        plan_large = router.plan_execution(
            pair="ETH-USD", direction=1, base_size_gbp=25.0,
            live_price=2000.0, spread_bps=15.0,
        )
        assert plan_large.estimated_slippage_pct > plan_small.estimated_slippage_pct

    def test_slippage_below_10bps_is_reasonable(self, router):
        plan = router.plan_execution(
            pair="BTC-USD", direction=1, base_size_gbp=15.0,
            live_price=50000.0, spread_bps=5.0,
        )
        # 5bps spread × 50% = 2.5bps slippage
        assert plan.estimated_slippage_pct < 0.001  # < 10bps


# ==============================================================
# Fill tracking
# ==============================================================

class TestFillTracking:
    def test_record_fill(self, router):
        router.record_fill("ETH-USD", 2000.0, 2001.0, 1, 15.0, 10.0)
        assert router.avg_slippage_bps("ETH-USD") > 0

    def test_avg_slippage_empty(self, router):
        assert router.avg_slippage_bps("UNKNOWN") == 0.0

    def test_multiple_fills_averaged(self, router):
        router.record_fill("ETH-USD", 2000.0, 2001.0, 1, 15.0, 10.0)  # 5bps
        router.record_fill("ETH-USD", 2000.0, 2002.0, 1, 15.0, 10.0)  # 10bps
        avg = router.avg_slippage_bps("ETH-USD")
        assert avg == pytest.approx(7.5)

    def test_fill_does_not_crash_on_zero_price(self, router):
        router.record_fill("ETH-USD", 0.0, 2001.0, 1, 15.0, 10.0)
        assert router.avg_slippage_bps("ETH-USD") == 0.0


# ==============================================================
# Statistics and reporting
# ==============================================================

class TestStats:
    def test_initial_stats(self, router):
        s = router.stats()
        assert s["plans_total"] == 0
        assert s["plans_approved"] == 0
        assert s["approval_rate"] == 0.0

    def test_stats_increment(self, router):
        router.plan_execution("ETH-USD", 1, 15.0, 2000.0, 10.0)
        router.plan_execution("ILLIQUID", 1, 15.0, 1.0, 70.0)
        s = router.stats()
        assert s["plans_total"] == 2
        assert s["plans_approved"] == 1
        assert s["plans_rejected_spread"] == 1

    def test_fee_savings_tracked(self, router):
        # Candle signal → MAKER → saves vs TAKER
        router.plan_execution("ETH-USD", 1, 15.0, 2000.0, 10.0, signal_type="candle")
        s = router.stats()
        expected_saving = 15.0 * (router.TAKER_FEE_RATE - router.MAKER_FEE_RATE)
        assert s["total_fee_savings_gbp"] == pytest.approx(expected_saving)

    def test_report_generation(self, router):
        router.plan_execution("ETH-USD", 1, 15.0, 2000.0, 10.0)
        router.record_fill("ETH-USD", 2000.0, 2001.0, 1, 15.0, 10.0)
        report = router.generate_report()
        assert "Smart Order Router" in report
        assert "ETH-USD" in report
        assert "Approved" in report


# ==============================================================
# Thread safety
# ==============================================================

class TestThreadSafety:
    def test_concurrent_plans(self, router):
        errors = []

        def planner(pair, count):
            try:
                for _ in range(count):
                    router.plan_execution(pair, 1, 15.0, 100.0, 10.0)
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=planner, args=(f"PAIR{i}-USD", 50))
            for i in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        s = router.stats()
        assert s["plans_total"] == 200

    def test_concurrent_fills(self, router):
        errors = []

        def filler(pair, count):
            try:
                for i in range(count):
                    router.record_fill(pair, 100.0, 100.05, 1, 15.0, 10.0)
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=filler, args=(f"PAIR{i}-USD", 50))
            for i in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert router.stats()["fills_recorded"] == 200


# ==============================================================
# Edge cases
# ==============================================================

class TestEdgeCases:
    def test_zero_spread(self, router):
        plan = router.plan_execution(
            pair="STABLE-USD", direction=1, base_size_gbp=15.0,
            live_price=1.0, spread_bps=0.0,
        )
        assert plan.approved
        assert plan.estimated_slippage_pct == 0.0
        assert plan.fill_price == 1.0

    def test_zero_take_profit(self, router):
        plan = router.plan_execution(
            pair="ETH-USD", direction=1, base_size_gbp=15.0,
            live_price=2000.0, spread_bps=10.0,
            take_profit_pct=0.0,
        )
        # Should still approve (can't compute cost ratio with 0 TP)
        assert plan.approved

    def test_very_large_size(self, router):
        plan = router.plan_execution(
            pair="BTC-USD", direction=1, base_size_gbp=25.0,
            live_price=50000.0, spread_bps=5.0,
        )
        assert plan.approved
        # Larger size should have slightly more slippage
        assert plan.estimated_slippage_pct > 0
