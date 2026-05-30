"""Tests for core.risk.atr_stops — ATRStopCalculator."""
import pytest

from core.risk.atr_stops import ATRStopCalculator, StopLevels


@pytest.fixture
def calc():
    return ATRStopCalculator()


# ==============================================================
# Basic computation
# ==============================================================

class TestBasicCompute:
    def test_long_with_atr(self, calc):
        levels = calc.compute(entry_price=2000.0, direction=1,
                              atr=50.0, close=2000.0)
        assert levels.source == "atr"
        assert levels.sl_price < 2000.0
        assert levels.tp_price > 2000.0
        assert levels.sl_pct > 0
        assert levels.tp_pct > 0

    def test_short_with_atr(self, calc):
        levels = calc.compute(entry_price=2000.0, direction=-1,
                              atr=50.0, close=2000.0)
        assert levels.source == "atr"
        assert levels.sl_price > 2000.0  # SL above for shorts
        assert levels.tp_price < 2000.0  # TP below for shorts

    def test_fallback_when_no_atr(self, calc):
        levels = calc.compute(entry_price=100.0, direction=1)
        assert levels.source == "fixed"
        assert levels.sl_pct == calc.DEFAULT_SL_PCT
        assert levels.tp_pct == calc.DEFAULT_TP_PCT

    def test_fallback_when_atr_zero(self, calc):
        levels = calc.compute(entry_price=100.0, direction=1,
                              atr=0.0, close=100.0)
        assert levels.source == "fixed"

    def test_fallback_when_atr_negative(self, calc):
        levels = calc.compute(entry_price=100.0, direction=1,
                              atr=-5.0, close=100.0)
        assert levels.source == "fixed"

    def test_custom_fallback_values(self, calc):
        levels = calc.compute(entry_price=100.0, direction=1,
                              fallback_sl_pct=0.02, fallback_tp_pct=0.06)
        assert levels.sl_pct == 0.02
        assert levels.tp_pct == 0.06


# ==============================================================
# ATR percentage calculation
# ==============================================================

class TestATRPercentage:
    def test_atr_pct_calculated(self, calc):
        # ATR=50 on price=2000 → ATR% = 2.5%
        levels = calc.compute(entry_price=2000.0, direction=1,
                              atr=50.0, close=2000.0)
        assert levels.atr_pct == pytest.approx(0.025)

    def test_high_vol_pair_wider_stops(self, calc):
        # High vol: ATR% = 5%
        high = calc.compute(entry_price=100.0, direction=1,
                            atr=5.0, close=100.0)
        # Low vol: ATR% = 0.5%
        low = calc.compute(entry_price=100.0, direction=1,
                           atr=0.5, close=100.0)
        assert high.sl_pct > low.sl_pct
        assert high.tp_pct > low.tp_pct

    def test_uses_close_for_atr_pct(self, calc):
        # Close different from entry — ATR% based on close
        levels = calc.compute(entry_price=105.0, direction=1,
                              atr=5.0, close=100.0)
        assert levels.atr_pct == pytest.approx(0.05)

    def test_uses_entry_when_no_close(self, calc):
        levels = calc.compute(entry_price=100.0, direction=1,
                              atr=5.0)
        assert levels.atr_pct == pytest.approx(0.05)


# ==============================================================
# SL/TP calculation
# ==============================================================

class TestSLTPCalculation:
    def test_sl_is_atr_mult_times_atr_pct(self, calc):
        # ATR=20 on price=1000 → ATR%=2%
        # SL = 1.5 × 2% = 3%
        levels = calc.compute(entry_price=1000.0, direction=1,
                              atr=20.0, close=1000.0)
        assert levels.sl_pct == pytest.approx(0.03)

    def test_tp_is_sl_times_rr(self, calc):
        # ATR%=2%, SL=3%, TP = 3% × 2.0 = 6%
        levels = calc.compute(entry_price=1000.0, direction=1,
                              atr=20.0, close=1000.0)
        assert levels.tp_pct == pytest.approx(0.06)

    def test_rr_ratio_maintained(self, calc):
        levels = calc.compute(entry_price=1000.0, direction=1,
                              atr=20.0, close=1000.0)
        assert levels.rr_ratio >= calc.TP_MIN_RR

    def test_long_sl_price(self, calc):
        levels = calc.compute(entry_price=1000.0, direction=1,
                              atr=20.0, close=1000.0)
        # SL = 3% → SL price = 1000 × 0.97 = 970
        assert levels.sl_price == pytest.approx(970.0)

    def test_long_tp_price(self, calc):
        levels = calc.compute(entry_price=1000.0, direction=1,
                              atr=20.0, close=1000.0)
        # TP = 6% → TP price = 1000 × 1.06 = 1060
        assert levels.tp_price == pytest.approx(1060.0)

    def test_short_sl_price(self, calc):
        levels = calc.compute(entry_price=1000.0, direction=-1,
                              atr=20.0, close=1000.0)
        # SL above entry for shorts
        assert levels.sl_price == pytest.approx(1030.0)

    def test_short_tp_price(self, calc):
        levels = calc.compute(entry_price=1000.0, direction=-1,
                              atr=20.0, close=1000.0)
        # TP below entry for shorts
        assert levels.tp_price == pytest.approx(940.0)


# ==============================================================
# Clamping and bounds
# ==============================================================

class TestClamping:
    def test_sl_clamped_to_min(self, calc):
        # Very low ATR → SL would be tiny, should clamp to MIN_SL_PCT
        levels = calc.compute(entry_price=1000.0, direction=1,
                              atr=1.0, close=1000.0)
        # ATR%=0.1%, SL = 1.5 × 0.1% = 0.15% → clamped to 0.5%
        assert levels.sl_pct >= calc.MIN_SL_PCT

    def test_sl_clamped_to_max(self, calc):
        # Very high ATR → SL would be huge, should clamp to MAX_SL_PCT
        levels = calc.compute(entry_price=100.0, direction=1,
                              atr=10.0, close=100.0)
        # ATR%=10%, SL = 1.5 × 10% = 15% → clamped to 5%
        assert levels.sl_pct <= calc.MAX_SL_PCT

    def test_tp_clamped_to_min(self, calc):
        levels = calc.compute(entry_price=1000.0, direction=1,
                              atr=1.0, close=1000.0)
        assert levels.tp_pct >= calc.MIN_TP_PCT

    def test_tp_clamped_to_max(self, calc):
        levels = calc.compute(entry_price=100.0, direction=1,
                              atr=10.0, close=100.0)
        assert levels.tp_pct <= calc.MAX_TP_PCT

    def test_rr_maintained_when_tp_at_max(self, calc):
        # TP at max, SL should be reduced to maintain R:R
        levels = calc.compute(entry_price=100.0, direction=1,
                              atr=10.0, close=100.0)
        assert levels.rr_ratio >= calc.TP_MIN_RR - 0.01  # Small tolerance


# ==============================================================
# R:R ratio enforcement
# ==============================================================

class TestRRRatio:
    def test_rr_never_below_minimum(self, calc):
        # Test across various ATR values
        for atr_val in [0.5, 1.0, 5.0, 10.0, 20.0, 50.0]:
            levels = calc.compute(entry_price=1000.0, direction=1,
                                  atr=atr_val, close=1000.0)
            assert levels.rr_ratio >= calc.TP_MIN_RR - 0.01, \
                f"R:R violated at ATR={atr_val}: {levels.rr_ratio:.2f}"

    def test_custom_rr_ratio(self):
        calc = ATRStopCalculator(tp_min_rr=3.0)
        levels = calc.compute(entry_price=1000.0, direction=1,
                              atr=20.0, close=1000.0)
        # SL=3%, TP=3%×3.0=9%
        assert levels.tp_pct == pytest.approx(0.09)
        assert levels.rr_ratio >= 3.0 - 0.01


# ==============================================================
# Custom parameters
# ==============================================================

class TestCustomParams:
    def test_custom_sl_mult(self):
        calc = ATRStopCalculator(sl_atr_mult=2.0)
        levels = calc.compute(entry_price=1000.0, direction=1,
                              atr=20.0, close=1000.0)
        # ATR%=2%, SL = 2.0 × 2% = 4%
        assert levels.sl_pct == pytest.approx(0.04)

    def test_custom_bounds(self):
        calc = ATRStopCalculator(min_sl_pct=0.01, max_sl_pct=0.03)
        # ATR that would give SL below min
        levels = calc.compute(entry_price=1000.0, direction=1,
                              atr=2.0, close=1000.0)
        # ATR%=0.2%, SL = 1.5 × 0.2% = 0.3% → clamped to 1%
        assert levels.sl_pct >= 0.01

    def test_custom_defaults(self):
        calc = ATRStopCalculator(default_sl_pct=0.02, default_tp_pct=0.04)
        levels = calc.compute(entry_price=100.0, direction=1)
        assert levels.sl_pct == 0.02
        assert levels.tp_pct == 0.04


# ==============================================================
# Edge cases
# ==============================================================

class TestEdgeCases:
    def test_zero_entry_price_with_valid_close(self, calc):
        # entry=0 but close=100 → ATR still valid, SL/TP computed from close
        levels = calc.compute(entry_price=0.0, direction=1,
                              atr=5.0, close=100.0)
        assert levels.source == "atr"
        assert levels.atr_pct == pytest.approx(0.05)

    def test_zero_close_uses_entry(self, calc):
        # close=0 → ref_price falls back to entry_price for ATR calc
        levels = calc.compute(entry_price=100.0, direction=1,
                              atr=5.0, close=0.0)
        assert levels.source == "atr"
        assert levels.atr_pct == pytest.approx(0.05)

    def test_very_small_price(self, calc):
        # Penny crypto: price=0.001, ATR=0.0001
        levels = calc.compute(entry_price=0.001, direction=1,
                              atr=0.0001, close=0.001)
        assert levels.source == "atr"
        assert levels.sl_pct >= calc.MIN_SL_PCT
        assert levels.tp_pct >= calc.MIN_TP_PCT

    def test_very_large_price(self, calc):
        # BTC: price=60000, ATR=1500
        levels = calc.compute(entry_price=60000.0, direction=1,
                              atr=1500.0, close=60000.0)
        assert levels.source == "atr"
        assert levels.sl_pct <= calc.MAX_SL_PCT

    def test_dataclass_fields(self, calc):
        levels = calc.compute(entry_price=1000.0, direction=1,
                              atr=20.0, close=1000.0)
        # All fields should be populated
        assert isinstance(levels.sl_pct, float)
        assert isinstance(levels.tp_pct, float)
        assert isinstance(levels.sl_price, float)
        assert isinstance(levels.tp_price, float)
        assert isinstance(levels.atr_pct, float)
        assert isinstance(levels.source, str)
        assert isinstance(levels.rr_ratio, float)


# ==============================================================
# Integration with router stop_loss_pct / take_profit_pct
# ==============================================================

class TestRouterIntegration:
    def test_sl_tp_pct_usable_by_router(self, calc):
        """StopLevels.sl_pct and tp_pct should be usable as
        stop_loss_pct and take_profit_pct args to router.plan_execution()."""
        levels = calc.compute(entry_price=1000.0, direction=1,
                              atr=20.0, close=1000.0)
        # These should be in the 0.005-0.10 range, same as fixed config
        assert 0.005 <= levels.sl_pct <= 0.05
        assert 0.01 <= levels.tp_pct <= 0.10
        # And the R:R should be >= 2:1
        assert levels.rr_ratio >= 2.0
