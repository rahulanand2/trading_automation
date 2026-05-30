"""Tests for risk.quant_sizing — Kelly, VaR, regime/drawdown/heat sizing."""
import pytest
from risk.quant_sizing import QuantSizer, SizingRecommendation


@pytest.fixture
def sizer():
    return QuantSizer()


class TestKellyCriterion:
    def test_positive_edge(self, sizer):
        # 60% WR, avg win £2, avg loss £-1 → b=2, f* = (0.6*2 - 0.4)/2 = 0.4
        # But Kelly is capped at 25% for safety
        f = sizer.kelly_fraction(0.60, 2.0, -1.0)
        assert f == 0.25  # Capped

    def test_no_edge(self, sizer):
        # 50% WR, 1:1 R:R → f* = 0
        f = sizer.kelly_fraction(0.50, 1.0, -1.0)
        assert f == 0.0

    def test_negative_edge(self, sizer):
        # 30% WR → negative Kelly → clamped to 0
        f = sizer.kelly_fraction(0.30, 1.0, -1.0)
        assert f == 0.0

    def test_capped_at_25_pct(self, sizer):
        # Very high edge → capped at 25%
        f = sizer.kelly_fraction(0.90, 10.0, -0.5)
        assert f == 0.25

    def test_half_kelly_size(self, sizer):
        size = sizer.half_kelly_size(200.0, 0.60, 2.0, -1.0)
        # f*=0.25 (capped), half=0.125, size=200*0.125=25
        assert 24 < size < 26

    def test_zero_loss(self, sizer):
        f = sizer.kelly_fraction(0.60, 2.0, 0.0)
        assert f == 0.0


class TestVaR:
    def test_var_insufficient_data(self, sizer):
        for _ in range(5):
            sizer.record_pnl(0.01)
        assert sizer.calculate_var() == 0.0

    def test_var_with_data(self, sizer):
        # 100 trades: 80 wins at +1%, 20 losses at -3%
        for _ in range(80):
            sizer.record_pnl(0.01)
        for _ in range(20):
            sizer.record_pnl(-0.03)
        var = sizer.calculate_var(0.95)
        assert var < 0  # Should be negative (a loss)
        assert var >= -0.03

    def test_cvar_worse_than_var(self, sizer):
        for _ in range(80):
            sizer.record_pnl(0.01)
        for _ in range(20):
            sizer.record_pnl(-0.03)
        var = sizer.calculate_var(0.95)
        cvar = sizer.calculate_cvar(0.95)
        assert cvar <= var  # CVaR is always worse (more negative)


class TestRegimeMultiplier:
    def test_bull_trend(self, sizer):
        assert sizer.regime_multiplier("BULL_TREND") == 1.2

    def test_bear_trend(self, sizer):
        assert sizer.regime_multiplier("BEAR_TREND") == 0.6

    def test_unknown_regime(self, sizer):
        assert sizer.regime_multiplier("UNKNOWN") == 1.0


class TestDrawdownScaling:
    def test_no_drawdown(self, sizer):
        assert sizer.drawdown_multiplier(0.0) == 1.0

    def test_below_start(self, sizer):
        assert sizer.drawdown_multiplier(0.03) == 1.0

    def test_at_max(self, sizer):
        assert sizer.drawdown_multiplier(0.15) == 0.3

    def test_beyond_max(self, sizer):
        assert sizer.drawdown_multiplier(0.20) == 0.3

    def test_midpoint(self, sizer):
        mult = sizer.drawdown_multiplier(0.10)
        assert 0.3 < mult < 1.0


class TestPortfolioHeat:
    def test_empty_portfolio(self, sizer):
        assert sizer.portfolio_heat([], 200.0) == 0.0

    def test_heat_calculation(self, sizer):
        positions = [
            {"size_gbp": 10.0, "entry_price": 100.0, "stop_loss": 97.0},  # 3% risk
        ]
        heat = sizer.portfolio_heat(positions, 200.0)
        assert 0.001 < heat < 0.01  # (10 * 0.03) / 200 = 0.0015

    def test_heat_multiplier_low(self, sizer):
        mult = sizer.heat_multiplier([], 200.0)
        assert mult == 1.0

    def test_heat_multiplier_full(self, sizer):
        # Lots of positions with very wide stops → heat exceeded
        positions = [
            {"size_gbp": 50.0, "entry_price": 100.0, "stop_loss": 50.0}
            for _ in range(5)
        ]
        mult = sizer.heat_multiplier(positions, 200.0)
        assert mult == 0.0  # Fully heated


class TestRecommend:
    def test_nominal_recommendation(self, sizer):
        rec = sizer.recommend(
            portfolio_value=200.0, base_size_gbp=10.0,
            win_rate=0.55, avg_win=1.5, avg_loss=-1.0,
            regime="BULL_TREND", current_drawdown_pct=0.02,
            open_positions=[], total_trades=5,
        )
        assert rec.regime_mult == 1.2
        assert rec.drawdown_mult == 1.0
        assert rec.final_mult > 0

    def test_kelly_applied_with_enough_trades(self, sizer):
        rec = sizer.recommend(
            portfolio_value=200.0, base_size_gbp=10.0,
            win_rate=0.55, avg_win=1.5, avg_loss=-1.0,
            regime="BULL_TREND", current_drawdown_pct=0.0,
            open_positions=[], total_trades=50,
        )
        assert rec.kelly_fraction > 0

    def test_drawdown_reduces_size(self, sizer):
        rec = sizer.recommend(
            portfolio_value=200.0, base_size_gbp=10.0,
            win_rate=0.55, avg_win=1.5, avg_loss=-1.0,
            regime="BULL_TREND", current_drawdown_pct=0.12,
            open_positions=[], total_trades=5,
        )
        assert rec.drawdown_mult < 1.0
        assert rec.final_mult < 1.2  # Less than pure regime mult
