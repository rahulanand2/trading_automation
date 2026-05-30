"""Tests for core.risk.drawdown_scaler — DrawdownScaler."""
import pytest

from core.risk.drawdown_scaler import (
    DrawdownScaler, DrawdownState, DrawdownTier,
)


@pytest.fixture
def scaler():
    return DrawdownScaler()


# ==============================================================
# Basic tier assignment
# ==============================================================

class TestTierAssignment:
    def test_starts_normal(self, scaler):
        state = scaler.evaluate(0.0)
        assert state.tier == DrawdownTier.NORMAL
        assert state.size_mult == 1.0

    def test_stays_normal_below_threshold(self, scaler):
        state = scaler.evaluate(0.02)
        assert state.tier == DrawdownTier.NORMAL

    def test_escalates_to_caution(self, scaler):
        state = scaler.evaluate(0.04)
        assert state.tier == DrawdownTier.CAUTION
        assert state.size_mult == 0.65
        assert state.max_positions == 5

    def test_escalates_to_defense(self, scaler):
        # Small increments to keep velocity below escalation threshold (0.015)
        scaler.evaluate(0.04)   # → CAUTION
        scaler.evaluate(0.05)   # stay CAUTION, set prev_dd
        state = scaler.evaluate(0.064)  # → DEFENSE (vel=0.014 < 0.015)
        assert state.tier == DrawdownTier.DEFENSE
        assert state.size_mult == 0.35
        assert state.max_positions == 3

    def test_escalates_to_survival(self, scaler):
        scaler.evaluate(0.04)   # → CAUTION
        scaler.evaluate(0.07)   # → DEFENSE
        state = scaler.evaluate(0.11)  # → SURVIVAL
        assert state.tier == DrawdownTier.SURVIVAL
        assert state.size_mult == 0.15
        assert state.max_positions == 1

    def test_flash_crash_skips_tiers(self, scaler):
        """Sudden large DD should escalate through multiple tiers at once."""
        state = scaler.evaluate(0.12)  # From NORMAL, skip to SURVIVAL
        assert state.tier == DrawdownTier.SURVIVAL

    def test_tier_name_matches(self, scaler):
        state = scaler.evaluate(0.04)
        assert state.tier_name == "CAUTION"


# ==============================================================
# Hysteresis (different thresholds for up vs down)
# ==============================================================

class TestHysteresis:
    def test_deescalation_uses_lower_threshold(self, scaler):
        scaler.evaluate(0.04)  # → CAUTION (escalate_at=0.03)
        # DD drops to 0.025 — still above de-escalation threshold (0.02)
        state = scaler.evaluate(0.025)
        assert state.tier == DrawdownTier.CAUTION  # Stays in CAUTION

    def test_deescalates_below_threshold(self, scaler):
        scaler.evaluate(0.04)  # → CAUTION
        state = scaler.evaluate(0.015)  # Below de-escalation (0.02)
        assert state.tier == DrawdownTier.NORMAL

    def test_defense_to_caution_hysteresis(self, scaler):
        scaler.evaluate(0.04)   # → CAUTION
        scaler.evaluate(0.07)   # → DEFENSE (escalate_at=0.06)
        # DD at 0.055 — below DEFENSE escalate (0.06) but above de-escalate (0.05)
        state = scaler.evaluate(0.055)
        assert state.tier == DrawdownTier.DEFENSE  # Stays

    def test_defense_deescalates(self, scaler):
        scaler.evaluate(0.04)
        scaler.evaluate(0.07)   # → DEFENSE
        state = scaler.evaluate(0.04)  # Below 0.05 de-escalation
        assert state.tier == DrawdownTier.CAUTION


# ==============================================================
# Velocity escalation
# ==============================================================

class TestVelocityEscalation:
    def test_rapid_dd_increase_escalates_early(self, scaler):
        scaler.evaluate(0.005)  # Set prev_dd
        # DD jumped by 0.02 (> velocity_threshold 0.015) — from NORMAL
        state = scaler.evaluate(0.025)
        # Raw tier is NORMAL (DD=0.025 < escalate_at=0.03), but velocity bumps to CAUTION
        assert state.tier == DrawdownTier.CAUTION

    def test_slow_dd_increase_no_escalation(self, scaler):
        scaler.evaluate(0.01)
        # DD increased by only 0.005 — below velocity threshold
        state = scaler.evaluate(0.015)
        assert state.tier == DrawdownTier.NORMAL

    def test_velocity_tracks_dd_change(self, scaler):
        scaler.evaluate(0.02)
        state = scaler.evaluate(0.05)
        assert state.velocity == pytest.approx(0.03)

    def test_velocity_negative_when_recovering(self, scaler):
        scaler.evaluate(0.05)
        state = scaler.evaluate(0.03)
        assert state.velocity < 0

    def test_velocity_capped_at_survival(self, scaler):
        """Velocity can't escalate beyond SURVIVAL."""
        scaler.evaluate(0.04)  # → CAUTION
        scaler.evaluate(0.07)  # → DEFENSE
        scaler.evaluate(0.09)  # still DEFENSE
        state = scaler.evaluate(0.12)  # → SURVIVAL (velocity can't go higher)
        assert state.tier == DrawdownTier.SURVIVAL


# ==============================================================
# Recovery tracking
# ==============================================================

class TestRecovery:
    def test_recovery_mode_activated_on_deescalation(self, scaler):
        scaler.evaluate(0.04)  # → CAUTION
        scaler.evaluate(0.07)  # → DEFENSE
        scaler.evaluate(0.04)  # → CAUTION (de-escalate)
        state = scaler.evaluate(0.01)  # → NORMAL (de-escalate further)
        assert state.in_recovery is True

    def test_recovery_dampens_multiplier(self, scaler):
        # Use small increments to avoid velocity escalation pushing peak tier
        scaler.evaluate(0.04)   # → CAUTION
        scaler.evaluate(0.05)   # stay CAUTION
        scaler.evaluate(0.065)  # → DEFENSE
        scaler.evaluate(0.04)   # → CAUTION (de-escalate, vel negative)
        state = scaler.evaluate(0.01)  # → NORMAL, but in recovery
        # Should NOT be 1.0 — dampened from peak tier (DEFENSE mult=0.35)
        assert state.size_mult < 1.0
        assert state.size_mult >= 0.15  # At least SURVIVAL floor
        assert state.recovery_progress < 1.0

    def test_recovery_ramps_with_wins(self, scaler):
        scaler.evaluate(0.04)
        scaler.evaluate(0.07)  # → DEFENSE (peak_tier)
        scaler.evaluate(0.04)
        scaler.evaluate(0.01)  # → NORMAL, recovery mode

        mults = []
        for _ in range(5):
            scaler.on_trade_closed(won=True)
            state = scaler.evaluate(0.01)
            mults.append(state.size_mult)

        # Each win should increase the multiplier
        for i in range(1, len(mults)):
            assert mults[i] >= mults[i-1]
        # Final should be 1.0 (fully recovered)
        assert mults[-1] == pytest.approx(1.0)

    def test_recovery_completes(self, scaler):
        scaler.evaluate(0.04)
        scaler.evaluate(0.07)  # → DEFENSE
        scaler.evaluate(0.04)
        scaler.evaluate(0.01)  # → NORMAL, recovery

        for _ in range(5):
            scaler.on_trade_closed(won=True)

        state = scaler.evaluate(0.01)
        assert state.in_recovery is False
        assert state.recovery_progress == 1.0
        assert state.size_mult == 1.0

    def test_losses_dont_advance_recovery(self, scaler):
        scaler.evaluate(0.04)
        scaler.evaluate(0.07)
        scaler.evaluate(0.04)
        scaler.evaluate(0.01)  # → NORMAL, recovery

        scaler.on_trade_closed(won=False)
        scaler.on_trade_closed(won=False)
        state = scaler.evaluate(0.01)
        assert state.recovery_progress < 1.0
        assert state.in_recovery is True

    def test_no_recovery_from_normal_only(self, scaler):
        """If we only ever hit NORMAL, no recovery mode needed."""
        scaler.evaluate(0.01)
        scaler.evaluate(0.005)
        state = scaler.evaluate(0.0)
        assert state.in_recovery is False


# ==============================================================
# DrawdownState fields
# ==============================================================

class TestDrawdownState:
    def test_all_fields_populated(self, scaler):
        state = scaler.evaluate(0.05)
        assert isinstance(state.tier, DrawdownTier)
        assert isinstance(state.tier_name, str)
        assert isinstance(state.size_mult, float)
        assert isinstance(state.max_positions, int)
        assert isinstance(state.drawdown_pct, float)
        assert isinstance(state.velocity, float)
        assert isinstance(state.recovery_progress, float)
        assert isinstance(state.in_recovery, bool)

    def test_drawdown_pct_reflects_input(self, scaler):
        state = scaler.evaluate(0.073)
        assert state.drawdown_pct == pytest.approx(0.073)

    def test_negative_dd_clamped_to_zero(self, scaler):
        state = scaler.evaluate(-0.05)
        assert state.drawdown_pct == 0.0


# ==============================================================
# Custom configuration
# ==============================================================

class TestCustomConfig:
    def test_custom_velocity_threshold(self):
        scaler = DrawdownScaler(velocity_threshold=0.05)
        scaler.evaluate(0.005)
        # DD jump of 0.02 — below custom threshold (0.05)
        state = scaler.evaluate(0.025)
        # DD=0.025 < escalate_at=0.03, velocity=0.02 < 0.05 → stays NORMAL
        assert state.tier == DrawdownTier.NORMAL

    def test_custom_recovery_trades(self):
        scaler = DrawdownScaler(recovery_trades=2)
        scaler.evaluate(0.04)
        scaler.evaluate(0.07)
        scaler.evaluate(0.04)
        scaler.evaluate(0.01)  # → NORMAL, recovery

        scaler.on_trade_closed(won=True)
        scaler.on_trade_closed(won=True)
        state = scaler.evaluate(0.01)
        assert state.in_recovery is False  # Only needed 2 wins


# ==============================================================
# Reset and summary
# ==============================================================

class TestResetAndSummary:
    def test_reset_clears_state(self, scaler):
        scaler.evaluate(0.08)  # Some DD state
        scaler.reset()
        state = scaler.evaluate(0.0)
        assert state.tier == DrawdownTier.NORMAL
        assert state.velocity == 0.0
        assert state.in_recovery is False

    def test_summary_structure(self, scaler):
        scaler.evaluate(0.05)
        s = scaler.summary()
        assert "tier" in s
        assert "velocity" in s
        assert "in_recovery" in s
        assert "recovery_wins" in s
        assert "peak_tier" in s

    def test_tier_property(self, scaler):
        scaler.evaluate(0.04)
        assert scaler.tier == DrawdownTier.CAUTION


# ==============================================================
# Edge cases
# ==============================================================

class TestEdgeCases:
    def test_zero_dd(self, scaler):
        state = scaler.evaluate(0.0)
        assert state.tier == DrawdownTier.NORMAL
        assert state.size_mult == 1.0

    def test_extreme_dd(self, scaler):
        state = scaler.evaluate(0.50)  # 50% DD
        assert state.tier == DrawdownTier.SURVIVAL
        assert state.size_mult == 0.15

    def test_first_call_no_velocity(self, scaler):
        state = scaler.evaluate(0.05)
        assert state.velocity == 0.0  # No previous sample

    def test_repeated_same_dd(self, scaler):
        scaler.evaluate(0.04)
        state = scaler.evaluate(0.04)
        assert state.velocity == pytest.approx(0.0)

    def test_multiplier_always_positive(self, scaler):
        for dd in [0.0, 0.01, 0.03, 0.06, 0.10, 0.20, 0.50]:
            state = scaler.evaluate(dd)
            assert state.size_mult > 0
            scaler.reset()

    def test_max_positions_decreases_with_tier(self, scaler):
        positions = []
        for dd in [0.0, 0.04, 0.07, 0.12]:
            state = scaler.evaluate(dd)
            positions.append(state.max_positions)
            scaler.reset()
        # Each tier should have fewer or equal max positions
        for i in range(1, len(positions)):
            assert positions[i] <= positions[i-1]
