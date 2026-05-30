"""Tests for hands/whale_tracker/copy_trade_engine.py — Copy signal generation."""
import pytest
from hands.whale_tracker.models import TrackedWallet, WalletStatus
from hands.whale_tracker.copy_trade_engine import CopyTradeEngine


@pytest.fixture
def engine():
    return CopyTradeEngine(portfolio_value=10_000.0)


def _make_wallet(
    total_trades=200, wins=130, total_pnl=25_000, score=0.65,
    status=WalletStatus.ACTIVE,
) -> TrackedWallet:
    return TrackedWallet(
        address="0xwhale123",
        total_trades=total_trades,
        wins=wins,
        losses=total_trades - wins,
        total_pnl=total_pnl,
        first_seen="2025-01-01T00:00:00+00:00",
        last_active="2026-03-24T12:00:00+00:00",
        status=status,
        score=score,
    )


class TestSignalGeneration:
    def test_valid_signal_approved(self, engine):
        wallet = _make_wallet()
        signal = engine.generate_copy_signal(
            {"market_id": "m1", "direction": 1, "size_usd": 5000},
            wallet,
        )
        assert signal.approved is True
        assert signal.recommended_size_usd > 0
        assert signal.confidence == wallet.score

    def test_recommended_size_reasonable(self, engine):
        wallet = _make_wallet()
        signal = engine.generate_copy_signal(
            {"market_id": "m1", "direction": 1, "size_usd": 5000},
            wallet,
        )
        # Max 2% of 10K = $200
        assert signal.recommended_size_usd <= 200.0


class TestAntiPatterns:
    def test_noise_trade_rejected(self, engine):
        wallet = _make_wallet()
        signal = engine.generate_copy_signal(
            {"market_id": "m1", "direction": 1, "size_usd": 50},  # < $100
            wallet,
        )
        assert signal.approved is False
        assert signal.rejection_reason == "NOISE_TRADE"

    def test_low_score_rejected(self, engine):
        wallet = _make_wallet(score=0.10)
        signal = engine.generate_copy_signal(
            {"market_id": "m1", "direction": 1, "size_usd": 5000},
            wallet,
        )
        assert signal.approved is False
        assert signal.rejection_reason == "LOW_WALLET_SCORE"

    def test_market_maker_rejected(self, engine):
        # High trades, low avg PnL
        wallet = _make_wallet(total_trades=500, total_pnl=2000, score=0.50)
        signal = engine.generate_copy_signal(
            {"market_id": "m1", "direction": 1, "size_usd": 5000},
            wallet,
        )
        assert signal.approved is False
        assert signal.rejection_reason == "MARKET_MAKER"

    def test_directional_bot_rejected(self, engine):
        # >90% win rate = suspicious
        wallet = _make_wallet(total_trades=200, wins=190, score=0.50)
        signal = engine.generate_copy_signal(
            {"market_id": "m1", "direction": 1, "size_usd": 5000},
            wallet,
        )
        assert signal.approved is False
        assert signal.rejection_reason == "DIRECTIONAL_BOT"


class TestSizeScaling:
    def test_size_scales_with_confidence(self, engine):
        low_score = _make_wallet(score=0.30)
        high_score = _make_wallet(score=0.80)
        trade = {"market_id": "m1", "direction": 1, "size_usd": 5000}

        sig_low = engine.generate_copy_signal(trade, low_score)
        sig_high = engine.generate_copy_signal(trade, high_score)

        assert sig_high.recommended_size_usd > sig_low.recommended_size_usd

    def test_size_capped_at_portfolio_pct(self, engine):
        wallet = _make_wallet(score=1.0)
        signal = engine.generate_copy_signal(
            {"market_id": "m1", "direction": 1, "size_usd": 1_000_000},
            wallet,
        )
        assert signal.approved is True
        assert signal.recommended_size_usd <= 200.0  # 2% of 10K
