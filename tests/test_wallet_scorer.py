"""Tests for hands/whale_tracker/wallet_scorer.py — Wallet scoring logic."""
import pytest
from datetime import datetime, timezone, timedelta
from hands.whale_tracker.models import TrackedWallet, WalletStatus
from hands.whale_tracker.wallet_scorer import WalletScorer


@pytest.fixture
def scorer():
    return WalletScorer()


def _make_wallet(
    total_trades=100, wins=60, total_pnl=10_000,
    last_active=None, status=WalletStatus.ACTIVE,
    consecutive_losses=0,
) -> TrackedWallet:
    if last_active is None:
        last_active = datetime.now(timezone.utc).isoformat()
    return TrackedWallet(
        address="0xabc123",
        total_trades=total_trades,
        wins=wins,
        losses=total_trades - wins,
        total_pnl=total_pnl,
        first_seen="2025-01-01T00:00:00+00:00",
        last_active=last_active,
        status=status,
        consecutive_losses=consecutive_losses,
    )


class TestScoring:
    def test_high_quality_wallet_scores_high(self, scorer):
        wallet = _make_wallet(total_trades=200, wins=140, total_pnl=30_000)
        score = scorer.score_wallet(wallet)
        assert score > 0.5

    def test_below_min_trades_scores_zero(self, scorer):
        wallet = _make_wallet(total_trades=10, wins=8, total_pnl=5_000)
        score = scorer.score_wallet(wallet)
        assert score == 0.0

    def test_negative_pnl_scores_zero(self, scorer):
        wallet = _make_wallet(total_trades=100, wins=40, total_pnl=-5_000)
        score = scorer.score_wallet(wallet)
        assert score == 0.0

    def test_suspended_wallet_scores_zero(self, scorer):
        wallet = _make_wallet(status=WalletStatus.SUSPENDED)
        score = scorer.score_wallet(wallet)
        assert score == 0.0

    def test_score_between_zero_and_one(self, scorer):
        wallet = _make_wallet()
        score = scorer.score_wallet(wallet)
        assert 0.0 <= score <= 1.0

    def test_higher_win_rate_scores_higher(self, scorer):
        wallet_low = _make_wallet(total_trades=100, wins=55, total_pnl=5_000)
        wallet_high = _make_wallet(total_trades=100, wins=70, total_pnl=5_000)
        assert scorer.score_wallet(wallet_high) > scorer.score_wallet(wallet_low)

    def test_recency_decay(self, scorer):
        recent = _make_wallet(
            last_active=datetime.now(timezone.utc).isoformat()
        )
        old = _make_wallet(
            last_active=(datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
        )
        assert scorer.score_wallet(recent) > scorer.score_wallet(old)


class TestStatusUpdates:
    def test_active_wallet_stays_active(self, scorer):
        wallet = _make_wallet()
        updated = scorer.update_wallet_status(wallet)
        assert updated.status == WalletStatus.ACTIVE

    def test_inactive_wallet_retired(self, scorer):
        old_date = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()
        wallet = _make_wallet(last_active=old_date)
        updated = scorer.update_wallet_status(wallet)
        assert updated.status == WalletStatus.RETIRED

    def test_consecutive_losses_suspended(self, scorer):
        wallet = _make_wallet(consecutive_losses=3)
        updated = scorer.update_wallet_status(wallet)
        assert updated.status == WalletStatus.SUSPENDED

    def test_score_updated_on_status_check(self, scorer):
        wallet = _make_wallet(total_trades=200, wins=140, total_pnl=20_000)
        wallet.score = 0.0
        updated = scorer.update_wallet_status(wallet)
        assert updated.score > 0.0
