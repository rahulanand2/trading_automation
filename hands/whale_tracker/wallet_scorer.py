"""
hands/whale_tracker/wallet_scorer.py — Score whale wallets by profitability.

Scoring factors:
  - Win rate (40%)
  - Total P&L (30%)
  - Recency (20%)
  - Trade count (10%)

Auto-suspend: 3 consecutive losses → suspend for 30 days
Auto-retire: inactive > 60 days → retire wallet
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone, timedelta

from hands.whale_tracker.models import TrackedWallet, WalletStatus

log = logging.getLogger("whale_tracker.wallet_scorer")

# ── Scoring weights ───────────────────────────────────────────────────
W_WIN_RATE = 0.40
W_TOTAL_PNL = 0.30
W_RECENCY = 0.20
W_TRADE_COUNT = 0.10

# ── Thresholds ────────────────────────────────────────────────────────
MIN_TRADES = 50                     # Minimum trades to be scored
MIN_PNL = 0.0                       # Must be net positive
MAX_INACTIVE_DAYS = 60              # Auto-retire after 60 days
CONSECUTIVE_LOSS_SUSPEND = 3        # Suspend after 3 consecutive losses
SUSPENSION_DAYS = 30                # Suspend for 30 days
RECENCY_HALF_LIFE_DAYS = 7         # Activity within 7 days gets full recency score


class WalletScorer:
    """Score tracked wallets by profitability and reliability.

    Usage:
        scorer = WalletScorer()
        score = scorer.score_wallet(wallet)
        updated_wallet = scorer.update_wallet_status(wallet)
    """

    def __init__(
        self,
        min_trades: int = MIN_TRADES,
        min_pnl: float = MIN_PNL,
        max_inactive_days: int = MAX_INACTIVE_DAYS,
    ):
        self.min_trades = min_trades
        self.min_pnl = min_pnl
        self.max_inactive_days = max_inactive_days

    def score_wallet(self, wallet: TrackedWallet) -> float:
        """Score a wallet from 0.0 to 1.0 based on profitability factors.

        Wallets below minimum thresholds get score 0.0.
        """
        # Minimum threshold checks
        if wallet.total_trades < self.min_trades:
            return 0.0
        if wallet.total_pnl < self.min_pnl:
            return 0.0
        if wallet.status != WalletStatus.ACTIVE:
            return 0.0

        # Win rate component (0-1, 40% weight)
        wr_score = min(1.0, wallet.win_rate / 0.70)  # 70% WR = perfect score

        # P&L component (0-1, 30% weight) — logarithmic scaling
        pnl_score = min(1.0, wallet.total_pnl / 50_000)  # $50K = perfect score

        # Recency component (0-1, 20% weight) — exponential decay
        recency_score = self._recency_score(wallet.last_active)

        # Trade count component (0-1, 10% weight)
        count_score = min(1.0, wallet.total_trades / 500)  # 500 trades = perfect

        score = (
            W_WIN_RATE * wr_score
            + W_TOTAL_PNL * pnl_score
            + W_RECENCY * recency_score
            + W_TRADE_COUNT * count_score
        )

        return round(min(1.0, max(0.0, score)), 4)

    def update_wallet_status(self, wallet: TrackedWallet) -> TrackedWallet:
        """Check and update wallet status based on rules.

        Returns:
            Updated wallet (may have changed status to SUSPENDED or RETIRED).
        """
        # Auto-retire: inactive for too long
        if wallet.last_active:
            days_inactive = self._days_since(wallet.last_active)
            if days_inactive > self.max_inactive_days:
                wallet.status = WalletStatus.RETIRED
                log.info(f"RETIRED wallet {wallet.address[:10]}... "
                         f"(inactive {days_inactive:.0f} days)")
                return wallet

        # Auto-suspend: consecutive losses
        if wallet.consecutive_losses >= CONSECUTIVE_LOSS_SUSPEND:
            if wallet.status == WalletStatus.ACTIVE:
                wallet.status = WalletStatus.SUSPENDED
                log.info(f"SUSPENDED wallet {wallet.address[:10]}... "
                         f"({wallet.consecutive_losses} consecutive losses)")
                return wallet

        # Update score
        wallet.score = self.score_wallet(wallet)
        return wallet

    def _recency_score(self, last_active: str) -> float:
        """Compute recency score with exponential decay."""
        if not last_active:
            return 0.0
        days = self._days_since(last_active)
        # Exponential decay with half-life of 7 days
        return max(0.0, 2 ** (-days / RECENCY_HALF_LIFE_DAYS))

    def _days_since(self, iso_timestamp: str) -> float:
        """Days since an ISO8601 timestamp."""
        try:
            dt = datetime.fromisoformat(iso_timestamp)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            delta = datetime.now(timezone.utc) - dt
            return max(0.0, delta.total_seconds() / 86400)
        except Exception:
            return 999.0  # Treat parse errors as very old
