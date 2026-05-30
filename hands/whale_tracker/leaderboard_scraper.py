"""
hands/whale_tracker/leaderboard_scraper.py — Polymarket leaderboard scraper.

Scrapes the Polymarket leaderboard API for top-performing traders.
Will be connected to the Polymarket API in Phase 2.

Currently returns empty results with TODO stubs.
"""
from __future__ import annotations

import logging
from typing import Optional

from hands.whale_tracker.models import TrackedWallet

log = logging.getLogger("whale_tracker.leaderboard")


class LeaderboardScraper:
    """Scrape Polymarket leaderboard for top traders.

    Phase 2 implementation will:
    - Call Polymarket's public leaderboard API
    - Parse trader profiles: address, volume, PnL, win rate
    - Create TrackedWallet objects for the top performers
    - Filter by minimum thresholds (trades, PnL, recency)
    - Support pagination for large leaderboards

    Usage:
        scraper = LeaderboardScraper()
        wallets = scraper.fetch_top_wallets(limit=50)
    """

    def __init__(self, api_base_url: str = ""):
        """
        Args:
            api_base_url: Polymarket API base URL.
                          Empty string = not connected.
        """
        self._api_base = api_base_url

    def fetch_top_wallets(self, limit: int = 50) -> list[TrackedWallet]:
        """Fetch top wallets from the Polymarket leaderboard.

        TODO (Phase 2):
        - GET {api_base}/leaderboard?limit={limit}&sort=pnl
        - Parse response JSON into TrackedWallet objects
        - Filter: min 50 trades, positive PnL, active in last 30 days
        - Set first_seen, last_active from API data
        - Score each wallet using WalletScorer

        Args:
            limit: Maximum number of wallets to fetch.

        Returns:
            Empty list (placeholder). Will return list[TrackedWallet] in Phase 2.
        """
        log.info(
            f"Leaderboard scraping not yet active. "
            f"Will fetch top {limit} wallets when Polymarket API is connected in Phase 2."
        )
        return []

    def fetch_wallet_details(self, address: str) -> Optional[TrackedWallet]:
        """Fetch detailed stats for a specific wallet.

        TODO (Phase 2):
        - GET {api_base}/profile/{address}
        - Parse: total_trades, wins, losses, total_pnl, primary markets
        - Return populated TrackedWallet

        Args:
            address: Wallet address to look up.

        Returns:
            None (placeholder). Will return TrackedWallet in Phase 2.
        """
        return None

    def is_connected(self) -> bool:
        """Whether the scraper has a configured API connection."""
        return bool(self._api_base)
