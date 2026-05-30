"""
hands/whale_tracker/onchain_monitor.py — On-chain blockchain monitoring.

Placeholder module for Polygon/Ethereum blockchain monitoring via web3.py.
Will be fully implemented when Polymarket connector is built (Phase 2).

Currently provides stub methods that log placeholders and return empty results.
"""
from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger("whale_tracker.onchain")


class OnchainMonitor:
    """Monitors on-chain transactions for tracked whale wallets.

    Phase 2 implementation will:
    - Connect to Polygon RPC via web3.py
    - Subscribe to Transfer events on Polymarket's CTF (Conditional Token Framework)
    - Detect large trades by matching tracked wallet addresses
    - Parse trade details (market ID, direction, size) from calldata
    - Emit events to the ResultBus for the CopyTradeEngine

    Usage:
        monitor = OnchainMonitor()
        monitor.start_monitoring(tracked_wallets)
        trades = monitor.get_recent_whale_trades(since_timestamp)
    """

    def __init__(self, rpc_url: str = "", chain_id: int = 137):
        """
        Args:
            rpc_url: Polygon RPC endpoint (e.g. Alchemy/Infura URL).
                     Empty string = not connected.
            chain_id: Chain ID (137 = Polygon mainnet).
        """
        self._rpc_url = rpc_url
        self._chain_id = chain_id
        self._monitoring = False
        self._tracked_addresses: set[str] = set()

    def start_monitoring(self, tracked_wallets: list) -> None:
        """Start monitoring tracked wallets for on-chain trades.

        TODO (Phase 2):
        - Initialize web3.py connection to Polygon RPC
        - Create event filter for Polymarket CTF contract
        - Start background thread polling for new events
        - Match events against tracked_wallets addresses
        - Emit whale trade events to ResultBus

        Args:
            tracked_wallets: List of TrackedWallet objects to monitor.
        """
        self._tracked_addresses = {
            w.address if hasattr(w, "address") else str(w)
            for w in tracked_wallets
        }
        log.info(
            f"On-chain monitoring not yet active. "
            f"Registered {len(self._tracked_addresses)} wallets for future monitoring. "
            f"Will be implemented in Phase 2 with web3.py Polygon integration."
        )
        self._monitoring = False  # Not actually monitoring yet

    def stop_monitoring(self) -> None:
        """Stop the on-chain monitoring thread.

        TODO (Phase 2): Stop the background polling thread gracefully.
        """
        self._monitoring = False
        log.info("On-chain monitoring stopped (was not active)")

    def get_recent_whale_trades(self, since_timestamp: float = 0) -> list:
        """Get recent whale trades detected on-chain.

        TODO (Phase 2):
        - Query stored events since `since_timestamp`
        - Parse each event into WhaleTradeLog format
        - Return list of trade dicts with: wallet_address, market_id,
          direction, size_usd, price, timestamp

        Args:
            since_timestamp: Unix timestamp; only return trades after this.

        Returns:
            Empty list (placeholder). Will return list[dict] in Phase 2.
        """
        # Phase 2: will query on-chain event history
        return []

    def is_active(self) -> bool:
        """Whether on-chain monitoring is actively running."""
        return self._monitoring

    def stats(self) -> dict:
        """Monitoring statistics."""
        return {
            "active": self._monitoring,
            "tracked_wallets": len(self._tracked_addresses),
            "rpc_configured": bool(self._rpc_url),
            "chain_id": self._chain_id,
        }
