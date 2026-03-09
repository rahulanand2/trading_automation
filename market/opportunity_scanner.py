"""
Continuous Opportunity Scanner.
Scans ALL Coinbase pairs every scan_interval minutes for sudden movers.
When a pair shows unusual activity (volume spike, price surge), it gets
immediately added to the live watchlist for trading.

This is the "always looking" component — the bot never stops searching
for new opportunities across the entire market.

ZERO real orders. Read-only API calls only.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone

log = logging.getLogger("opportunity_scanner")


class OpportunityScanner:
    """
    Usage:
        scanner = OpportunityScanner(
            pair_universe, pair_scorer, watchlist_mgr,
            scan_interval_min=15
        )
        scanner.start()   # Runs in background thread
        scanner.stop()
    """

    # A pair is a "mover" if its price changed by this much since last scan
    PRICE_MOVE_THRESH = 0.02     # 2% price move
    # Volume must be at least this much (USD 24h) to consider
    MIN_VOLUME_USD = 1_000_000
    # Maximum spread to consider a pair tradeable
    MAX_SPREAD_BPS = 50
    # How many new pairs to add per scan cycle (prevent overloading)
    MAX_ADDITIONS_PER_SCAN = 3
    # Minimum score to add a mover to the watchlist
    MIN_SCORE_TO_ADD = 45.0

    def __init__(self, pair_universe, pair_scorer, watchlist_mgr,
                 trade_brain=None, scan_interval_min: int = 15):
        self._universe = pair_universe
        self._scorer = pair_scorer
        self._watchlist = watchlist_mgr
        self._brain = trade_brain
        self._interval = scan_interval_min * 60

        self._stop = threading.Event()
        self._thread = None

        # Track prices from previous scan to detect moves
        self._prev_prices: dict[str, float] = {}

        # Stats
        self.scans_completed = 0
        self.movers_found = 0
        self.pairs_added = 0

    def start(self):
        """Start background scanning thread."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        log.info(f"Opportunity scanner started (every {self._interval // 60}min)")

    def stop(self):
        """Stop scanning."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def _run(self):
        """Background loop: scan → find movers → score → add to watchlist."""
        # Initial price snapshot
        self._snapshot_prices()

        while not self._stop.is_set():
            self._stop.wait(timeout=self._interval)
            if self._stop.is_set():
                break

            try:
                self._scan_cycle()
            except Exception as e:
                log.error(f"Scan cycle error: {e}", exc_info=True)

    def _snapshot_prices(self):
        """Take a price snapshot of all tradeable pairs."""
        try:
            candidates = self._universe.get_tradeable_candidates(
                min_volume_usd=self.MIN_VOLUME_USD,
                max_spread_bps=self.MAX_SPREAD_BPS,
                include_high_risk=True,
            )
            for meta in candidates:
                if meta.price and meta.price > 0:
                    self._prev_prices[meta.symbol] = meta.price
            log.info(f"Scanner: Snapshot {len(self._prev_prices)} pair prices")
        except Exception as e:
            log.error(f"Price snapshot failed: {e}")

    def _scan_cycle(self):
        """One full scan cycle: find movers, score them, add winners."""
        self.scans_completed += 1
        log.info(f"SCAN CYCLE #{self.scans_completed} starting...")

        # Get fresh prices for ALL tradeable pairs
        try:
            candidates = self._universe.get_tradeable_candidates(
                min_volume_usd=self.MIN_VOLUME_USD,
                max_spread_bps=self.MAX_SPREAD_BPS,
                include_high_risk=True,
            )
        except Exception as e:
            log.error(f"Failed to get candidates: {e}")
            return

        # Detect movers: pairs with significant price change since last scan
        movers = []
        for meta in candidates:
            if not meta.price or meta.price <= 0:
                continue

            prev = self._prev_prices.get(meta.symbol)
            if prev and prev > 0:
                change_pct = abs(meta.price - prev) / prev
                if change_pct >= self.PRICE_MOVE_THRESH:
                    direction = 1 if meta.price > prev else -1
                    movers.append((meta.symbol, change_pct, direction, meta))
                    log.info(
                        f"MOVER: {meta.symbol} "
                        f"{'UP' if direction > 0 else 'DOWN'} "
                        f"{change_pct*100:.1f}% "
                        f"(${prev:,.4f} -> ${meta.price:,.4f})"
                    )

            # Update snapshot
            self._prev_prices[meta.symbol] = meta.price

        self.movers_found += len(movers)

        if not movers:
            log.info(f"Scan #{self.scans_completed}: No movers detected")
            return

        # Sort by magnitude of move (biggest movers first)
        movers.sort(key=lambda x: x[1], reverse=True)
        log.info(f"Scan #{self.scans_completed}: {len(movers)} movers found")

        # Score the movers and add best to watchlist
        active_pairs = set(self._watchlist.get_active_pairs())
        added = 0

        for symbol, change_pct, direction, meta in movers:
            if added >= self.MAX_ADDITIONS_PER_SCAN:
                break

            # Skip if already in watchlist
            if symbol in active_pairs:
                continue

            # Skip if brain says this pair is bad
            if self._brain and self._brain.should_skip_pair(symbol):
                log.info(f"Scanner: Skipping {symbol} — blacklisted by brain")
                continue

            # Score the pair
            try:
                scores = self._scorer.score_and_rank([meta], top_n=1)
                if not scores:
                    continue

                score = scores[0]
                if score.total_score < self.MIN_SCORE_TO_ADD:
                    log.info(
                        f"Scanner: {symbol} score {score.total_score:.0f} "
                        f"below threshold {self.MIN_SCORE_TO_ADD}"
                    )
                    continue

                # Add to watchlist — this triggers subscribe + warmup
                self._watchlist.add_pair(symbol, score)
                added += 1
                self.pairs_added += 1
                log.info(
                    f"SCANNER ADD: {symbol} (score={score.total_score:.0f}, "
                    f"move={change_pct*100:.1f}%, regime={score.market_regime})"
                )
            except Exception as e:
                log.error(f"Failed to score/add {symbol}: {e}")

        log.info(
            f"Scan #{self.scans_completed} complete: "
            f"{len(movers)} movers, {added} added | "
            f"Lifetime: {self.movers_found} found, {self.pairs_added} added"
        )

    def stats(self) -> dict:
        return {
            "scans_completed": self.scans_completed,
            "movers_found": self.movers_found,
            "pairs_added": self.pairs_added,
            "tracked_pairs": len(self._prev_prices),
            "scan_interval_min": self._interval // 60,
        }
