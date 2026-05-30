"""OutcomeFiller — background thread that fills future-price outcomes.

Runs as a daemon thread during the trading session. Every check_interval_s
(default 60s), it:
  1. Queries journal entries with incomplete outcome_filled bitmask
  2. For each entry, checks if enough time has elapsed for each horizon
  3. Gets the current price from the live feed
  4. Fills in the outcome columns

This enables counterfactual analysis: "If we had taken this rejected signal,
what would have happened?" and "Which gates are over-filtering?"
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Optional

from core.journal.trade_journal import (
    FILLED_15M, FILLED_1H, FILLED_4H, FILLED_24H,
    HORIZONS, TradeJournal,
)

log = logging.getLogger("outcome_filler")


class OutcomeFiller:
    """Background daemon that fills price outcomes in the TradeJournal.

    Usage:
        filler = OutcomeFiller(journal, get_price_fn=feed.get_price)
        filler.start()
        ...
        filler.stop()

    get_price_fn: callable(pair: str) -> float | None
        Returns the current mid-price for a pair, or None if unavailable.
    """

    def __init__(
        self,
        journal: TradeJournal,
        get_price_fn: Callable[[str], Optional[float]],
        check_interval_s: float = 60.0,
    ) -> None:
        self._journal = journal
        self._get_price = get_price_fn
        self._interval = check_interval_s
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._stats = {"checks": 0, "filled": 0, "errors": 0}

    def start(self) -> None:
        """Start the background filler thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="outcome-filler",
        )
        self._thread.start()
        log.info("OutcomeFiller started (interval=%.0fs)", self._interval)

    def stop(self) -> None:
        """Stop the background filler thread."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)
        log.info(
            "OutcomeFiller stopped: %d checks, %d outcomes filled, %d errors",
            self._stats["checks"], self._stats["filled"], self._stats["errors"],
        )

    def stats(self) -> dict:
        return dict(self._stats)

    def _run(self) -> None:
        # Wait 60s before first check to let prices stabilize
        self._stop_event.wait(60.0)

        while not self._stop_event.is_set():
            try:
                self._check_pending()
            except Exception as e:
                log.error("OutcomeFiller error: %s", e, exc_info=True)
                self._stats["errors"] += 1
            self._stop_event.wait(self._interval)

    def _check_pending(self) -> None:
        """Check all pending entries and fill outcomes where time has elapsed."""
        self._stats["checks"] += 1
        pending = self._journal.get_pending_outcomes(limit=500)
        if not pending:
            return

        now = datetime.now(timezone.utc)
        filled_count = 0

        for entry in pending:
            try:
                entry_ts = datetime.fromisoformat(entry["ts"])
            except (ValueError, TypeError):
                continue

            elapsed_s = (now - entry_ts).total_seconds()
            current_filled = entry["outcome_filled"] or 0
            pair = entry["pair"]

            for label, horizon_s, bitmask in HORIZONS:
                # Skip if already filled or not enough time elapsed
                if current_filled & bitmask:
                    continue
                if elapsed_s < horizon_s:
                    continue

                # Get current price
                price = self._get_price(pair)
                if price is None or price <= 0:
                    continue

                try:
                    self._journal.fill_outcome(
                        entry["entry_id"], label, price,
                    )
                    filled_count += 1
                except Exception as e:
                    log.debug("Fill error %s/%s: %s", entry["entry_id"], label, e)
                    self._stats["errors"] += 1

        if filled_count > 0:
            self._stats["filled"] += filled_count
            log.info("OutcomeFiller: filled %d outcomes from %d pending entries",
                     filled_count, len(pending))

    def fill_now(self) -> int:
        """Manual trigger: fill all pending outcomes immediately. Returns count."""
        self._check_pending()
        return self._stats["filled"]
