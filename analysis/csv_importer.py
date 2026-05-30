"""Import historical trades from logs/trades_*.csv into SessionStore.

Each CSV file represents one day's activity. CLOSE rows contain trade summaries
with fields matching the SessionStore trades table. OPEN rows are skipped since
they represent position openings, not completed trades.

Usage:
    python3 -m analysis.csv_importer            # imports all CSVs
    python3 -m analysis.csv_importer --dry-run   # preview without writing
"""
from __future__ import annotations

import csv
import glob
import logging
import os
import sys
from pathlib import Path

from analysis.session_store import SessionStore

log = logging.getLogger("csv_importer")

# CLOSE row keys as written by PaperPortfolio._close() → _csv_log()
_CLOSE_FIELDS = [
    "event", "id", "pair", "direction", "size_gbp", "entry_price",
    "exit_price", "pnl_gbp", "pnl_pct", "entry_fee", "exit_fee",
    "total_fees", "reason", "opened_at", "closed_at", "duration_min",
    "strategy", "regime", "quote_currency", "trail_active", "best_price",
    "is_partial", "total_partial_closes", "remaining_pct",
]


def _parse_close_row(row: dict) -> dict:
    """Convert a CSV CLOSE row dict into a SessionStore trade dict."""
    def _float(v, default=0.0):
        try:
            return float(v) if v not in (None, "", "None") else default
        except (ValueError, TypeError):
            return default

    trail = row.get("trail_active", "False")
    trail_bool = trail not in ("False", "0", "", "false", "None", None)

    return {
        "id": row.get("id", ""),
        "pair": row.get("pair", ""),
        "direction": row.get("direction", "LONG"),
        "size_gbp": _float(row.get("size_gbp")),
        "entry_price": _float(row.get("entry_price")),
        "exit_price": _float(row.get("exit_price")),
        "pnl_gbp": _float(row.get("pnl_gbp")),
        "pnl_pct": _float(row.get("pnl_pct")),
        "entry_fee": _float(row.get("entry_fee")),
        "exit_fee": _float(row.get("exit_fee")),
        "total_fees": _float(row.get("total_fees")),
        "reason": row.get("reason", ""),
        "opened_at": row.get("opened_at", ""),
        "closed_at": row.get("closed_at", ""),
        "duration_min": _float(row.get("duration_min")),
        "strategy": row.get("strategy", ""),
        "regime": row.get("regime", ""),
        "quote_currency": row.get("quote_currency", "USD"),
        "trail_active": trail_bool,
        "best_price": _float(row.get("best_price")),
        "remaining_pct": _float(row.get("remaining_pct"), 1.0),
    }


def import_csvs(
    log_dir: str = "logs",
    db_path: str = "data/session_store.db",
    dry_run: bool = False,
) -> dict:
    """Import all trades_*.csv files into the session store.

    Returns:
        {"files": int, "trades": int, "skipped": int, "errors": int}
    """
    csv_files = sorted(glob.glob(os.path.join(log_dir, "trades_*.csv")))
    if not csv_files:
        log.info("No CSV files found in %s", log_dir)
        return {"files": 0, "trades": 0, "skipped": 0, "errors": 0}

    store = None
    if not dry_run:
        store = SessionStore(db_path=db_path, session_id="csv_import")
        store.session_id = "csv_import"

    stats = {"files": 0, "trades": 0, "skipped": 0, "errors": 0}

    for fpath in csv_files:
        date = Path(fpath).stem.replace("trades_", "")
        log.info("Importing %s ...", fpath)
        stats["files"] += 1

        try:
            with open(fpath, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    event = row.get("event", "")
                    if event != "CLOSE":
                        stats["skipped"] += 1
                        continue

                    try:
                        trade = _parse_close_row(row)
                        if not dry_run:
                            # Tag with date-based session for traceability
                            store.session_id = f"csv_{date}"
                            store.record_trade(trade)
                        stats["trades"] += 1
                    except Exception as e:
                        log.warning("Error parsing row in %s: %s", fpath, e)
                        stats["errors"] += 1

        except Exception as e:
            log.error("Failed to read %s: %s", fpath, e)
            stats["errors"] += 1

    if store:
        # Create synthetic session records for each imported date
        imported_dates = set()
        for fpath in csv_files:
            date = Path(fpath).stem.replace("trades_", "")
            imported_dates.add(date)

        for date in sorted(imported_dates):
            store.session_id = f"csv_{date}"
            try:
                with store._lock:
                    existing = store._conn.execute(
                        "SELECT 1 FROM sessions WHERE session_id = ?",
                        (f"csv_{date}",),
                    ).fetchone()
                if not existing:
                    with store._lock:
                        store._conn.execute(
                            """INSERT INTO sessions
                               (session_id, started_at, capital_gbp, verdict)
                               VALUES (?, ?, ?, ?)""",
                            (f"csv_{date}", f"{date}T00:00:00+00:00", 200.0,
                             "imported_from_csv"),
                        )
                        store._conn.commit()
            except Exception as e:
                log.warning("Could not create session for %s: %s", date, e)

        store.close()

    log.info("Import complete: %d files, %d trades, %d skipped, %d errors",
             stats["files"], stats["trades"], stats["skipped"], stats["errors"])
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    dry = "--dry-run" in sys.argv
    if dry:
        print("=== DRY RUN (no writes) ===")
    result = import_csvs(dry_run=dry)
    print(f"\nResult: {result}")
