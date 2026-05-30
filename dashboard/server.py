#!/usr/bin/env python3
"""
Read-only dashboard server for the autonomous trading bot.

Reads JSON/CSV files written by the bot — never imports bot modules,
never calls Coinbase API, never writes to bot files.

Usage:
    python3 dashboard/server.py
    # Open http://localhost:5001
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
LOGS = ROOT / "logs"

app = FastAPI(title="Trading Bot Dashboard", docs_url=None, redoc_url=None)

# Serve static files (HTML/JS/CSS)
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


# ── Helpers ──────────────────────────────────────────────────────────

def _read_json(path: Path) -> dict | list | None:
    """Read a JSON file, return None on any error."""
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _find_latest_session_log() -> Path | None:
    """Find the most recent bot log file (session_* or auto_*)."""
    candidates = list(LOGS.glob("session_*.log")) + list(LOGS.glob("auto_*.log"))
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]


def _find_latest_auto_log() -> Path | None:
    """Find the most recent auto_YYYY-MM-DD.log file."""
    logs = sorted(LOGS.glob("auto_*.log"), key=lambda p: p.stat().st_mtime,
                  reverse=True)
    return logs[0] if logs else None



# CLOSE rows have a different column order than the OPEN header.
# DictReader maps all rows via the OPEN header, causing field misalignment.
# We define the known CLOSE column order to manually remap.
CLOSE_COLUMNS = [
    "event", "id", "pair", "direction", "size_gbp", "entry_price",
    "exit_price", "pnl_gbp", "pnl_pct", "entry_fee", "exit_fee",
    "total_fees", "reason", "opened_at", "closed_at", "duration_min",
    "strategy", "regime", "quote_currency", "trail_active", "best_price",
    "is_partial", "total_partial_closes", "remaining_pct",
]


def _read_trades_csv() -> list[dict]:
    """Read today's trades CSV, falling back to the most recent one.

    OPEN and CLOSE rows have different column schemas — we read raw rows
    and remap CLOSE rows using their known column order.
    """
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    path = LOGS / f"trades_{today}.csv"
    if not path.exists():
        # Find the most recent trades CSV
        csvs = sorted(LOGS.glob("trades_*.csv"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        if not csvs:
            return []
        path = csvs[0]

    trades = []
    try:
        with open(path) as f:
            reader = csv.reader(f)
            header = next(reader, None)  # OPEN header
            if not header:
                return []

            for raw_row in reader:
                if not raw_row:
                    continue
                event = raw_row[0].strip()
                if event == "CLOSE" and len(raw_row) >= len(CLOSE_COLUMNS):
                    row = dict(zip(CLOSE_COLUMNS, raw_row))
                else:
                    # OPEN rows or unknown: map via the header
                    row = dict(zip(header, raw_row))
                trades.append(row)
    except Exception:
        pass
    return trades


# ── API Endpoints ────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the dashboard HTML."""
    html_path = STATIC / "index.html"
    return HTMLResponse(html_path.read_text())


@app.get("/api/status")
async def get_status():
    """Main dashboard state (portfolio, session, stats)."""
    state = _read_json(DATA / "dashboard_state.json")
    if state is None:
        return {"error": "Bot not running or state file not found", "ts": None}
    return state


@app.get("/api/signals")
async def get_signals():
    """Signal log (taken + rejected evaluations)."""
    signals = _read_json(DATA / "signal_log.json")
    if signals is None:
        return []
    return signals


@app.get("/api/trades")
async def get_trades():
    """Trade history from today's CSV."""
    return _read_trades_csv()


@app.get("/api/pairs")
async def get_pairs():
    """Active pairs with scores and prices."""
    state = _read_json(DATA / "dashboard_state.json")
    if state is None:
        return []
    return state.get("pairs", [])


@app.get("/api/protection")
async def get_protection():
    """Protection engine stats."""
    state = _read_json(DATA / "dashboard_state.json")
    if state is None:
        return {}
    stats = state.get("stats", {})
    return {
        "protection": stats.get("protection", {}),
        "kill_switch": stats.get("kill_switch", {}),
        "brain": stats.get("brain", {}),
    }


@app.get("/api/log/stream")
async def log_stream(request: Request):
    """SSE endpoint: streams the bot's session log in real time."""

    async def event_generator():
        log_path = _find_latest_session_log()
        if log_path is None:
            yield "data: [No session log found]\n\n"
            return

        # Start from the last 50 lines
        try:
            with open(log_path) as f:
                lines = f.readlines()
            tail = lines[-50:] if len(lines) > 50 else lines
            for line in tail:
                yield f"data: {line.rstrip()}\n\n"
        except Exception:
            pass

        # Then stream new lines
        try:
            with open(log_path) as f:
                f.seek(0, 2)  # Seek to end
                while True:
                    if await request.is_disconnected():
                        break
                    line = f.readline()
                    if line:
                        yield f"data: {line.rstrip()}\n\n"
                    else:
                        await asyncio.sleep(1)
        except Exception:
            pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5001, log_level="info")
