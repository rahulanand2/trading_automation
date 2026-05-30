#!/usr/bin/env python3
"""
scripts/run_weather_scanner.py — Weather edge scanner (conditional).

Only runs if Polymarket adapter is connected and active.
Compares NOAA forecasts to Polymarket weather markets.

If Polymarket not accessible, exits with:
    "Weather edge requires Polymarket access. Skipping."

Usage:
    python3 scripts/run_weather_scanner.py
    python3 scripts/run_weather_scanner.py --interval 900 --cities nyc,chicago

Requires:
    - Polymarket accessible (via Gate.io or Web3 wallet)
    - NOAA API (public, no key needed)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

log = logging.getLogger("weather_scanner")

_shutdown = asyncio.Event()


def _setup_logging(log_dir: str) -> None:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_file = Path(log_dir) / f"weather_{datetime.now().strftime('%Y%m%d')}.log"
    fmt = "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file),
        ],
    )


def _save_opportunities(opps: list[dict], log_dir: str) -> None:
    if not opps:
        return
    path = Path(log_dir) / f"weather_opps_{datetime.now().strftime('%Y%m%d')}.jsonl"
    with open(path, "a") as f:
        for opp in opps:
            f.write(json.dumps(opp) + "\n")


async def _send_telegram_alert(opp: dict) -> None:
    try:
        from monitor.telegram_alerts import send_alert
    except ImportError:
        return
    msg = (
        f"🌤️ WEATHER EDGE\n"
        f"Confidence: {opp['confidence']:.0%}\n"
        f"Edge: {opp['expected_profit_per_dollar']:.1%}\n"
        f"---\n"
        f"{opp['reasoning']}"
    )
    try:
        await send_alert(msg)
    except Exception:
        pass


async def _check_polymarket() -> bool:
    """Check if Polymarket is accessible."""
    try:
        from connectors.prediction_markets.polymarket_adapter import PolymarketAdapter
        adapter = PolymarketAdapter(paper_mode=True)
        return await adapter.health_check()
    except Exception:
        return False


async def main(args: argparse.Namespace) -> None:
    paper_mode = os.getenv("ALPHA_MODE", "paper").lower() != "live"
    mode_str = "PAPER" if paper_mode else "LIVE"

    # Check Polymarket access first
    log.info("Checking Polymarket access...")
    poly_ok = await _check_polymarket()
    if not poly_ok:
        log.info("Weather edge requires Polymarket access. Skipping.")
        print("Weather edge requires Polymarket access. Skipping.")
        return

    log.info(f"Weather Edge Scanner starting in {mode_str} mode")

    # Initialize components
    from connectors.noaa.client import NOAAClient
    from connectors.prediction_markets.polymarket_adapter import PolymarketAdapter
    from brain.probability_engine.weather_edge import WeatherEdge

    noaa = NOAAClient()
    polymarket = PolymarketAdapter(paper_mode=paper_mode)
    weather = WeatherEdge(noaa_client=noaa, polymarket=polymarket)

    if not weather.is_active():
        log.error("Weather edge failed to initialize")
        return

    signal.signal(signal.SIGINT, lambda s, f: _shutdown.set())
    signal.signal(signal.SIGTERM, lambda s, f: _shutdown.set())

    log.info(f"Scanning every {args.interval}s across {len(args.cities)} cities")

    while not _shutdown.is_set():
        try:
            opportunities = await weather.scan_all_cities()

            if opportunities:
                log.info(f"Found {len(opportunities)} weather edge opportunities")
                _save_opportunities(opportunities, args.log_dir)

                for opp in opportunities:
                    edge = opp.get("expected_profit_per_dollar", 0)
                    if edge > 0.30:  # Alert for edge > 30pp
                        await _send_telegram_alert(opp)
            else:
                log.info("No weather edge opportunities this scan")
        except Exception as e:
            log.error(f"Weather scan error: {e}", exc_info=True)

        try:
            await asyncio.wait_for(_shutdown.wait(), timeout=args.interval)
            break
        except asyncio.TimeoutError:
            pass

    await noaa.close()
    log.info("Weather scanner shutdown complete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Weather edge scanner")
    parser.add_argument(
        "--interval", type=int, default=900,
        help="Seconds between scans (default: 900 = 15 minutes)",
    )
    parser.add_argument(
        "--cities", type=str, default="nyc,chicago,seattle,atlanta,dallas,miami,los angeles,denver,phoenix,minneapolis",
        help="Comma-separated cities to scan",
    )
    parser.add_argument(
        "--log-dir", type=str, default="logs/weather",
        help="Directory for logs",
    )
    args = parser.parse_args()
    args.cities = [c.strip() for c in args.cities.split(",")]
    return args


if __name__ == "__main__":
    args = parse_args()
    _setup_logging(args.log_dir)
    asyncio.run(main(args))
