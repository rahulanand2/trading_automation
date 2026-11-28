#!/usr/bin/env python3
"""
scripts/run_betfair_scanner.py — Betfair edge scanner.

Scans Betfair Exchange for information edge, economics edge,
market making opportunities, and late certainty trades.

Usage:
    python3 scripts/run_betfair_scanner.py                       # paper mode
    ALPHA_MODE=live python3 scripts/run_betfair_scanner.py       # live mode

Requires:
    - Betfair account with API app key
    - BETFAIR_USERNAME, BETFAIR_PASSWORD, BETFAIR_APP_KEY env vars
    - ANTHROPIC_API_KEY for Claude-powered analysis (optional but recommended)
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

from brain.probability_engine.betfair_edge import (
    BetfairEdgeEngine,
    POLITICAL_SCAN_INTERVAL,
    ECONOMICS_SCAN_INTERVAL,
    MARKET_MAKING_INTERVAL,
    LATE_CERTAINTY_INTERVAL,
)

log = logging.getLogger("betfair_scanner")

_shutdown = asyncio.Event()


def _setup_logging(log_dir: str) -> None:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_file = Path(log_dir) / f"betfair_{datetime.now().strftime('%Y%m%d')}.log"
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
    path = Path(log_dir) / f"betfair_opps_{datetime.now().strftime('%Y%m%d')}.jsonl"
    with open(path, "a") as f:
        for opp in opps:
            f.write(json.dumps(opp) + "\n")


async def _send_telegram_alert(opp: dict) -> None:
    try:
        from monitor.telegram_alerts import send_alert
    except ImportError:
        return
    msg = (
        f"🎯 BETFAIR EDGE\n"
        f"Type: {opp['arb_type']}\n"
        f"Confidence: {opp['confidence']:.0%}\n"
        f"Edge: {opp['expected_profit_per_dollar']:.1%}\n"
        f"---\n"
        f"{opp['reasoning']}"
    )
    try:
        await send_alert(msg)
    except Exception:
        pass


async def _init_engine(paper_mode: bool) -> BetfairEdgeEngine:
    """Initialize Betfair edge engine with available components."""
    betfair_adapter = None
    information_edge = None
    news_pipeline = None
    opinion_adapter = None

    # Betfair adapter
    try:
        from connectors.prediction_markets.betfair_adapter import BetfairAdapter
        betfair_adapter = BetfairAdapter(paper_mode=paper_mode)
        healthy = await betfair_adapter.health_check()
        if healthy:
            log.info("Betfair adapter connected")
        else:
            log.warning("Betfair adapter health check failed — running in paper mode")
    except Exception as e:
        log.warning(f"Betfair adapter init failed: {e}")

    # Information Edge (Claude API)
    try:
        from brain.information_edge.intelligence import InformationEdge
        information_edge = InformationEdge()
        log.info("Information Edge agent initialized")
    except Exception as e:
        log.info(f"Information Edge not available: {e}")

    # News pipeline
    try:
        from brain.information_edge.news_pipeline import NewsPipeline
        news_pipeline = NewsPipeline()
        log.info("News pipeline initialized")
    except Exception as e:
        log.info(f"News pipeline not available: {e}")

    # Opinion.Trade (optional cross-platform)
    try:
        from connectors.prediction_markets.opinion_adapter import OpinionTradeAdapter
        opinion_adapter = OpinionTradeAdapter(paper_mode=paper_mode)
        healthy = await opinion_adapter.health_check()
        if healthy:
            log.info("Opinion.Trade adapter connected")
        else:
            opinion_adapter = None
    except Exception:
        pass

    return BetfairEdgeEngine(
        betfair_adapter=betfair_adapter,
        information_edge=information_edge,
        news_pipeline=news_pipeline,
        opinion_adapter=opinion_adapter,
    )


async def scan_loop(
    engine: BetfairEdgeEngine,
    alert_threshold: float,
    log_dir: str,
) -> None:
    """Main scan loop with staggered strategy intervals."""
    # Start at -inf so every strategy scans on the first tick. The loop clock is
    # monotonic (seconds since boot), so 0.0 would skip early scans on a host
    # that booted less than one interval ago, e.g. a systemd service at startup.
    last_political = float("-inf")
    last_economics = float("-inf")
    last_mm = float("-inf")
    last_late = float("-inf")
    tick = 0

    while not _shutdown.is_set():
        tick += 1
        now = asyncio.get_running_loop().time()
        all_opps = []

        # Political: every 5 min
        if now - last_political >= POLITICAL_SCAN_INTERVAL:
            try:
                opps = await engine.scan_political_edge()
                all_opps.extend(opps)
                last_political = now
            except Exception as e:
                log.error(f"Political scan error: {e}")

        # Economics: every 5 min
        if now - last_economics >= ECONOMICS_SCAN_INTERVAL:
            try:
                opps = await engine.scan_economics_edge()
                all_opps.extend(opps)
                last_economics = now
            except Exception as e:
                log.error(f"Economics scan error: {e}")

        # Market making: every 10 min
        if now - last_mm >= MARKET_MAKING_INTERVAL:
            try:
                opps = await engine.scan_market_making_opportunities()
                all_opps.extend(opps)
                last_mm = now
            except Exception as e:
                log.error(f"Market making scan error: {e}")

        # Late certainty: every 2 min
        if now - last_late >= LATE_CERTAINTY_INTERVAL:
            try:
                opps = await engine.scan_late_certainty()
                all_opps.extend(opps)
                last_late = now
            except Exception as e:
                log.error(f"Late certainty scan error: {e}")

        if all_opps:
            log.info(f"Tick {tick}: {len(all_opps)} opportunities found")
            _save_opportunities(all_opps, log_dir)
            for opp in all_opps:
                if opp["confidence"] >= alert_threshold:
                    await _send_telegram_alert(opp)
        else:
            if tick % 6 == 0:  # Log every ~30s
                log.info(f"Tick {tick}: no opportunities above threshold")

        # Wait 5 seconds between ticks (strategies have their own intervals)
        try:
            await asyncio.wait_for(_shutdown.wait(), timeout=5)
            break
        except asyncio.TimeoutError:
            pass

    # Refresh news pipeline periodically
    if hasattr(engine, "_news") and engine._news:
        try:
            await engine._news.refresh()
        except Exception:
            pass


def _handle_signal(signum, frame):
    log.info(f"Received signal {signum}, shutting down...")
    _shutdown.set()


async def main(args: argparse.Namespace) -> None:
    paper_mode = os.getenv("ALPHA_MODE", "paper").lower() != "live"
    mode_str = "PAPER" if paper_mode else "LIVE"
    log.info(f"Betfair Edge Scanner starting in {mode_str} mode")

    if not paper_mode:
        log.warning("⚠️  LIVE MODE — real money at risk!")

    engine = await _init_engine(paper_mode)

    if not engine.is_active():
        log.warning("Betfair adapter not available — scanner will have limited functionality")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    await scan_loop(engine, args.alert_threshold, args.log_dir)
    log.info("Betfair scanner shutdown complete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Betfair edge scanner")
    parser.add_argument(
        "--alert-threshold", type=float, default=0.7,
        help="Confidence threshold for Telegram alerts (default: 0.7)",
    )
    parser.add_argument(
        "--log-dir", type=str, default="logs/betfair",
        help="Directory for logs and opportunity JSONs",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    _setup_logging(args.log_dir)
    asyncio.run(main(args))
