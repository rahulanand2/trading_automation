#!/usr/bin/env python3
"""
scripts/run_arbitrage_scanner.py — Standalone multi-platform arbitrage scanner.

Continuously scans all connected prediction market platforms for logical
arbitrage opportunities. Runs in paper mode by default.

Usage:
    python3 scripts/run_arbitrage_scanner.py
    python3 scripts/run_arbitrage_scanner.py --interval 300 --min-confidence 0.7
    ALPHA_MODE=live python3 scripts/run_arbitrage_scanner.py  # DANGEROUS

Features:
    - 5-minute scan loop (configurable)
    - Paper mode default (respects ALPHA_MODE env)
    - Telegram alerts for confidence > 0.8
    - Graceful shutdown on SIGINT/SIGTERM
    - JSON log of all detected opportunities
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.schemas import PredictionMarket
from brain.probability_engine.logical_arbitrage import LogicalArbitrageScanner
from brain.probability_engine.odds_converter import OddsConverter

log = logging.getLogger("arbitrage_scanner")

# Graceful shutdown flag
_shutdown = asyncio.Event()


def _setup_logging(log_dir: str) -> None:
    """Configure logging to console and file."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_file = Path(log_dir) / f"arbitrage_{datetime.now().strftime('%Y%m%d')}.log"

    fmt = "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file),
        ],
    )


def _load_known_relationships(config_path: str) -> tuple[dict, list, dict]:
    """Load known subset, exhaustive, and correlation relationships.

    Args:
        config_path: Path to JSON config file.

    Returns:
        (known_subsets, exhaustive_sets, known_correlations).
    """
    path = Path(config_path)
    if not path.exists():
        log.info(f"No relationship config at {config_path}, using empty defaults")
        return {}, [], {}

    try:
        data = json.loads(path.read_text())
        return (
            data.get("subsets", {}),
            data.get("exhaustive_sets", []),
            data.get("correlations", {}),
        )
    except Exception as e:
        log.warning(f"Failed to load relationships config: {e}")
        return {}, [], {}


def _save_opportunities(opportunities: list[dict], log_dir: str) -> None:
    """Append opportunities to the daily JSON log."""
    if not opportunities:
        return
    path = Path(log_dir) / f"arbitrage_opps_{datetime.now().strftime('%Y%m%d')}.jsonl"
    with open(path, "a") as f:
        for opp in opportunities:
            f.write(json.dumps(opp) + "\n")


async def _send_telegram_alert(opportunity: dict) -> None:
    """Send Telegram alert for high-confidence opportunities."""
    try:
        from monitor.telegram_alerts import send_alert
    except ImportError:
        log.debug("Telegram alerts not available")
        return

    arb_type = opportunity["arb_type"]
    confidence = opportunity["confidence"]
    profit = opportunity["expected_profit_per_dollar"]
    platforms = ", ".join(opportunity["platforms_involved"])
    reasoning = opportunity["reasoning"]

    message = (
        f"🎯 ARBITRAGE DETECTED\n"
        f"Type: {arb_type}\n"
        f"Confidence: {confidence:.0%}\n"
        f"Profit/dollar: {profit:.2%}\n"
        f"Platforms: {platforms}\n"
        f"---\n"
        f"{reasoning}"
    )

    try:
        await send_alert(message)
    except Exception as e:
        log.debug(f"Telegram send failed: {e}")


async def _init_adapters(paper_mode: bool):
    """Initialize prediction market adapters.

    Returns:
        (aggregator, signal_feeds) or (None, []) if no adapters available.
    """
    adapters = []
    signal_feeds = []

    # Try Betfair
    try:
        from connectors.prediction_markets.betfair_adapter import BetfairAdapter
        betfair = BetfairAdapter(paper_mode=paper_mode)
        healthy = await betfair.health_check()
        if healthy:
            adapters.append(betfair)
            log.info("Betfair adapter connected")
        else:
            log.info("Betfair adapter not available (credentials missing or API down)")
    except Exception as e:
        log.info(f"Betfair adapter skipped: {e}")

    # Try Opinion.Trade
    try:
        from connectors.prediction_markets.opinion_adapter import OpinionTradeAdapter
        opinion = OpinionTradeAdapter(paper_mode=paper_mode)
        healthy = await opinion.health_check()
        if healthy:
            adapters.append(opinion)
            log.info("Opinion.Trade adapter connected")
        else:
            log.info("Opinion.Trade adapter not available")
    except Exception as e:
        log.info(f"Opinion.Trade adapter skipped: {e}")

    # Try Polymarket (may be disabled for UK)
    try:
        from connectors.prediction_markets.polymarket_adapter import PolymarketAdapter
        poly = PolymarketAdapter(paper_mode=paper_mode)
        healthy = await poly.health_check()
        if healthy:
            adapters.append(poly)
            log.info("Polymarket adapter connected")
        else:
            log.info("Polymarket adapter not available (likely UK-restricted)")
    except Exception as e:
        log.info(f"Polymarket adapter skipped: {e}")

    # Signal feeds (read-only, always try)
    try:
        from connectors.prediction_markets.signal_feeds import MetaculusSignalFeed
        signal_feeds.append(MetaculusSignalFeed())
        log.info("Metaculus signal feed connected")
    except Exception as e:
        log.debug(f"Metaculus feed skipped: {e}")

    try:
        from connectors.prediction_markets.signal_feeds import ManifoldSignalFeed
        signal_feeds.append(ManifoldSignalFeed())
        log.info("Manifold signal feed connected")
    except Exception as e:
        log.debug(f"Manifold feed skipped: {e}")

    if not adapters:
        log.warning("No prediction market adapters available. "
                     "Scanner will only use signal feeds for analysis.")
        return None, signal_feeds

    try:
        from connectors.prediction_markets.market_aggregator import PredictionMarketAggregator
        aggregator = PredictionMarketAggregator(adapters)
        return aggregator, signal_feeds
    except Exception as e:
        log.error(f"Failed to create aggregator: {e}")
        return None, signal_feeds


async def scan_loop(
    scanner: LogicalArbitrageScanner,
    interval_seconds: int,
    min_confidence: float,
    alert_threshold: float,
    log_dir: str,
) -> None:
    """Main scan loop. Runs until shutdown signal received."""
    log.info(
        f"Starting scan loop: interval={interval_seconds}s, "
        f"min_confidence={min_confidence}, alert_threshold={alert_threshold}"
    )

    while not _shutdown.is_set():
        try:
            opportunities = await scanner.run_scan()

            # Filter by minimum confidence
            filtered = [
                o for o in opportunities
                if o["confidence"] >= min_confidence
            ]

            if filtered:
                log.info(f"Found {len(filtered)} opportunities above confidence threshold:")
                for opp in filtered:
                    log.info(
                        f"  [{opp['arb_type']}] conf={opp['confidence']:.0%} "
                        f"profit={opp['expected_profit_per_dollar']:.2%} "
                        f"platforms={opp['platforms_involved']}"
                    )
                _save_opportunities(filtered, log_dir)

                # Alert on high-confidence opportunities
                for opp in filtered:
                    if opp["confidence"] >= alert_threshold:
                        await _send_telegram_alert(opp)
            else:
                log.info("No opportunities above threshold this scan")

        except Exception as e:
            log.error(f"Scan error: {e}", exc_info=True)

        # Wait for next scan or shutdown
        try:
            await asyncio.wait_for(
                _shutdown.wait(),
                timeout=interval_seconds,
            )
            break  # Shutdown signalled
        except asyncio.TimeoutError:
            pass  # Time for next scan


def _handle_signal(signum, frame):
    """Handle SIGINT/SIGTERM gracefully."""
    log.info(f"Received signal {signum}, shutting down...")
    _shutdown.set()


async def main(args: argparse.Namespace) -> None:
    """Main entry point."""
    paper_mode = os.getenv("ALPHA_MODE", "paper").lower() != "live"
    mode_str = "PAPER" if paper_mode else "LIVE"
    log.info(f"Arbitrage Scanner starting in {mode_str} mode")

    if not paper_mode:
        log.warning("⚠️  LIVE MODE — real money at risk!")

    # Load known relationships
    subsets, exhaustive, correlations = _load_known_relationships(
        args.relationships_config
    )

    # Initialize adapters
    aggregator, signal_feeds = await _init_adapters(paper_mode)
    if aggregator is None:
        log.error("No market adapters available. Exiting.")
        return

    # Create scanner
    scanner = LogicalArbitrageScanner(
        aggregator=aggregator,
        known_subsets=subsets,
        exhaustive_sets=exhaustive,
        known_correlations=correlations,
        signal_feeds=signal_feeds,
    )

    # Register signal handlers
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # Run scan loop
    await scan_loop(
        scanner=scanner,
        interval_seconds=args.interval,
        min_confidence=args.min_confidence,
        alert_threshold=args.alert_threshold,
        log_dir=args.log_dir,
    )

    log.info("Scanner shutdown complete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-platform prediction market arbitrage scanner",
    )
    parser.add_argument(
        "--interval", type=int, default=300,
        help="Seconds between scans (default: 300 = 5 minutes)",
    )
    parser.add_argument(
        "--min-confidence", type=float, default=0.5,
        help="Minimum confidence to log an opportunity (default: 0.5)",
    )
    parser.add_argument(
        "--alert-threshold", type=float, default=0.8,
        help="Confidence threshold for Telegram alerts (default: 0.8)",
    )
    parser.add_argument(
        "--relationships-config", type=str,
        default="config/arbitrage_relationships.json",
        help="Path to known subset/exhaustive/correlation config",
    )
    parser.add_argument(
        "--log-dir", type=str, default="logs/arbitrage",
        help="Directory for arbitrage logs and opportunity JSONs",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    _setup_logging(args.log_dir)
    asyncio.run(main(args))
