"""
CLI tool to download and cache historical OHLCV data from Coinbase.

Usage:
  python scripts/download_data.py --pair BTC-USD --period 24months
  python scripts/download_data.py --pair ETH-USD --period 12months --timeframe 1h
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from monitor.logger import setup_logging
from data.fetcher import CoinbaseDataFetcher

PERIOD_TO_DAYS = {
    "1month": 30,
    "3months": 90,
    "6months": 180,
    "12months": 365,
    "24months": 730,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Coinbase OHLCV candle data")
    parser.add_argument("--pair", default="BTC-USD", help="Trading pair (e.g. BTC-USD)")
    parser.add_argument(
        "--period",
        default="24months",
        choices=list(PERIOD_TO_DAYS.keys()),
        help="Historical period to download",
    )
    parser.add_argument(
        "--timeframe",
        default="1h",
        choices=["1m", "5m", "15m", "1h", "6h", "1d"],
        help="Candle granularity",
    )
    args = parser.parse_args()

    logger = setup_logging("download_data")
    days = PERIOD_TO_DAYS[args.period]

    logger.info(f"Downloading {args.period} ({days} days) of {args.pair} at {args.timeframe} granularity...")

    fetcher = CoinbaseDataFetcher(granularity=args.timeframe)
    df = fetcher.fetch(pair=args.pair, days=days)

    if df.empty:
        logger.error("No data downloaded. Check your API keys and network connection.")
        sys.exit(1)

    logger.info(f"✅ Downloaded {len(df)} bars for {args.pair}")
    logger.info(f"   Period: {df.index[0]} → {df.index[-1]}")
    logger.info(f"   Cached to: data/cache/{args.pair.replace('-','_')}_{args.timeframe}.parquet")


if __name__ == "__main__":
    main()
