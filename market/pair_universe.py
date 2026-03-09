"""
Discovers ALL available trading pairs on Coinbase Advanced Trade.
Scans every quote currency (USD, EUR, GBP, USDT, BTC, etc.).
Applies quality filters to eliminate illiquid/untradeable pairs.
Returns a clean, ranked universe of candidates for further scoring.

No hardcoded pairs. The universe is rebuilt fresh every time from the API.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

from market.fx_rates import fx_cache

log = logging.getLogger("pair_universe")

# Base currencies to ALWAYS exclude (stablecoins, wrapped tokens — no directional edge)
_EXCLUDED_BASES = {
    "USDT", "USDC", "DAI", "BUSD", "TUSD", "GUSD", "PAX", "USDP",
    "FRAX", "LUSD",
    "WBTC", "WETH", "STETH", "CBETH", "RETH", "WSTETH", "SBTC",
}

# Stablecoin/fiat currencies — if BOTH base and quote are in this set, skip
# (e.g., USDC-EUR, USDT-USD, EUR-GBP — no crypto directional edge)
_STABLE_CURRENCIES = {
    "USD", "USDT", "USDC", "DAI", "BUSD", "TUSD", "GUSD", "PAX",
    "USDP", "FRAX", "LUSD", "EUR", "GBP",
}

# High risk base currencies (meme coins — high manipulation risk)
_HIGH_RISK_BASES = {
    "SHIB", "DOGE", "PEPE", "FLOKI", "BONK", "WIF", "MEME", "BOME",
}


def _should_exclude(base: str, quote: str) -> bool:
    """Return True if this pair should be excluded from the universe."""
    if base in _EXCLUDED_BASES:
        return True
    # Stablecoin-to-stablecoin or fiat-to-fiat: no directional crypto edge
    if base in _STABLE_CURRENCIES and quote in _STABLE_CURRENCIES:
        return True
    return False


@dataclass
class PairMetadata:
    """Core metadata for a tradeable pair."""
    symbol:           str
    base_currency:    str
    quote_currency:   str
    min_order_size:   float
    price:            float = 0.0
    volume_24h_usd:   float = 0.0
    price_change_24h: float = 0.0
    bid:              float = 0.0
    ask:              float = 0.0
    spread_bps:       float = 0.0
    status:           str   = "online"
    is_high_risk:     bool  = False
    trading_disabled: bool  = False


def _make_rest_client():
    """Create a RESTClient using the same credential resolution as LiveFeed."""
    from data.fetcher import CoinbaseDataFetcher, _patch_jwt_for_ed25519
    _patch_jwt_for_ed25519()
    fetcher = CoinbaseDataFetcher(granularity="1h")
    return fetcher._client


class PairUniverse:
    """
    Discovers, filters, and returns ALL tradeable Coinbase pairs.
    Supports all quote currencies: USD, EUR, GBP, USDT, BTC, etc.

    Usage:
        universe = PairUniverse()
        candidates = universe.get_tradeable_candidates(min_volume_usd=500_000)
    """

    VOLUME_FLOOR_USD = 100_000     # Lowered from $1M to capture more pairs
    MAX_SPREAD_BPS   = 80          # Widened from 50 to include less liquid pairs
    MIN_PRICE_USD    = 0.00001     # Normalized to USD-equivalent

    def __init__(self):
        self._client = _make_rest_client()

    def get_all_pairs(self) -> list[PairMetadata]:
        """Fetch ALL spot products from Coinbase API. No quote currency filter."""
        log.info("Fetching all available Coinbase products...")
        try:
            resp = self._client.get_products(product_type="SPOT")
            products = resp.products if hasattr(resp, "products") else resp.get("products", [])
        except Exception as e:
            log.error(f"Failed to fetch products: {e}")
            return []

        pairs = []
        quote_currencies_seen = set()
        for p in products:
            try:
                symbol = getattr(p, "product_id", None) or p.get("product_id", "")
                if not symbol or "-" not in symbol:
                    continue

                # Parse base/quote from API fields, fallback to symbol split
                base = getattr(p, "base_currency_id", None) or p.get("base_currency_id", "")
                quote = getattr(p, "quote_currency_id", None) or p.get("quote_currency_id", "")
                if not base or not quote:
                    parts = symbol.rsplit("-", 1)
                    if len(parts) != 2:
                        continue
                    base, quote = parts[0], parts[1]

                if _should_exclude(base, quote):
                    continue
                if getattr(p, "trading_disabled", False):
                    continue
                if getattr(p, "is_disabled", False):
                    continue
                status = getattr(p, "status", "online") or "online"
                if status not in ("online", ""):
                    continue

                min_size = float(getattr(p, "base_min_size", 0.01) or 0.01)
                quote_currencies_seen.add(quote)

                meta = PairMetadata(
                    symbol         = symbol,
                    base_currency  = base,
                    quote_currency = quote,
                    min_order_size = min_size,
                    is_high_risk   = base in _HIGH_RISK_BASES,
                )
                pairs.append(meta)
            except Exception:
                continue

        log.info(f"Found {len(pairs)} tradeable spot pairs on Coinbase "
                 f"({len(quote_currencies_seen)} quote currencies: "
                 f"{', '.join(sorted(quote_currencies_seen))})")
        return pairs

    def get_all_usd_pairs(self) -> list[PairMetadata]:
        """DEPRECATED: Use get_all_pairs(). Kept for backward compatibility."""
        return [p for p in self.get_all_pairs() if p.quote_currency == "USD"]

    def enrich_with_ticker_data(self, pairs: list[PairMetadata]) -> list[PairMetadata]:
        """Fetch current price, volume, and spread for each pair."""
        log.info(f"Fetching ticker data for {len(pairs)} pairs...")
        enriched = []
        failed = 0

        for i, pair in enumerate(pairs):
            try:
                ticker = self._client.get_best_bid_ask(product_ids=[pair.symbol])
                pricebooks = getattr(ticker, "pricebooks", None) or ticker.get("pricebooks", [])
                if pricebooks:
                    pb = pricebooks[0]
                    bids = getattr(pb, "bids", None) or pb.get("bids", [])
                    asks = getattr(pb, "asks", None) or pb.get("asks", [])
                    bid = float(getattr(bids[0], "price", 0) if bids else 0)
                    ask = float(getattr(asks[0], "price", 0) if asks else 0)
                    mid = (bid + ask) / 2 if (bid and ask) else 0.0
                    pair.bid = bid
                    pair.ask = ask
                    pair.price = mid
                    pair.spread_bps = ((ask - bid) / mid * 10000) if mid > 0 else 999

                stats = self._client.get_product(pair.symbol)
                if hasattr(stats, "price"):
                    pair.price = float(stats.price or pair.price)
                elif isinstance(stats, dict):
                    pair.price = float(stats.get("price", pair.price) or pair.price)

                vol_24h = getattr(stats, "volume_24h", None) or (stats.get("volume_24h") if isinstance(stats, dict) else None)
                if vol_24h:
                    # Normalize volume to USD-equivalent using FX rate
                    usd_rate = fx_cache.get_usd_rate(pair.quote_currency)
                    pair.volume_24h_usd = float(vol_24h) * pair.price * usd_rate

                pct_change = getattr(stats, "price_percentage_change_24h", None) or \
                             (stats.get("price_percentage_change_24h") if isinstance(stats, dict) else None)
                if pct_change:
                    pair.price_change_24h = float(pct_change)

                enriched.append(pair)

                # Rate limit: batch of 10 then pause
                if i % 10 == 9:
                    time.sleep(1.0)
                    log.debug(f"  Enriched {i+1}/{len(pairs)} pairs")

            except Exception as e:
                failed += 1
                log.debug(f"  Ticker fetch failed for {pair.symbol}: {e}")

        log.info(f"Enriched {len(enriched)} pairs ({failed} failed)")
        return enriched

    def get_tradeable_candidates(self,
                                 min_volume_usd: float = None,
                                 max_spread_bps: float = None,
                                 include_high_risk: bool = False) -> list[PairMetadata]:
        """Full pipeline: discover -> enrich -> filter -> sort by volume."""
        min_vol = min_volume_usd or self.VOLUME_FLOOR_USD
        max_spr = max_spread_bps or self.MAX_SPREAD_BPS

        raw = self.get_all_pairs()
        enriched = self.enrich_with_ticker_data(raw)

        filtered = []
        rejected = {"low_volume": 0, "wide_spread": 0, "low_price": 0,
                     "high_risk_excluded": 0, "no_price": 0}

        for p in enriched:
            if p.price <= self.MIN_PRICE_USD:
                rejected["no_price"] += 1
                continue
            if p.volume_24h_usd < min_vol:
                rejected["low_volume"] += 1
                continue
            if p.spread_bps > max_spr:
                rejected["wide_spread"] += 1
                continue
            if p.is_high_risk and not include_high_risk:
                rejected["high_risk_excluded"] += 1
                continue
            filtered.append(p)

        filtered.sort(key=lambda x: x.volume_24h_usd, reverse=True)

        quote_counts = {}
        for p in filtered:
            quote_counts[p.quote_currency] = quote_counts.get(p.quote_currency, 0) + 1

        log.info(
            f"Tradeable universe: {len(filtered)} pairs  "
            f"(by quote: {quote_counts})  "
            f"(rejected: {rejected})"
        )
        return filtered
