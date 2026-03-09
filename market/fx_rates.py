"""
FX rate cache for normalizing non-USD volumes to USD-equivalent.
Single API call fetches ALL rates. Refreshed every 30 minutes.
Thread-safe. Falls back to hardcoded rates on API failure.
"""
from __future__ import annotations

import logging
import threading
import time

import requests

log = logging.getLogger("fx_rates")

# Fallback rates (approximate — only used if Coinbase API is down)
_FALLBACK_RATES: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "USDT": 1.0,
    "USDC": 1.0,
    "BTC": 60000.0,
    "ETH": 2000.0,
    "SOL": 80.0,
}


class FXRateCache:
    """Thread-safe FX rate cache. Rates are X → USD."""

    REFRESH_INTERVAL_S = 1800  # 30 minutes

    def __init__(self):
        self._rates: dict[str, float] = {}
        self._lock = threading.Lock()
        self._last_fetch = 0.0

    def get_usd_rate(self, currency: str) -> float:
        """Return how many USD one unit of `currency` is worth."""
        if currency == "USD":
            return 1.0

        with self._lock:
            if time.time() - self._last_fetch > self.REFRESH_INTERVAL_S:
                self._refresh()
            rate = self._rates.get(currency)

        if rate is not None:
            return rate
        return _FALLBACK_RATES.get(currency, 1.0)

    def _refresh(self):
        """Fetch exchange rates from Coinbase public endpoint (no auth)."""
        try:
            r = requests.get(
                "https://api.coinbase.com/v2/exchange-rates?currency=USD",
                timeout=5,
            )
            data = r.json()["data"]["rates"]
            # API gives USD→X rates. We invert to get X→USD.
            for currency, rate_str in data.items():
                rate = float(rate_str)
                if rate > 0:
                    self._rates[currency] = 1.0 / rate
            self._last_fetch = time.time()
            log.info(f"FX rates refreshed: {len(self._rates)} currencies")
        except Exception as e:
            log.warning(f"FX rate refresh failed: {e} — using cached/fallback rates")
            if not self._rates:
                self._rates = dict(_FALLBACK_RATES)
                self._last_fetch = time.time()


# Module-level singleton
fx_cache = FXRateCache()
