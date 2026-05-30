"""
connectors/noaa/client.py — NOAA weather data client.

Fetches forecast data from the public NOAA Weather API (api.weather.gov).
No API key required. Used by the weather edge strategy to compare
NOAA forecasts against Polymarket weather market prices.

V2 module — feeds into brain/probability_engine/weather_edge.py.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Optional

import aiohttp

log = logging.getLogger("noaa_client")

# ── City → lat/lon mapping for NOAA grid lookups ─────────────────────
CITY_COORDINATES: dict[str, tuple[float, float]] = {
    "nyc":          (40.7128, -74.0060),
    "new york":     (40.7128, -74.0060),
    "chicago":      (41.8781, -87.6298),
    "seattle":      (47.6062, -122.3321),
    "atlanta":      (33.7490, -84.3880),
    "dallas":       (32.7767, -96.7970),
    "miami":        (25.7617, -80.1918),
    "los angeles":  (34.0522, -118.2437),
    "denver":       (39.7392, -104.9903),
    "phoenix":      (33.4484, -112.0740),
    "minneapolis":  (44.9778, -93.2650),
}

# ── Forecast confidence by horizon ───────────────────────────────────
HORIZON_CONFIDENCE: dict[int, float] = {
    0: 1.00,   # Same-day: ~90-95% accurate
    1: 1.00,   # 1-day out: ~85-90%
    2: 0.90,   # 2-day out: ~75-80%
    3: 0.75,   # 3-day out: ~65-70%
    4: 0.50,   # 4-day out: ~55-60%
    5: 0.50,
    6: 0.50,
    7: 0.40,   # 7-day out: ~50%
}

# ── Cache settings ────────────────────────────────────────────────────
CACHE_TTL_SECONDS = 900  # 15 minutes

NOAA_BASE_URL = "https://api.weather.gov"
NOAA_USER_AGENT = "TradingAutomation/2.0 (weather-edge)"
MAX_RETRIES = 3
RETRY_BASE_DELAY = 1.0  # seconds


class NOAAClient:
    """Async client for NOAA Weather API.

    Fetches hourly and multi-day forecasts for US cities.
    No API key required — public API with rate limiting.

    Usage:
        client = NOAAClient()
        forecast = await client.get_forecast("chicago")
        hourly = await client.get_hourly_forecast("nyc")
        confidence = client.get_forecast_confidence("miami", "2026-03-28")
    """

    def __init__(self, session: Optional[aiohttp.ClientSession] = None):
        self._external_session = session is not None
        self._session = session
        self._grid_cache: dict[str, dict] = {}    # city → {office, gridX, gridY}
        self._forecast_cache: dict[str, tuple[float, dict]] = {}  # key → (timestamp, data)
        self._hourly_cache: dict[str, tuple[float, list]] = {}

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={"User-Agent": NOAA_USER_AGENT, "Accept": "application/geo+json"},
            )
        return self._session

    async def close(self) -> None:
        if self._session and not self._external_session:
            await self._session.close()

    async def _request(self, url: str) -> dict:
        """Make GET request with retry and exponential backoff."""
        session = await self._get_session()
        last_error = None

        for attempt in range(MAX_RETRIES):
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    if resp.status == 429 or resp.status >= 500:
                        delay = RETRY_BASE_DELAY * (2 ** attempt)
                        log.warning(f"NOAA API {resp.status}, retry in {delay:.1f}s")
                        await _async_sleep(delay)
                        continue
                    log.warning(f"NOAA API returned {resp.status} for {url}")
                    return {}
            except (aiohttp.ClientError, TimeoutError) as e:
                last_error = e
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                log.warning(f"NOAA request failed: {e}, retry in {delay:.1f}s")
                await _async_sleep(delay)

        log.error(f"NOAA API failed after {MAX_RETRIES} retries: {last_error}")
        return {}

    def _resolve_city(self, city: str) -> tuple[float, float]:
        """Resolve city name to (lat, lon) coordinates."""
        key = city.lower().strip()
        coords = CITY_COORDINATES.get(key)
        if coords:
            return coords
        # Try partial match
        for name, c in CITY_COORDINATES.items():
            if key in name or name in key:
                return c
        raise ValueError(f"Unknown city: {city!r}. Supported: {list(CITY_COORDINATES.keys())}")

    async def _get_grid_point(self, city: str) -> dict:
        """Look up NOAA grid point for a city (cached)."""
        key = city.lower().strip()
        if key in self._grid_cache:
            return self._grid_cache[key]

        lat, lon = self._resolve_city(city)
        url = f"{NOAA_BASE_URL}/points/{lat},{lon}"
        data = await self._request(url)

        props = data.get("properties", {})
        if not props.get("gridId"):
            log.warning(f"No grid data for {city} ({lat},{lon})")
            return {}

        grid_info = {
            "office": props["gridId"],
            "gridX": props["gridX"],
            "gridY": props["gridY"],
            "city": props.get("relativeLocation", {}).get("properties", {}).get("city", city),
            "state": props.get("relativeLocation", {}).get("properties", {}).get("state", ""),
        }
        self._grid_cache[key] = grid_info
        return grid_info

    async def get_forecast(self, city: str) -> dict:
        """Get multi-day forecast for a city.

        Returns temperature highs/lows, conditions, and wind for each
        of the next 7 forecast periods (typically 14 periods = 7 days
        split into day/night).

        Args:
            city: City name (e.g. "chicago", "nyc", "miami").

        Returns:
            Dict with keys: city, state, generated_at, periods.
            Each period: {name, start, end, temperature, unit,
            wind_speed, wind_direction, short_forecast, detailed_forecast,
            is_daytime}.
            Returns empty dict on failure.
        """
        cache_key = f"forecast_{city.lower()}"
        cached = self._forecast_cache.get(cache_key)
        if cached:
            ts, data = cached
            if time.monotonic() - ts < CACHE_TTL_SECONDS:
                return data

        grid = await self._get_grid_point(city)
        if not grid:
            return {}

        url = (f"{NOAA_BASE_URL}/gridpoints/{grid['office']}/"
               f"{grid['gridX']},{grid['gridY']}/forecast")
        raw = await self._request(url)

        periods_raw = raw.get("properties", {}).get("periods", [])
        if not periods_raw:
            return {}

        periods = []
        for p in periods_raw:
            periods.append({
                "name": p.get("name", ""),
                "start": p.get("startTime", ""),
                "end": p.get("endTime", ""),
                "temperature": p.get("temperature", 0),
                "unit": p.get("temperatureUnit", "F"),
                "wind_speed": p.get("windSpeed", ""),
                "wind_direction": p.get("windDirection", ""),
                "short_forecast": p.get("shortForecast", ""),
                "detailed_forecast": p.get("detailedForecast", ""),
                "is_daytime": p.get("isDaytime", True),
            })

        result = {
            "city": grid.get("city", city),
            "state": grid.get("state", ""),
            "generated_at": raw.get("properties", {}).get("generatedAt", ""),
            "periods": periods,
        }
        self._forecast_cache[cache_key] = (time.monotonic(), result)
        return result

    async def get_hourly_forecast(self, city: str) -> list[dict]:
        """Get hourly temperature forecast for next ~156 hours.

        Args:
            city: City name.

        Returns:
            List of hourly forecasts: [{start, temperature, unit,
            wind_speed, wind_direction, short_forecast, humidity,
            is_daytime}]. Empty list on failure.
        """
        cache_key = f"hourly_{city.lower()}"
        cached = self._hourly_cache.get(cache_key)
        if cached:
            ts, data = cached
            if time.monotonic() - ts < CACHE_TTL_SECONDS:
                return data

        grid = await self._get_grid_point(city)
        if not grid:
            return []

        url = (f"{NOAA_BASE_URL}/gridpoints/{grid['office']}/"
               f"{grid['gridX']},{grid['gridY']}/forecast/hourly")
        raw = await self._request(url)

        periods_raw = raw.get("properties", {}).get("periods", [])
        result = []
        for p in periods_raw:
            result.append({
                "start": p.get("startTime", ""),
                "temperature": p.get("temperature", 0),
                "unit": p.get("temperatureUnit", "F"),
                "wind_speed": p.get("windSpeed", ""),
                "wind_direction": p.get("windDirection", ""),
                "short_forecast": p.get("shortForecast", ""),
                "humidity": p.get("relativeHumidity", {}).get("value", None),
                "is_daytime": p.get("isDaytime", True),
            })

        self._hourly_cache[cache_key] = (time.monotonic(), result)
        return result

    def get_forecast_confidence(self, city: str, date_str: str) -> dict:
        """Get forecast confidence multiplier for a specific date.

        NOAA forecast accuracy degrades with horizon:
          0-1 days: ~85-90% → multiplier 1.0
          2 days: ~75-80% → multiplier 0.9
          3 days: ~65-70% → multiplier 0.75
          4+ days: ~55-60% → multiplier 0.5

        Args:
            city: City name.
            date_str: Target date as YYYY-MM-DD string.

        Returns:
            Dict: {horizon_days, confidence_multiplier, accuracy_estimate}.
        """
        try:
            target = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            return {"horizon_days": -1, "confidence_multiplier": 0.0, "accuracy_estimate": "unknown"}

        now = datetime.now(timezone.utc)
        delta = (target - now).days
        horizon_days = max(0, delta)

        multiplier = HORIZON_CONFIDENCE.get(
            horizon_days,
            0.40 if horizon_days > 7 else 0.50,
        )

        if horizon_days <= 1:
            accuracy = "85-90%"
        elif horizon_days <= 2:
            accuracy = "75-80%"
        elif horizon_days <= 3:
            accuracy = "65-70%"
        elif horizon_days <= 5:
            accuracy = "55-60%"
        else:
            accuracy = "50% or lower"

        return {
            "city": city,
            "target_date": date_str,
            "horizon_days": horizon_days,
            "confidence_multiplier": multiplier,
            "accuracy_estimate": accuracy,
        }

    def clear_cache(self) -> None:
        """Clear all cached data."""
        self._grid_cache.clear()
        self._forecast_cache.clear()
        self._hourly_cache.clear()

    async def health_check(self) -> bool:
        """Check if NOAA API is reachable."""
        try:
            data = await self._request(f"{NOAA_BASE_URL}/points/40.7128,-74.006")
            return bool(data.get("properties", {}).get("gridId"))
        except Exception:
            return False


async def _async_sleep(seconds: float) -> None:
    """Async sleep wrapper for testability."""
    import asyncio
    await asyncio.sleep(seconds)
