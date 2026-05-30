"""
brain/probability_engine/weather_edge.py — NOAA weather edge for Polymarket.

Compares NOAA weather forecasts to Polymarket weather market prices.
Only active when Polymarket adapter is connected.

This is a CONDITIONAL strategy — it gracefully disables itself if
Polymarket is not accessible (UK restriction).

V2 module — part of the Probability Engine.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Optional

from brain.probability_engine.odds_converter import OddsConverter

log = logging.getLogger("weather_edge")

# ── Configuration ─────────────────────────────────────────────────────
MIN_EDGE_THRESHOLD = 0.15       # 15 percentage points minimum edge
POLYMARKET_FEE = 0.02           # 2% winner fee
SCAN_INTERVAL_MINUTES = 15      # Aligned with NOAA update cycle
MAX_POSITION_USD = 200.0        # Conservative sizing

# Cities to scan (must match NOAA client cities)
SCAN_CITIES = [
    "nyc", "chicago", "seattle", "atlanta", "dallas",
    "miami", "los angeles", "denver", "phoenix", "minneapolis",
]

# Keywords for matching Polymarket weather markets
WEATHER_KEYWORDS = {
    "temperature", "degrees", "weather", "forecast", "heat",
    "cold", "snow", "rain", "storm", "hurricane", "tornado",
    "high", "low", "celsius", "fahrenheit",
}

# City name variants for market matching
CITY_ALIASES: dict[str, list[str]] = {
    "nyc": ["new york", "nyc", "manhattan"],
    "chicago": ["chicago"],
    "seattle": ["seattle"],
    "atlanta": ["atlanta"],
    "dallas": ["dallas", "dfw"],
    "miami": ["miami"],
    "los angeles": ["los angeles", "la", "l.a."],
    "denver": ["denver"],
    "phoenix": ["phoenix"],
    "minneapolis": ["minneapolis", "twin cities"],
}


class WeatherEdge:
    """Detect pricing edges in Polymarket weather markets using NOAA data.

    Only activates when both NOAA client and Polymarket adapter are available.
    If Polymarket is not accessible, all methods return empty results.

    Usage:
        from connectors.noaa.client import NOAAClient
        from connectors.prediction_markets.polymarket_adapter import PolymarketAdapter

        edge = WeatherEdge(noaa_client=NOAAClient(), polymarket=PolymarketAdapter())
        opportunities = await edge.scan_all_cities()
    """

    def __init__(self, noaa_client=None, polymarket=None):
        """
        Args:
            noaa_client: NOAAClient instance.
            polymarket: PolymarketAdapter instance (or any adapter with get_markets/search_markets).
        """
        self._noaa = noaa_client
        self._polymarket = polymarket
        self._scan_count = 0

    def is_active(self) -> bool:
        """Check if both NOAA and Polymarket are available."""
        if self._noaa is None or self._polymarket is None:
            return False
        return True

    async def scan_all_cities(self) -> list[dict]:
        """Scan all cities for weather market edges.

        Returns:
            List of opportunity dicts matching the arbitrage schema.
            Empty if Polymarket not connected.
        """
        if not self.is_active():
            log.info("Weather edge disabled — Polymarket not connected")
            return []

        self._scan_count += 1
        log.info(f"Weather edge scan #{self._scan_count} starting across {len(SCAN_CITIES)} cities")

        # Fetch all Polymarket weather markets
        weather_markets = await self._find_weather_markets()
        if not weather_markets:
            log.info("No weather markets found on Polymarket")
            return []

        opportunities = []

        for city in SCAN_CITIES:
            try:
                city_opps = await self._scan_city(city, weather_markets)
                opportunities.extend(city_opps)
            except Exception as e:
                log.debug(f"Weather scan failed for {city}: {e}")

        log.info(f"Weather scan #{self._scan_count}: {len(opportunities)} opportunities found")
        return opportunities

    async def scan_city(self, city: str) -> list[dict]:
        """Scan a single city for weather edges.

        Args:
            city: City name matching NOAA client cities.

        Returns:
            List of opportunity dicts.
        """
        if not self.is_active():
            return []

        weather_markets = await self._find_weather_markets()
        return await self._scan_city(city, weather_markets)

    async def _find_weather_markets(self) -> list:
        """Find weather-related markets on Polymarket."""
        try:
            # Search for weather markets
            markets = await self._polymarket.search_markets("weather temperature")
            if not markets:
                markets = await self._polymarket.get_markets(category="weather", limit=100)
            return markets
        except Exception as e:
            log.debug(f"Failed to fetch weather markets: {e}")
            return []

    async def _scan_city(self, city: str, weather_markets: list) -> list[dict]:
        """Compare NOAA forecast to Polymarket prices for one city."""
        # Get NOAA forecast
        forecast = await self._noaa.get_forecast(city)
        if not forecast or not forecast.get("periods"):
            return []

        hourly = await self._noaa.get_hourly_forecast(city)

        # Find matching markets for this city
        city_markets = self._match_city_markets(city, weather_markets)
        if not city_markets:
            return []

        opportunities = []
        for market in city_markets:
            opp = self._evaluate_market(city, market, forecast, hourly)
            if opp:
                opportunities.append(opp)

        return opportunities

    def _match_city_markets(self, city: str, markets: list) -> list:
        """Find markets that mention this city."""
        aliases = CITY_ALIASES.get(city.lower(), [city.lower()])
        matched = []

        for market in markets:
            title = ""
            if hasattr(market, "title"):
                title = market.title.lower()
            elif isinstance(market, dict):
                title = market.get("title", market.get("question", "")).lower()

            # Check if title mentions this city
            if any(alias in title for alias in aliases):
                # Also check it's actually a weather market
                if any(kw in title for kw in WEATHER_KEYWORDS):
                    matched.append(market)

        return matched

    def _evaluate_market(
        self,
        city: str,
        market,
        forecast: dict,
        hourly: list[dict],
    ) -> Optional[dict]:
        """Evaluate a single weather market against NOAA forecast.

        Parses the market title to extract the temperature threshold and date,
        then compares to NOAA forecast data.
        """
        # Extract market info
        if hasattr(market, "title"):
            title = market.title
            market_id = market.market_id
            yes_price = market.yes_price
            platform = market.platform
        elif isinstance(market, dict):
            title = market.get("title", market.get("question", ""))
            market_id = market.get("market_id", market.get("id", ""))
            yes_price = market.get("yes_price", market.get("price", 0.5))
            platform = market.get("platform", "POLYMARKET")
        else:
            return None

        # Parse threshold from title (e.g. "Will NYC be above 90°F on March 28?")
        threshold_info = _parse_temperature_threshold(title)
        if not threshold_info:
            return None

        threshold_temp = threshold_info["threshold"]
        threshold_dir = threshold_info["direction"]  # "above" or "below"
        target_date = threshold_info.get("date")

        # Get NOAA estimate
        noaa_estimate = self._estimate_probability_from_forecast(
            forecast, hourly, threshold_temp, threshold_dir, target_date,
        )
        if noaa_estimate is None:
            return None

        noaa_prob = noaa_estimate["probability"]
        horizon_days = noaa_estimate.get("horizon_days", 3)

        # Get confidence multiplier for this horizon
        confidence_info = self._noaa.get_forecast_confidence(
            city, target_date or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        )
        conf_multiplier = confidence_info.get("confidence_multiplier", 0.5)

        # Calculate edge
        edge = noaa_prob - yes_price  # Positive = market underpriced YES
        abs_edge = abs(edge)

        if abs_edge < MIN_EDGE_THRESHOLD:
            return None

        # Deduct fees
        net_edge = abs_edge - POLYMARKET_FEE
        if net_edge <= 0:
            return None

        # Scale by forecast confidence
        adjusted_edge = net_edge * conf_multiplier

        # Determine direction
        if edge > 0:
            side = "BUY_YES"
            reasoning_dir = "underpriced"
        else:
            side = "BUY_NO"
            reasoning_dir = "overpriced"

        # Size by confidence
        max_size = MAX_POSITION_USD * conf_multiplier

        return {
            "arb_type": "WEATHER_EDGE",
            "arb_id": f"weather_{city}_{market_id}",
            "confidence": round(min(0.85, 0.50 + adjusted_edge) * conf_multiplier, 3),
            "platforms_involved": [platform],
            "markets_involved": [
                {
                    "platform": platform,
                    "market_id": market_id,
                    "description": title,
                    "side": side,
                    "price": yes_price,
                    "implied_probability": yes_price,
                    "platform_fee_rate": POLYMARKET_FEE,
                },
                {
                    "platform": "NOAA",
                    "market_id": f"noaa_forecast_{city}",
                    "description": f"NOAA forecast for {city}",
                    "side": "REFERENCE",
                    "price": noaa_prob,
                    "implied_probability": noaa_prob,
                    "platform_fee_rate": 0.0,
                },
            ],
            "expected_profit_per_dollar": round(adjusted_edge, 4),
            "max_size_usd": round(max_size, 2),
            "urgency": "MEDIUM" if horizon_days <= 2 else "LOW",
            "reasoning": (
                f"NOAA forecasts {city} {threshold_dir} {threshold_temp}°F "
                f"with probability ~{noaa_prob:.0%} ({horizon_days}-day horizon, "
                f"confidence {conf_multiplier:.0%}). "
                f"Polymarket prices at {yes_price:.0%}. "
                f"Market appears {reasoning_dir} by {abs_edge:.0%}."
            ),
            "execution_strategy": "SINGLE_PLATFORM",
            "detected_at": datetime.now(timezone.utc).isoformat(),
        }

    def _estimate_probability_from_forecast(
        self,
        forecast: dict,
        hourly: list[dict],
        threshold: float,
        direction: str,
        target_date: Optional[str],
    ) -> Optional[dict]:
        """Estimate probability of temperature being above/below threshold.

        Uses hourly forecast data when available, falls back to daily high/low.
        """
        if not forecast.get("periods"):
            return None

        # Try hourly data first (more precise)
        if hourly and target_date:
            temps = []
            for h in hourly:
                if target_date in h.get("start", ""):
                    temps.append(h["temperature"])

            if temps:
                if direction == "above":
                    max_temp = max(temps)
                    # Rough probability: how many hours are above threshold
                    above_count = sum(1 for t in temps if t >= threshold)
                    prob = above_count / len(temps)
                else:
                    min_temp = min(temps)
                    below_count = sum(1 for t in temps if t <= threshold)
                    prob = below_count / len(temps)

                return {
                    "probability": max(0.05, min(0.95, prob)),
                    "source": "hourly",
                    "horizon_days": 1,
                }

        # Fall back to daily forecast periods
        for period in forecast["periods"]:
            temp = period.get("temperature", 0)
            if period.get("is_daytime", True):
                if direction == "above":
                    # Compare high to threshold
                    diff = temp - threshold
                    # Rough probability based on how far from threshold
                    if diff > 10:
                        prob = 0.95
                    elif diff > 5:
                        prob = 0.80
                    elif diff > 0:
                        prob = 0.60
                    elif diff > -5:
                        prob = 0.35
                    elif diff > -10:
                        prob = 0.15
                    else:
                        prob = 0.05
                else:
                    diff = threshold - temp
                    if diff > 10:
                        prob = 0.95
                    elif diff > 5:
                        prob = 0.80
                    elif diff > 0:
                        prob = 0.60
                    elif diff > -5:
                        prob = 0.35
                    elif diff > -10:
                        prob = 0.15
                    else:
                        prob = 0.05

                return {
                    "probability": prob,
                    "source": "daily",
                    "horizon_days": 2,
                }

        return None

    @property
    def scan_count(self) -> int:
        return self._scan_count


def _parse_temperature_threshold(title: str) -> Optional[dict]:
    """Extract temperature threshold from a market title.

    Handles patterns like:
    - "Will NYC be above 90°F on March 28?"
    - "Chicago temperature below 32°F"
    - "Will it be over 100 degrees in Phoenix?"
    """
    title_lower = title.lower()

    # Determine direction
    if any(w in title_lower for w in ["above", "over", "exceed", "higher than", "more than"]):
        direction = "above"
    elif any(w in title_lower for w in ["below", "under", "lower than", "less than"]):
        direction = "below"
    else:
        return None

    # Extract temperature (look for number near °F, degrees, etc.)
    patterns = [
        r'(\d+)\s*°?\s*[fF]',          # 90°F, 90 F, 90f
        r'(\d+)\s*degrees',              # 90 degrees
        r'(?:above|over|below|under|exceed)\s+(\d+)',  # above 90
    ]
    temp = None
    for pattern in patterns:
        match = re.search(pattern, title_lower)
        if match:
            temp = float(match.group(1))
            break

    if temp is None:
        return None

    # Try to extract date
    date_str = None
    month_map = {
        "jan": "01", "feb": "02", "mar": "03", "apr": "04",
        "may": "05", "jun": "06", "jul": "07", "aug": "08",
        "sep": "09", "oct": "10", "nov": "11", "dec": "12",
    }
    for month_abbr, month_num in month_map.items():
        match = re.search(rf'{month_abbr}\w*\s+(\d{{1,2}})', title_lower)
        if match:
            day = int(match.group(1))
            year = datetime.now().year
            date_str = f"{year}-{month_num}-{day:02d}"
            break

    return {
        "threshold": temp,
        "direction": direction,
        "date": date_str,
    }
