"""
connectors/noaa/ — NOAA weather data connector (commodity weather edge).

Provides async access to NOAA Weather API forecasts for US cities.
Used by brain/probability_engine/weather_edge.py.
"""
from connectors.noaa.client import NOAAClient, CITY_COORDINATES, HORIZON_CONFIDENCE

__all__ = [
    "NOAAClient",
    "CITY_COORDINATES",
    "HORIZON_CONFIDENCE",
]
