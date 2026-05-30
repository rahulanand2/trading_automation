"""
connectors/fmp/ — Financial Modeling Prep API connector.

Provides access to economic calendar, earnings data, stock quotes,
financials, institutional holders, and historical prices.
Free tier: 250 requests/day.
"""
from connectors.fmp.client import FMPClient

__all__ = ["FMPClient"]
