# connectors/prediction_markets/ — Universal prediction market adapter layer
#
# Provides a common interface for all prediction market platforms.
# Brain agents use the base adapter interface — never platform-specific code.

from connectors.prediction_markets.base_adapter import PredictionMarketAdapter
from connectors.prediction_markets.betfair_adapter import BetfairAdapter
from connectors.prediction_markets.opinion_adapter import OpinionTradeAdapter
from connectors.prediction_markets.polymarket_adapter import PolymarketAdapter
from connectors.prediction_markets.signal_feeds import (
    MetaculusSignalFeed,
    ManifoldSignalFeed,
    FinFeedAggregator,
)
from connectors.prediction_markets.market_aggregator import PredictionMarketAggregator

__all__ = [
    "PredictionMarketAdapter",
    "BetfairAdapter",
    "OpinionTradeAdapter",
    "PolymarketAdapter",
    "MetaculusSignalFeed",
    "ManifoldSignalFeed",
    "FinFeedAggregator",
    "PredictionMarketAggregator",
]
