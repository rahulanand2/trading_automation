"""
brain/probability_engine/ — Signal aggregation, probability estimation, edge calculation.

Exports the logical arbitrage scanner and odds conversion utilities.
V2 module — part of the AlphaMachine Probability Engine.
"""
from brain.probability_engine.odds_converter import OddsConverter
from brain.probability_engine.logical_arbitrage import (
    LogicalArbitrageScanner,
    detect_subset_violations,
    detect_exhaustive_violations,
    detect_temporal_violations,
    detect_cross_platform_arbitrage,
    detect_correlation_violations,
    detect_signal_feed_divergence,
    group_markets_by_topic,
    PLATFORM_FEES,
    MIN_EDGE_AFTER_FEES,
)

__all__ = [
    "OddsConverter",
    "LogicalArbitrageScanner",
    "detect_subset_violations",
    "detect_exhaustive_violations",
    "detect_temporal_violations",
    "detect_cross_platform_arbitrage",
    "detect_correlation_violations",
    "detect_signal_feed_divergence",
    "group_markets_by_topic",
    "PLATFORM_FEES",
    "MIN_EDGE_AFTER_FEES",
]
