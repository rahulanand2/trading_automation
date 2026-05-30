"""
brain/information_edge/ — Alternative data ingestion and alpha signal extraction.

Provides Claude-powered analysis for probability estimation, news-driven
trading signals, regime detection, and behavioral bias identification.

V2 module — part of the AlphaMachine Information Edge layer.
"""
from brain.information_edge.intelligence import InformationEdge
from brain.information_edge.news_pipeline import NewsPipeline
from brain.information_edge.regime_detector import (
    RegimeDetector,
    RegimeClassification,
    MarketInputs,
)

__all__ = [
    "InformationEdge",
    "NewsPipeline",
    "RegimeDetector",
    "RegimeClassification",
    "MarketInputs",
]
