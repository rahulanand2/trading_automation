"""
tests/test_information_edge.py — Tests for the Information Edge layer.

Tests probability estimation (mocked Claude API), news pipeline
deduplication, regime detection output format, and behavioral bias detection.
"""
from __future__ import annotations

import asyncio
import json
import os
import pytest
import sqlite3
import tempfile
from unittest.mock import MagicMock, patch

from brain.information_edge.intelligence import InformationEdge, _safe_parse_json
from brain.information_edge.news_pipeline import (
    NewsPipeline,
    _extract_rss_items,
    _extract_tag,
    _extract_search_keywords,
)
from brain.information_edge.regime_detector import (
    RegimeDetector,
    RegimeClassification,
    MarketInputs,
    VIX_LOW,
    VIX_HIGH,
    VIX_CRISIS,
)
from brain.information_edge.prompts import (
    INFORMATION_EDGE_SYSTEM_PROMPT,
    REGIME_DETECTION_PROMPT,
    BEHAVIORAL_BIAS_PROMPT,
    NEWS_ANALYSIS_PROMPT,
)


def run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ═══════════════════════════════════════════════════════════════════════
# TEST: Prompts
# ═══════════════════════════════════════════════════════════════════════

class TestPrompts:
    """Test that prompts are well-structured."""

    def test_system_prompt_exists(self):
        assert len(INFORMATION_EDGE_SYSTEM_PROMPT) > 100
        assert "probability" in INFORMATION_EDGE_SYSTEM_PROMPT.lower()
        assert "JSON" in INFORMATION_EDGE_SYSTEM_PROMPT

    def test_regime_prompt_exists(self):
        assert len(REGIME_DETECTION_PROMPT) > 100
        assert "RISK_ON" in REGIME_DETECTION_PROMPT
        assert "CRISIS" in REGIME_DETECTION_PROMPT

    def test_bias_prompt_exists(self):
        assert len(BEHAVIORAL_BIAS_PROMPT) > 100
        assert "ANCHORING" in BEHAVIORAL_BIAS_PROMPT

    def test_news_prompt_exists(self):
        assert len(NEWS_ANALYSIS_PROMPT) > 100
        assert "first_order" in NEWS_ANALYSIS_PROMPT.lower()


# ═══════════════════════════════════════════════════════════════════════
# TEST: Probability Estimation (mocked Claude API)
# ═══════════════════════════════════════════════════════════════════════

class TestProbabilityEstimation:
    """Test InformationEdge.estimate_event_probability with mocked Claude."""

    def test_probability_estimation(self):
        """Mock Claude returns valid probability estimate."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock()]
        mock_response.content[0].text = json.dumps({
            "estimated_probability": 0.65,
            "confidence_in_estimate": 0.75,
            "evidence_for": ["Strong economic data"],
            "evidence_against": ["Political uncertainty"],
            "key_uncertainties": ["Election outcome"],
            "edge_vs_market": 0.15,
            "recommended_direction": "BUY_YES",
            "reasoning_summary": "Economy strong but political risk",
        })

        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_response

        edge = InformationEdge()
        edge._client = mock_client

        result = run(edge.estimate_event_probability(
            event={"description": "BoE cuts rates June 2026"},
            context={"market_prices": {"betfair": 0.50}, "news": ["Inflation falls"]},
        ))

        assert result["estimated_probability"] == 0.65
        assert result["confidence_in_estimate"] == 0.75
        assert result["recommended_direction"] == "BUY_YES"
        assert len(result["evidence_for"]) > 0

    def test_estimation_handles_error(self):
        """Returns error dict when Claude API fails."""
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = RuntimeError("API down")

        edge = InformationEdge()
        edge._client = mock_client

        result = run(edge.estimate_event_probability(
            event={"description": "test"},
            context={},
        ))
        assert "error" in result

    def test_estimation_handles_invalid_json(self):
        """Handles non-JSON Claude response."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock()]
        mock_response.content[0].text = "This is not JSON"

        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_response

        edge = InformationEdge()
        edge._client = mock_client

        result = run(edge.estimate_event_probability(
            event={"description": "test"},
            context={},
        ))
        assert "error" in result or "raw_response" in result


class TestSafeParseJson:
    """Test JSON parsing helper."""

    def test_plain_json(self):
        result = _safe_parse_json('{"key": "value"}')
        assert result["key"] == "value"

    def test_markdown_fenced_json(self):
        result = _safe_parse_json('```json\n{"key": "value"}\n```')
        assert result["key"] == "value"

    def test_invalid_json(self):
        result = _safe_parse_json("not json at all")
        assert "error" in result


class TestBehavioralBiasDetection:
    """Test bias detection with mocked Claude."""

    def test_bias_detection(self):
        mock_response = MagicMock()
        mock_response.content = [MagicMock()]
        mock_response.content[0].text = json.dumps({
            "primary_bias": "ANCHORING",
            "confidence": 0.65,
            "evidence": ["Price stuck at historical level"],
            "implied_edge_pct": 8.5,
            "counter_argument": "Could be fair value",
            "actionable": True,
        })

        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_response

        edge = InformationEdge()
        edge._client = mock_client

        result = run(edge.detect_behavioral_bias({"symbol": "BTC", "current_price": 50000}))
        assert result["primary_bias"] == "ANCHORING"
        assert result["actionable"] is True


# ═══════════════════════════════════════════════════════════════════════
# TEST: News Pipeline
# ═══════════════════════════════════════════════════════════════════════

class TestNewsPipelineDeduplication:
    """Test news pipeline deduplication and storage."""

    def test_deduplication(self):
        """Same headline from same source stored only once."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name

        try:
            pipeline = NewsPipeline(db_path=db_path)

            # Store same item twice
            first = pipeline._store_item("Fed cuts rates", "reuters", 2)
            second = pipeline._store_item("Fed cuts rates", "reuters", 2)

            assert first is True    # New item
            assert second is False  # Duplicate

            # Different source is not a duplicate
            third = pipeline._store_item("Fed cuts rates", "bbc", 2)
            assert third is True
        finally:
            os.unlink(db_path)

    def test_impact_scoring(self):
        """Headlines with impact keywords get higher scores."""
        pipeline = NewsPipeline(db_path=":memory:")

        assert pipeline._score_impact("Fed announces rate cut") == 0.9
        assert pipeline._score_impact("Local park opening") == 0.0
        assert pipeline._score_impact("UK CPI rises above forecast") == 0.8

    def test_reliability_scoring(self):
        """Official sources score higher than unknown."""
        pipeline = NewsPipeline(db_path=":memory:")

        assert pipeline._score_reliability("boe") == 1.0
        assert pipeline._score_reliability("fed") == 1.0
        assert pipeline._score_reliability("reuters.com") == 0.95
        assert pipeline._score_reliability("random_blog") == 0.50

    def test_get_latest_news(self):
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name

        try:
            pipeline = NewsPipeline(db_path=db_path)
            pipeline._store_item("Headline 1", "reuters", 2)
            pipeline._store_item("Headline 2", "bbc", 2)
            pipeline._store_item("Headline 3", "fed", 1)

            news = pipeline.get_latest_news(limit=10)
            assert len(news) == 3
            # Should be sorted by fetched_at DESC
            assert news[0]["headline"] == "Headline 3"
        finally:
            os.unlink(db_path)

    def test_get_news_for_event(self):
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name

        try:
            pipeline = NewsPipeline(db_path=db_path)
            pipeline._store_item("Fed rate decision expected next week", "reuters", 2)
            pipeline._store_item("Sports results from weekend", "bbc", 2)
            pipeline._store_item("Rate cut probability rises", "bloomberg.com", 2)

            relevant = pipeline.get_news_for_event("Fed rate decision June")
            assert len(relevant) >= 1
            # Should find "rate" and "decision" keywords
            headlines = [n["headline"] for n in relevant]
            assert any("rate" in h.lower() for h in headlines)
        finally:
            os.unlink(db_path)

    def test_item_count(self):
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name

        try:
            pipeline = NewsPipeline(db_path=db_path)
            assert pipeline.get_item_count() == 0
            pipeline._store_item("Test", "source", 1)
            assert pipeline.get_item_count() == 1
        finally:
            os.unlink(db_path)


class TestRSSParsing:
    """Test simple RSS XML parsing."""

    def test_extract_rss_items(self):
        xml = """<?xml version="1.0"?>
        <rss><channel>
        <item><title>Test Title</title><link>http://example.com</link>
        <pubDate>Mon, 25 Mar 2026</pubDate></item>
        <item><title>Second Item</title></item>
        </channel></rss>"""

        items = _extract_rss_items(xml)
        assert len(items) == 2
        assert items[0]["title"] == "Test Title"
        assert items[0]["link"] == "http://example.com"

    def test_extract_tag(self):
        assert _extract_tag("<title>Hello</title>", "title") == "Hello"
        assert _extract_tag("<title><![CDATA[Hello]]></title>", "title") == "Hello"
        assert _extract_tag("no tag here", "title") == ""

    def test_search_keywords(self):
        kws = _extract_search_keywords("Bank of England rate decision meeting")
        assert "bank" in kws
        assert "england" in kws
        assert "rate" in kws
        assert "of" not in kws  # stop word


# ═══════════════════════════════════════════════════════════════════════
# TEST: Regime Detection
# ═══════════════════════════════════════════════════════════════════════

class TestRegimeDetectionOutputFormat:
    """Test regime detector output format and deterministic scoring."""

    def test_risk_on_regime(self):
        """Low VIX + positive equity momentum → RISK_ON."""
        detector = RegimeDetector(use_claude=False)
        inputs = MarketInputs(
            vix=12.0, vix_direction="falling",
            dxy=99.0, sp500_change_pct=1.5,
            ftse_100_change_pct=1.2,
            crypto_fear_greed=80,
        )

        result = run(detector.classify(inputs))
        assert result.regime == "RISK_ON"
        assert result.confidence > 0.5
        assert result.recommended_exposure > 0.5

    def test_risk_off_regime(self):
        """High VIX + negative equity momentum → RISK_OFF."""
        detector = RegimeDetector(use_claude=False)
        inputs = MarketInputs(
            vix=30.0, vix_direction="rising",
            dxy=106.0, sp500_change_pct=-3.0,
            ftse_100_change_pct=-2.5,
            crypto_fear_greed=15,
        )

        result = run(detector.classify(inputs))
        assert result.regime in ("RISK_OFF", "CRISIS")
        assert result.recommended_exposure < 0.5

    def test_crisis_regime(self):
        """Extreme VIX → CRISIS."""
        detector = RegimeDetector(use_claude=False)
        inputs = MarketInputs(
            vix=40.0, vix_direction="rising",
            dxy=108.0, sp500_change_pct=-5.0,
            ftse_100_change_pct=-4.0,
            crypto_fear_greed=5,
        )

        result = run(detector.classify(inputs))
        assert result.regime == "CRISIS"
        assert result.recommended_exposure <= 0.10

    def test_transitioning_regime(self):
        """Mixed signals → TRANSITIONING."""
        detector = RegimeDetector(use_claude=False)
        inputs = MarketInputs(
            vix=20.0, vix_direction="flat",
            dxy=103.0, sp500_change_pct=0.2,
        )

        result = run(detector.classify(inputs))
        assert result.regime == "TRANSITIONING"

    def test_regime_classification_to_dict(self):
        """RegimeClassification.to_dict() returns all fields."""
        result = RegimeClassification(
            regime="RISK_ON",
            confidence=0.75,
            primary_driver="VIX_LOW",
            risk_factors=[],
            recommended_exposure=1.0,
            deterministic_score=0.3,
            timestamp="2026-03-25T12:00:00Z",
        )
        d = result.to_dict()
        assert d["regime"] == "RISK_ON"
        assert d["confidence"] == 0.75
        assert d["recommended_exposure"] == 1.0

    def test_market_inputs_to_dict(self):
        inputs = MarketInputs(vix=25.0, dxy=105.0)
        d = inputs.to_dict()
        assert d["vix"] == 25.0
        assert d["dxy"] == 105.0

    def test_deterministic_scoring_range(self):
        """Deterministic score should be between -1.0 and 1.0."""
        detector = RegimeDetector(use_claude=False)
        for vix in [10, 20, 30, 40]:
            inputs = MarketInputs(vix=float(vix))
            score, _, _ = detector.score_deterministic(inputs)
            assert -1.0 <= score <= 1.0

    def test_broadcast_timing(self):
        """should_broadcast respects interval."""
        detector = RegimeDetector(use_claude=False)
        assert detector.should_broadcast() is True
        detector.mark_broadcast()
        assert detector.should_broadcast() is False


class TestRegimeWithClaude:
    """Test regime detection with mocked Claude integration."""

    def test_claude_agrees_boosts_confidence(self):
        """When Claude agrees with deterministic, confidence increases."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock()]
        mock_response.content[0].text = json.dumps({
            "regime": "RISK_OFF",
            "confidence": 0.80,
            "primary_driver": "VIX elevated",
            "risk_factors": ["Market stress"],
            "recommended_exposure": 0.30,
            "reasoning": "VIX confirms risk-off",
        })

        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_response

        detector = RegimeDetector(use_claude=True)
        detector._client = mock_client

        # Use moderate risk-off inputs (not extreme enough for CRISIS)
        inputs = MarketInputs(
            vix=26.0, vix_direction="flat",
            sp500_change_pct=-1.0,
        )

        result = run(detector.classify(inputs))
        assert result.regime == "RISK_OFF"
        # Confidence should be boosted by Claude agreement
        assert result.confidence > 0.60
