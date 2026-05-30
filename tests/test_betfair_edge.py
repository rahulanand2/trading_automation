"""
tests/test_betfair_edge.py — Tests for Betfair-specific edge strategies.

Tests political edge, economics edge, market making, late certainty,
odds conversion in edge calculations, and cross-platform integration.
"""
from __future__ import annotations

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock

from brain.probability_engine.betfair_edge import (
    BetfairEdgeEngine,
    MIN_POLITICAL_EDGE,
    MIN_ECONOMICS_EDGE,
    MIN_MARKET_MAKING_SPREAD,
    MIN_LATE_CERTAINTY_EDGE,
    BETFAIR_COMMISSION,
    _make_betfair_opportunity,
)
from brain.probability_engine.odds_converter import OddsConverter
from common.schemas import PredictionMarket, Orderbook


def run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _make_market(
    market_id: str, title: str, yes_price: float,
    resolution_date: str = "",
) -> PredictionMarket:
    return PredictionMarket(
        market_id=market_id,
        title=title,
        platform="BETFAIR",
        yes_price=yes_price,
        no_price=round(1.0 - yes_price, 4),
        volume_usd=50000.0,
        liquidity_usd=10000.0,
        resolution_date=resolution_date,
        category="politics",
    )


class MockBetfairAdapter:
    """Mock Betfair adapter for testing."""

    def __init__(self, markets: list = None, orderbook: Orderbook = None):
        self._markets = markets or []
        self._orderbook = orderbook

    async def get_markets(self, category: str = None, limit: int = 50) -> list:
        if category:
            return [m for m in self._markets if m.category == category]
        return self._markets[:limit]

    async def search_markets(self, query: str) -> list:
        return self._markets

    async def get_orderbook(self, market_id: str) -> Orderbook:
        return self._orderbook or Orderbook(
            market_id=market_id, platform="BETFAIR",
            best_bid=0.50, best_ask=0.55, spread=0.05,
        )

    async def health_check(self) -> bool:
        return True


class MockInformationEdge:
    """Mock Claude API for testing."""

    def __init__(self, estimated_prob: float = 0.50, confidence: float = 0.70,
                 direction: str = "BUY_YES"):
        self._prob = estimated_prob
        self._confidence = confidence
        self._direction = direction

    async def estimate_event_probability(self, event, context) -> dict:
        return {
            "estimated_probability": self._prob,
            "confidence_in_estimate": self._confidence,
            "evidence_for": ["Evidence point 1", "Evidence point 2"],
            "evidence_against": ["Counter point"],
            "key_uncertainties": ["Uncertainty 1"],
            "edge_vs_market": self._prob - context.get("market_prices", {}).get("betfair", 0.5),
            "recommended_direction": self._direction,
            "reasoning_summary": "Test reasoning",
        }


class MockNewsPipeline:
    """Mock news pipeline."""

    def __init__(self, news: list = None):
        self._news = news or [
            {"headline": "Test headline 1", "source": "bbc", "impact_score": 0.8},
            {"headline": "Test headline 2", "source": "reuters", "impact_score": 0.9},
        ]

    def get_news_for_event(self, event, limit=10) -> list:
        return self._news[:limit]

    def get_latest_news(self, limit=20, **kwargs) -> list:
        return self._news[:limit]


# ═══════════════════════════════════════════════════════════════════════

class TestPoliticalEdge:
    """Test Strategy 1: Political information edge."""

    def test_detects_mispricing(self):
        """Claude estimates 35%, Betfair at 20% → signal generated."""
        market = _make_market("pol1", "Next PM before 2028", 0.20, "politics")
        market.category = "politics"

        betfair = MockBetfairAdapter(markets=[market])
        intel = MockInformationEdge(estimated_prob=0.35, confidence=0.75, direction="BUY_YES")
        news = MockNewsPipeline()

        engine = BetfairEdgeEngine(
            betfair_adapter=betfair,
            information_edge=intel,
            news_pipeline=news,
        )

        opps = run(engine.scan_political_edge())
        assert len(opps) == 1
        opp = opps[0]
        assert opp["arb_type"] == "BETFAIR_POLITICAL"
        assert opp["expected_profit_per_dollar"] > 0
        # Edge = |0.35 - 0.20| - 0.05 = 0.10
        assert opp["expected_profit_per_dollar"] == pytest.approx(0.10)

    def test_no_signal_within_threshold(self):
        """Claude estimates 22%, Betfair at 20% → no signal (edge < 5%)."""
        market = _make_market("pol2", "UK election 2029", 0.20)
        market.category = "politics"

        betfair = MockBetfairAdapter(markets=[market])
        intel = MockInformationEdge(estimated_prob=0.22, confidence=0.70, direction="BUY_YES")

        engine = BetfairEdgeEngine(
            betfair_adapter=betfair,
            information_edge=intel,
        )

        opps = run(engine.scan_political_edge())
        assert len(opps) == 0  # 2% edge < 5% threshold

    def test_no_signal_when_claude_says_no_trade(self):
        """Claude recommends NO_TRADE → no signal regardless of edge."""
        market = _make_market("pol3", "Test political market", 0.30)
        market.category = "politics"

        betfair = MockBetfairAdapter(markets=[market])
        intel = MockInformationEdge(estimated_prob=0.60, direction="NO_TRADE")

        engine = BetfairEdgeEngine(betfair_adapter=betfair, information_edge=intel)
        opps = run(engine.scan_political_edge())
        assert len(opps) == 0

    def test_no_signal_without_intel(self):
        """Can't do information edge without Claude API."""
        market = _make_market("pol4", "Test", 0.50)
        market.category = "politics"

        betfair = MockBetfairAdapter(markets=[market])
        engine = BetfairEdgeEngine(betfair_adapter=betfair, information_edge=None)

        opps = run(engine.scan_political_edge())
        assert len(opps) == 0

    def test_extreme_prices_skipped(self):
        """Markets at 99% or 1% are skipped (no edge available)."""
        market = _make_market("pol5", "Already decided", 0.99)
        market.category = "politics"

        betfair = MockBetfairAdapter(markets=[market])
        intel = MockInformationEdge(estimated_prob=0.99)

        engine = BetfairEdgeEngine(betfair_adapter=betfair, information_edge=intel)
        opps = run(engine.scan_political_edge())
        assert len(opps) == 0


class TestEconomicsEdge:
    """Test Strategy 2: Economic event edge."""

    def test_economics_edge_detected(self):
        """Economics market with significant edge → signal."""
        market = _make_market("econ1", "BoE cuts rates June 2026", 0.30)
        market.category = "economics"

        betfair = MockBetfairAdapter(markets=[market])
        intel = MockInformationEdge(estimated_prob=0.55, confidence=0.80, direction="BUY_YES")
        news = MockNewsPipeline()

        engine = BetfairEdgeEngine(
            betfair_adapter=betfair,
            information_edge=intel,
            news_pipeline=news,
        )

        opps = run(engine.scan_economics_edge())
        assert len(opps) >= 1
        assert opps[0]["arb_type"] == "BETFAIR_ECONOMICS"

    def test_economics_cross_references_opinion_trade(self):
        """Cross-reference with Opinion.Trade when available."""
        bf_market = _make_market("econ_bf", "BoE rate decision June meeting", 0.30)
        bf_market.category = "economics"

        ot_market = _make_market("econ_ot", "BoE rate decision June meeting", 0.55)
        ot_market = PredictionMarket(
            market_id="econ_ot",
            title="BoE rate decision June meeting",
            platform="OPINION_TRADE",
            yes_price=0.55,
            no_price=0.45,
            category="economics",
        )

        betfair = MockBetfairAdapter(markets=[bf_market])
        intel = MockInformationEdge(estimated_prob=0.30, direction="NO_TRADE")

        # Mock Opinion.Trade adapter
        opinion = AsyncMock()
        opinion.get_markets = AsyncMock(return_value=[ot_market])

        engine = BetfairEdgeEngine(
            betfair_adapter=betfair,
            information_edge=intel,
            opinion_adapter=opinion,
        )

        opps = run(engine.scan_economics_edge())
        # Should find cross-platform edge: 0.55 - 0.30 = 0.25 spread
        cross_plat = [o for o in opps if "CROSS" in o["arb_type"]]
        assert len(cross_plat) >= 1


class TestMarketMaking:
    """Test Strategy 4: Market making on wide spreads."""

    def test_finds_wide_spreads(self):
        """Market with back 0.40 / lay 0.60 → 20% spread → opportunity."""
        market = _make_market("mm1", "Test political market", 0.45)
        market.category = "politics"

        # Wide spread: bid 0.40, ask 0.60 → 20% spread
        orderbook = Orderbook(
            market_id="mm1", platform="BETFAIR",
            best_bid=0.40, best_ask=0.60, spread=0.20,
        )
        betfair = MockBetfairAdapter(markets=[market], orderbook=orderbook)
        engine = BetfairEdgeEngine(betfair_adapter=betfair)

        opps = run(engine.scan_market_making_opportunities())
        assert len(opps) >= 1
        assert opps[0]["arb_type"] == "BETFAIR_MARKET_MAKING"
        # markets_involved is a list with one entry containing spread info
        mi = opps[0]["markets_involved"][0]
        assert "spread" in mi

    def test_narrow_spread_ignored(self):
        """Spread < 5% → no market making opportunity."""
        market = _make_market("mm2", "Tight market", 0.50)
        market.category = "politics"

        orderbook = Orderbook(
            market_id="mm2", platform="BETFAIR",
            best_bid=0.49, best_ask=0.51, spread=0.02,
        )
        betfair = MockBetfairAdapter(markets=[market], orderbook=orderbook)
        engine = BetfairEdgeEngine(betfair_adapter=betfair)

        opps = run(engine.scan_market_making_opportunities())
        assert len(opps) == 0


class TestLateCertainty:
    """Test Strategy 5: Late certainty exploitation."""

    def test_late_certainty_detection(self):
        """Market at 80% but Claude estimates 95% → signal."""
        market = _make_market("lc1", "Election result nearly final", 0.70)
        market.category = "politics"

        # Claude thinks it's near-certain (0.92)
        intel = MockInformationEdge(estimated_prob=0.92, confidence=0.90, direction="BUY_YES")
        betfair = MockBetfairAdapter(markets=[market])

        engine = BetfairEdgeEngine(
            betfair_adapter=betfair,
            information_edge=intel,
        )

        opps = run(engine.scan_late_certainty())
        assert len(opps) >= 1
        assert opps[0]["arb_type"] == "BETFAIR_LATE_CERTAINTY"
        # Edge = |0.92 - 0.70| - 0.05 = 0.17
        assert opps[0]["expected_profit_per_dollar"] == pytest.approx(0.17)

    def test_not_near_certain_skipped(self):
        """Claude estimates 60% — not near certain → skip."""
        market = _make_market("lc2", "Uncertain event", 0.50)
        market.category = "politics"

        intel = MockInformationEdge(estimated_prob=0.60, confidence=0.70)
        betfair = MockBetfairAdapter(markets=[market])

        engine = BetfairEdgeEngine(betfair_adapter=betfair, information_edge=intel)
        opps = run(engine.scan_late_certainty())
        assert len(opps) == 0  # 60% is not near-certain


class TestOddsConversionInEdge:
    """Test Betfair odds are correctly converted throughout."""

    def test_probability_to_odds_in_output(self):
        """Market info should include Betfair decimal odds."""
        market = _make_market("oc1", "Test odds conversion", 0.25)
        market.category = "politics"

        intel = MockInformationEdge(estimated_prob=0.50, confidence=0.80, direction="BUY_YES")
        betfair = MockBetfairAdapter(markets=[market])

        engine = BetfairEdgeEngine(betfair_adapter=betfair, information_edge=intel)
        opps = run(engine.scan_political_edge())

        assert len(opps) == 1
        mi = opps[0]["markets_involved"][0]
        # 0.25 probability = 4.0 decimal odds
        assert mi.get("betfair_odds") == pytest.approx(4.0, abs=0.1)

    def test_commission_on_net_winnings(self):
        """Betfair commission is on NET WINNINGS, correctly modeled."""
        # Commission rate should be deducted from edge
        assert BETFAIR_COMMISSION == 0.05

        # If edge = 10%, net = 10% - 5% = 5%
        market = _make_market("oc2", "Commission test", 0.40)
        market.category = "politics"

        intel = MockInformationEdge(estimated_prob=0.55, confidence=0.80, direction="BUY_YES")
        betfair = MockBetfairAdapter(markets=[market])

        engine = BetfairEdgeEngine(betfair_adapter=betfair, information_edge=intel)
        opps = run(engine.scan_political_edge())

        assert len(opps) == 1
        # Gross edge = 15%, net = 15% - 5% = 10%
        assert opps[0]["expected_profit_per_dollar"] == pytest.approx(0.10)


class TestEngineState:
    """Test engine initialization and state."""

    def test_is_active(self):
        """Engine is active when Betfair adapter is present."""
        engine = BetfairEdgeEngine(betfair_adapter=MockBetfairAdapter())
        assert engine.is_active() is True

    def test_not_active_without_adapter(self):
        engine = BetfairEdgeEngine(betfair_adapter=None)
        assert engine.is_active() is False

    def test_scan_counts_increment(self):
        """Scan counts track how many times each strategy ran."""
        market = _make_market("sc1", "Test", 0.50)
        market.category = "politics"

        betfair = MockBetfairAdapter(markets=[market])
        engine = BetfairEdgeEngine(betfair_adapter=betfair)

        run(engine.scan_political_edge())
        run(engine.scan_political_edge())
        assert engine.scan_counts.get("political") == 2

    def test_scan_all_runs_all_strategies(self):
        """scan_all() runs political, economics, market making, and late certainty."""
        market = _make_market("all1", "Test all scan", 0.50)
        market.category = "politics"

        betfair = MockBetfairAdapter(markets=[market])
        engine = BetfairEdgeEngine(betfair_adapter=betfair)

        opps = run(engine.scan_all())
        assert isinstance(opps, list)
        # Should have attempted all strategies
        assert engine.scan_counts.get("political", 0) >= 1
        assert engine.scan_counts.get("market_making", 0) >= 1
        assert engine.scan_counts.get("late_certainty", 0) >= 1

    def test_empty_markets(self):
        """No markets → no opportunities."""
        betfair = MockBetfairAdapter(markets=[])
        engine = BetfairEdgeEngine(betfair_adapter=betfair)
        opps = run(engine.scan_political_edge())
        assert opps == []


class TestOpportunityFormat:
    """Test the Betfair opportunity dict structure."""

    def test_required_fields(self):
        opp = _make_betfair_opportunity(
            strategy="TEST",
            confidence=0.75,
            market_info={"platform": "BETFAIR", "market_id": "t1"},
            edge=0.10,
            reasoning="Test",
        )
        required = [
            "arb_type", "arb_id", "confidence", "platforms_involved",
            "markets_involved", "expected_profit_per_dollar",
            "max_size_usd", "urgency", "reasoning",
            "execution_strategy", "detected_at",
        ]
        for f in required:
            assert f in opp

    def test_arb_type_prefix(self):
        opp = _make_betfair_opportunity(
            strategy="POLITICAL", confidence=0.5,
            market_info={}, edge=0.1, reasoning="",
        )
        assert opp["arb_type"] == "BETFAIR_POLITICAL"
