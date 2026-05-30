"""Tests for connectors/prediction_markets/ — Universal prediction market adapter layer.

Tests base adapter interface, Betfair adapter, Opinion.Trade adapter,
Polymarket adapter wrapper, signal feeds, market aggregator, odds conversion,
commission calculation, cross-platform arbitrage, and disabled-mode handling.
"""
import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from common.schemas import (
    MarketCategory,
    Orderbook,
    PredictionFill,
    PredictionMarket,
    PredictionPosition,
)
from connectors.prediction_markets.base_adapter import PredictionMarketAdapter
from connectors.prediction_markets.betfair_adapter import (
    BetfairAdapter,
    calculate_commission,
    odds_to_probability,
    probability_to_odds,
)
from connectors.prediction_markets.opinion_adapter import OpinionTradeAdapter
from connectors.prediction_markets.polymarket_adapter import PolymarketAdapter
from connectors.prediction_markets.signal_feeds import (
    FinFeedAggregator,
    ManifoldSignalFeed,
    MetaculusSignalFeed,
)
from connectors.prediction_markets.market_aggregator import PredictionMarketAggregator


# ── Helper: run async in sync tests ──────────────────────────────────

def run(coro):
    """Run an async coroutine synchronously for testing."""
    return asyncio.get_event_loop().run_until_complete(coro)


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def betfair():
    """Betfair adapter in paper mode (no real API)."""
    adapter = BetfairAdapter(paper_mode=True)
    return adapter


@pytest.fixture
def opinion():
    """Opinion.Trade adapter in paper mode."""
    return OpinionTradeAdapter(paper_mode=True)


class MockPredictionAdapter(PredictionMarketAdapter):
    """Concrete test adapter implementing the base interface."""

    def __init__(self, name="MOCK", markets=None):
        self._name = name
        self._markets = markets or []
        self._paper = True
        self._balance = 1000.0
        self._positions = []

    @property
    def platform_name(self) -> str:
        return self._name

    @property
    def supported_categories(self):
        return [MarketCategory.POLITICS, MarketCategory.CRYPTO]

    @property
    def paper_mode(self) -> bool:
        return self._paper

    async def get_markets(self, category=None, limit=100):
        return self._markets[:limit]

    async def get_market_details(self, market_id):
        for m in self._markets:
            if m.market_id == market_id:
                return m
        return PredictionMarket(
            platform=self._name, market_id=market_id,
            title="", yes_price=0.5, no_price=0.5,
        )

    async def search_markets(self, query):
        return [m for m in self._markets if query.lower() in m.title.lower()]

    async def get_orderbook(self, market_id):
        return Orderbook(market_id=market_id, platform=self._name)

    async def get_price(self, market_id):
        for m in self._markets:
            if m.market_id == market_id:
                return {"yes_price": m.yes_price, "no_price": m.no_price}
        return {"yes_price": 0.5, "no_price": 0.5}

    async def buy_yes(self, market_id, amount, max_price=None):
        return PredictionFill(
            platform=self._name, fill_id="MOCK-1", market_id=market_id,
            direction="YES", side="BUY", price=0.5,
            size_shares=amount / 0.5, cost_usd=amount,
        )

    async def buy_no(self, market_id, amount, max_price=None):
        return PredictionFill(
            platform=self._name, fill_id="MOCK-2", market_id=market_id,
            direction="NO", side="BUY", price=0.5,
            size_shares=amount / 0.5, cost_usd=amount,
        )

    async def sell_position(self, market_id, direction="YES"):
        return PredictionFill(
            platform=self._name, fill_id="MOCK-3", market_id=market_id,
            direction=direction, side="SELL", price=0.5,
            size_shares=0, cost_usd=0,
        )

    async def get_positions(self):
        return self._positions

    async def get_balance(self):
        return self._balance

    async def get_platform_fee(self):
        return 0.02

    async def health_check(self):
        return True


# ═════════════════════════════════════════════════════════════════════
# BASE ADAPTER INTERFACE
# ═════════════════════════════════════════════════════════════════════

class TestBaseAdapterInterface:
    def test_cannot_instantiate_directly(self):
        with pytest.raises(TypeError):
            PredictionMarketAdapter()

    def test_mock_adapter_implements_all_methods(self):
        adapter = MockPredictionAdapter()
        assert adapter.platform_name == "MOCK"
        assert MarketCategory.POLITICS in adapter.supported_categories
        assert adapter.paper_mode is True

    def test_mock_adapter_async_methods(self):
        adapter = MockPredictionAdapter()
        assert run(adapter.get_markets()) == []
        assert run(adapter.get_balance()) == 1000.0
        assert run(adapter.health_check()) is True


# ═════════════════════════════════════════════════════════════════════
# BETFAIR — ODDS CONVERSION
# ═════════════════════════════════════════════════════════════════════

class TestOddsConversion:
    def test_evens(self):
        assert odds_to_probability(2.0) == pytest.approx(0.5)

    def test_strong_favourite(self):
        assert odds_to_probability(1.1) == pytest.approx(1 / 1.1, abs=0.001)

    def test_long_shot(self):
        assert odds_to_probability(10.0) == pytest.approx(0.1)

    def test_invalid_odds_below_one(self):
        assert odds_to_probability(0.5) == 1.0

    def test_odds_of_one(self):
        assert odds_to_probability(1.0) == 1.0

    def test_round_trip(self):
        prob = 0.65
        odds = probability_to_odds(prob)
        back = odds_to_probability(odds)
        assert back == pytest.approx(prob, abs=0.01)

    def test_probability_to_odds_extremes(self):
        assert probability_to_odds(0.0) == 1000.0
        assert probability_to_odds(1.0) == 1.01

    def test_probability_to_odds_mid(self):
        assert probability_to_odds(0.5) == pytest.approx(2.0)


# ═════════════════════════════════════════════════════════════════════
# BETFAIR — COMMISSION
# ═════════════════════════════════════════════════════════════════════

class TestBetfairCommission:
    def test_commission_on_winnings(self):
        # £100 net win at 5% = £5 commission
        assert calculate_commission(100.0, 0.05) == pytest.approx(5.0)

    def test_commission_zero_on_loss(self):
        # Losing = negative net winnings = no commission
        assert calculate_commission(-50.0, 0.05) == 0.0

    def test_commission_zero_on_break_even(self):
        assert calculate_commission(0.0, 0.05) == 0.0

    def test_commission_2_percent(self):
        assert calculate_commission(200.0, 0.02) == pytest.approx(4.0)

    def test_commission_default_rate(self):
        # Default is 5%
        comm = calculate_commission(100.0)
        assert comm == pytest.approx(5.0)


# ═════════════════════════════════════════════════════════════════════
# BETFAIR — ADAPTER
# ═════════════════════════════════════════════════════════════════════

class TestBetfairAdapter:
    def test_platform_name(self, betfair):
        assert betfair.platform_name == "BETFAIR"

    def test_paper_mode(self, betfair):
        assert betfair.paper_mode is True

    def test_supported_categories(self, betfair):
        cats = betfair.supported_categories
        assert MarketCategory.POLITICS in cats
        assert MarketCategory.ECONOMICS in cats
        assert MarketCategory.SPORTS in cats

    def test_initial_paper_balance(self, betfair):
        assert run(betfair.get_balance()) == 1000.0

    def test_paper_buy_yes_reduces_balance(self, betfair):
        fill = run(betfair.buy_yes("market1", amount=50.0))
        assert fill.success is True
        assert fill.direction == "YES"
        assert fill.side == "BUY"
        balance = run(betfair.get_balance())
        assert balance == pytest.approx(950.0)

    def test_paper_buy_no_reduces_balance(self, betfair):
        fill = run(betfair.buy_no("market1", amount=30.0))
        assert fill.success is True
        assert fill.direction == "NO"
        balance = run(betfair.get_balance())
        assert balance == pytest.approx(970.0)

    def test_paper_insufficient_balance(self, betfair):
        fill = run(betfair.buy_yes("market1", amount=99999.0))
        assert fill.success is False
        assert "Insufficient balance" in fill.error

    def test_paper_positions_tracked(self, betfair):
        run(betfair.buy_yes("market1", amount=50.0))
        positions = run(betfair.get_positions())
        assert len(positions) == 1
        assert positions[0].direction == "YES"

    def test_paper_sell_clears_position(self, betfair):
        run(betfair.buy_yes("market1", amount=50.0))
        fill = run(betfair.sell_position("market1", direction="YES"))
        assert fill.success is True
        positions = run(betfair.get_positions())
        assert len(positions) == 0

    def test_paper_sell_no_position_error(self, betfair):
        fill = run(betfair.sell_position("nonexistent", direction="YES"))
        assert fill.success is False
        assert "No position" in fill.error

    def test_platform_fee(self, betfair):
        fee = run(betfair.get_platform_fee())
        assert fee == pytest.approx(0.05)

    def test_no_client_returns_empty_markets(self, betfair):
        assert betfair._client is None
        markets = run(betfair.get_markets())
        assert markets == []

    def test_health_check_no_client(self, betfair):
        assert run(betfair.health_check()) is False


# ═════════════════════════════════════════════════════════════════════
# OPINION.TRADE — ADAPTER
# ═════════════════════════════════════════════════════════════════════

class TestOpinionTradeAdapter:
    def test_platform_name(self, opinion):
        assert opinion.platform_name == "OPINION_TRADE"

    def test_paper_mode(self, opinion):
        assert opinion.paper_mode is True

    def test_supported_categories(self, opinion):
        cats = opinion.supported_categories
        assert MarketCategory.MACRO in cats
        assert MarketCategory.ECONOMICS in cats

    def test_initial_balance(self, opinion):
        assert run(opinion.get_balance()) == 1000.0

    def test_paper_buy_yes(self, opinion):
        fill = run(opinion.buy_yes("macro_cpi", amount=100.0))
        assert fill.success is True
        assert fill.direction == "YES"
        assert fill.fees_usd > 0  # Taker fee applies

    def test_paper_buy_no(self, opinion):
        fill = run(opinion.buy_no("macro_fed", amount=50.0))
        assert fill.success is True
        assert fill.direction == "NO"

    def test_paper_balance_decreases(self, opinion):
        run(opinion.buy_yes("macro_cpi", amount=100.0))
        assert run(opinion.get_balance()) == pytest.approx(900.0)

    def test_paper_sell_position(self, opinion):
        run(opinion.buy_yes("macro_cpi", amount=100.0))
        fill = run(opinion.sell_position("macro_cpi", direction="YES"))
        assert fill.success is True
        assert fill.side == "SELL"

    def test_paper_sell_no_position(self, opinion):
        fill = run(opinion.sell_position("nonexistent"))
        assert fill.success is False

    def test_taker_fee(self, opinion):
        fee = run(opinion.get_platform_fee())
        assert fee == pytest.approx(0.01)

    def test_paper_insufficient_balance(self, opinion):
        fill = run(opinion.buy_yes("macro_cpi", amount=99999.0))
        assert fill.success is False
        assert "Insufficient" in fill.error


# ═════════════════════════════════════════════════════════════════════
# POLYMARKET — ADAPTER WRAPPER
# ═════════════════════════════════════════════════════════════════════

class TestPolymarketAdapterWrapper:
    def test_platform_name(self):
        with patch.dict("os.environ", {"POLYMARKET_ACCESS_MODE": "disabled"}):
            adapter = PolymarketAdapter(paper_mode=True)
            assert adapter.platform_name == "POLYMARKET"

    def test_disabled_mode_returns_empty(self):
        with patch.dict("os.environ", {"POLYMARKET_ACCESS_MODE": "disabled"}):
            adapter = PolymarketAdapter(paper_mode=True)
            # Force re-check disabled flag
            adapter._disabled = True
            assert run(adapter.get_markets()) == []
            assert run(adapter.get_balance()) == 0.0
            assert run(adapter.health_check()) is False

    def test_disabled_buy_fails_gracefully(self):
        with patch.dict("os.environ", {"POLYMARKET_ACCESS_MODE": "disabled"}):
            adapter = PolymarketAdapter(paper_mode=True)
            adapter._disabled = True
            fill = run(adapter.buy_yes("0xmarket", amount=50.0))
            assert fill.success is False
            assert "disabled" in fill.error.lower()

    def test_supported_categories(self):
        adapter = PolymarketAdapter.__new__(PolymarketAdapter)
        adapter._paper_mode_flag = True
        adapter._disabled = True
        adapter._scanner = None
        adapter._executor = None
        adapter._access_mode = "disabled"
        cats = adapter.supported_categories
        assert MarketCategory.CRYPTO in cats
        assert MarketCategory.POLITICS in cats

    def test_platform_fee(self):
        adapter = PolymarketAdapter.__new__(PolymarketAdapter)
        adapter._paper_mode_flag = True
        adapter._disabled = False
        adapter._scanner = None
        adapter._executor = None
        assert run(adapter.get_platform_fee()) == 0.02


# ═════════════════════════════════════════════════════════════════════
# SIGNAL FEEDS
# ═════════════════════════════════════════════════════════════════════

class TestMetaculusFeed:
    def test_name(self):
        feed = MetaculusSignalFeed()
        assert feed.name == "Metaculus"

    def test_parse_question(self):
        feed = MetaculusSignalFeed()
        parsed = feed._parse_question({
            "id": 123,
            "title": "Will inflation exceed 5%?",
            "community_prediction": {"full": {"q2": 0.35}},
            "number_of_forecasters": 500,
            "resolve_time": "2026-12-31",
        })
        assert parsed["probability"] == 0.35
        assert parsed["num_forecasters"] == 500
        assert parsed["source"] == "metaculus"

    def test_parse_question_numeric_prediction(self):
        feed = MetaculusSignalFeed()
        parsed = feed._parse_question({
            "id": 456,
            "title": "Test",
            "community_prediction": 0.72,
        })
        assert parsed["probability"] == 0.72


class TestManifoldFeed:
    def test_name(self):
        feed = ManifoldSignalFeed()
        assert feed.name == "Manifold"

    def test_parse_market(self):
        feed = ManifoldSignalFeed()
        parsed = feed._parse_market({
            "id": "abc123",
            "question": "Will BTC hit 200K?",
            "probability": 0.15,
            "volume": 50000,
            "uniqueBettorCount": 200,
        })
        assert parsed["probability"] == 0.15
        assert parsed["source"] == "manifold"
        assert parsed["num_traders"] == 200


class TestFinFeedAggregator:
    def test_name(self):
        feed = FinFeedAggregator()
        assert feed.name == "FinFeedAPI"

    def test_no_api_key_returns_empty(self):
        feed = FinFeedAggregator(api_url="", api_key="")
        result = run(feed.get_cross_platform_prices("test"))
        assert result == {}

    def test_no_api_key_not_available(self):
        feed = FinFeedAggregator(api_url="", api_key="")
        assert run(feed.is_available()) is False


# ═════════════════════════════════════════════════════════════════════
# MARKET AGGREGATOR
# ═════════════════════════════════════════════════════════════════════

class TestMarketAggregator:
    def _make_markets(self, platform, titles_and_prices):
        return [
            PredictionMarket(
                platform=platform, market_id=f"{platform}_{i}",
                title=title, yes_price=price, no_price=round(1 - price, 4),
                volume_usd=1000 * (i + 1),
            )
            for i, (title, price) in enumerate(titles_and_prices)
        ]

    def test_get_all_markets_merges_platforms(self):
        a1 = MockPredictionAdapter(
            name="BETFAIR",
            markets=self._make_markets("BETFAIR", [
                ("Trump wins 2028", 0.45),
                ("UK interest rate cut", 0.60),
            ]),
        )
        a2 = MockPredictionAdapter(
            name="POLYMARKET",
            markets=self._make_markets("POLYMARKET", [
                ("Bitcoin above 200K", 0.15),
            ]),
        )

        agg = PredictionMarketAggregator([a1, a2])
        markets = run(agg.get_all_markets())
        assert len(markets) == 3
        platforms = {m.platform for m in markets}
        assert "BETFAIR" in platforms
        assert "POLYMARKET" in platforms

    def test_get_all_markets_sorted_by_volume(self):
        a1 = MockPredictionAdapter(
            name="A",
            markets=[
                PredictionMarket(platform="A", market_id="a1", title="Low volume",
                                 yes_price=0.5, no_price=0.5, volume_usd=100),
                PredictionMarket(platform="A", market_id="a2", title="High volume",
                                 yes_price=0.5, no_price=0.5, volume_usd=10000),
            ],
        )
        agg = PredictionMarketAggregator([a1])
        markets = run(agg.get_all_markets())
        assert markets[0].volume_usd >= markets[1].volume_usd

    def test_cross_platform_arbitrage_detected(self):
        """Same event with different prices on two platforms."""
        a1 = MockPredictionAdapter(
            name="BETFAIR",
            markets=[
                PredictionMarket(platform="BETFAIR", market_id="bf1",
                                 title="Trump wins 2028 election",
                                 yes_price=0.40, no_price=0.60, volume_usd=5000),
            ],
        )
        a2 = MockPredictionAdapter(
            name="POLYMARKET",
            markets=[
                PredictionMarket(platform="POLYMARKET", market_id="pm1",
                                 title="Trump wins the 2028 election",
                                 yes_price=0.55, no_price=0.45, volume_usd=5000),
            ],
        )

        agg = PredictionMarketAggregator([a1, a2])
        arbs = run(agg.find_cross_platform_arbitrage(min_spread=0.05))
        assert len(arbs) >= 1
        arb = arbs[0]
        assert arb["spread"] >= 0.05
        assert len(arb["platforms"]) == 2

    def test_no_arbitrage_when_prices_close(self):
        a1 = MockPredictionAdapter(
            name="A",
            markets=[
                PredictionMarket(platform="A", market_id="a1",
                                 title="Event X", yes_price=0.50, no_price=0.50),
            ],
        )
        a2 = MockPredictionAdapter(
            name="B",
            markets=[
                PredictionMarket(platform="B", market_id="b1",
                                 title="Event X", yes_price=0.51, no_price=0.49),
            ],
        )
        agg = PredictionMarketAggregator([a1, a2])
        arbs = run(agg.find_cross_platform_arbitrage(min_spread=0.05))
        assert len(arbs) == 0

    def test_no_arbitrage_single_platform(self):
        a1 = MockPredictionAdapter(
            name="A",
            markets=[
                PredictionMarket(platform="A", market_id="a1",
                                 title="Some event", yes_price=0.50, no_price=0.50),
            ],
        )
        agg = PredictionMarketAggregator([a1])
        arbs = run(agg.find_cross_platform_arbitrage())
        assert len(arbs) == 0

    def test_get_best_price(self):
        a1 = MockPredictionAdapter(
            name="BETFAIR",
            markets=[
                PredictionMarket(platform="BETFAIR", market_id="bf1",
                                 title="Bitcoin price 200K",
                                 yes_price=0.20, no_price=0.80),
            ],
        )
        a2 = MockPredictionAdapter(
            name="POLYMARKET",
            markets=[
                PredictionMarket(platform="POLYMARKET", market_id="pm1",
                                 title="Bitcoin above 200K",
                                 yes_price=0.15, no_price=0.85),
            ],
        )
        agg = PredictionMarketAggregator([a1, a2])
        best = run(agg.get_best_price("bitcoin"))
        assert best["platform"] == "POLYMARKET"
        assert best["yes_price"] == 0.15

    def test_platforms_list(self):
        a1 = MockPredictionAdapter(name="A")
        a2 = MockPredictionAdapter(name="B")
        agg = PredictionMarketAggregator([a1, a2])
        assert agg.platforms == ["A", "B"]

    def test_health_check_all(self):
        a1 = MockPredictionAdapter(name="A")
        a2 = MockPredictionAdapter(name="B")
        agg = PredictionMarketAggregator([a1, a2])
        health = run(agg.health_check_all())
        assert health == {"A": True, "B": True}

    def test_get_all_positions(self):
        a1 = MockPredictionAdapter(name="A")
        a1._positions = [
            PredictionPosition(
                platform="A", market_id="m1", title="Test",
                direction="YES", shares=100, entry_price=0.5,
                current_price=0.6, cost_usd=50,
                current_value_usd=60, unrealized_pnl_usd=10,
                unrealized_pnl_pct=0.2,
            ),
        ]
        agg = PredictionMarketAggregator([a1])
        positions = run(agg.get_all_positions())
        assert len(positions) == 1
        assert positions[0]["platform"] == "A"

    def test_normalise_title(self):
        norm = PredictionMarketAggregator._normalise_title
        # Order-independent, stop words removed
        result1 = norm("Will Trump win the election?")
        result2 = norm("Trump to win election")
        assert result1 == result2

    def test_normalise_empty(self):
        assert PredictionMarketAggregator._normalise_title("") == ""

    def test_failed_platform_gracefully_handled(self):
        """If one platform fails, others still return results."""

        class FailingAdapter(MockPredictionAdapter):
            async def get_markets(self, category=None, limit=100):
                raise Exception("API down")

        a1 = FailingAdapter(name="FAILING")
        a2 = MockPredictionAdapter(
            name="WORKING",
            markets=[
                PredictionMarket(platform="WORKING", market_id="w1",
                                 title="Test", yes_price=0.5, no_price=0.5),
            ],
        )
        agg = PredictionMarketAggregator([a1, a2])
        markets = run(agg.get_all_markets())
        assert len(markets) == 1
        assert markets[0].platform == "WORKING"


# ═════════════════════════════════════════════════════════════════════
# ROUTER INTEGRATION
# ═════════════════════════════════════════════════════════════════════

class TestRouterNewPlatforms:
    def test_betfair_route_raises_not_implemented(self):
        from execution.multi_platform_router import MultiPlatformRouter
        router = MultiPlatformRouter(paper_mode=True)
        result = router.route({"platform": "BETFAIR", "market_id": "m1"})
        assert result.success is False
        assert "not yet wired" in result.error.lower() or "not yet connected" in result.error.lower()

    def test_opinion_trade_route_raises_not_implemented(self):
        from execution.multi_platform_router import MultiPlatformRouter
        router = MultiPlatformRouter(paper_mode=True)
        result = router.route({"platform": "OPINION_TRADE", "market_id": "m1"})
        assert result.success is False


# ═════════════════════════════════════════════════════════════════════
# STREAM REGISTRY
# ═════════════════════════════════════════════════════════════════════

class TestStreamRegistryNewFeeds:
    def test_betfair_feed_placeholder_exists(self):
        from data.stream_registry import StreamRegistry, StreamStatus
        registry = StreamRegistry()
        status = registry.get_stream_status()
        assert "BETFAIR_FEED" in status
        assert status["BETFAIR_FEED"]["status"] == StreamStatus.PLACEHOLDER

    def test_opinion_feed_placeholder_exists(self):
        from data.stream_registry import StreamRegistry, StreamStatus
        registry = StreamRegistry()
        status = registry.get_stream_status()
        assert "OPINION_FEED" in status

    def test_metaculus_feed_placeholder_exists(self):
        from data.stream_registry import StreamRegistry, StreamStatus
        registry = StreamRegistry()
        status = registry.get_stream_status()
        assert "METACULUS_FEED" in status

    def test_manifold_feed_placeholder_exists(self):
        from data.stream_registry import StreamRegistry, StreamStatus
        registry = StreamRegistry()
        status = registry.get_stream_status()
        assert "MANIFOLD_FEED" in status

    def test_register_betfair_feed(self):
        from data.stream_registry import StreamRegistry, StreamStatus
        registry = StreamRegistry()
        mock_adapter = MagicMock()
        registry.register_betfair_feed(mock_adapter)
        status = registry.get_stream_status()
        assert status["BETFAIR_FEED"]["status"] == StreamStatus.ACTIVE

    def test_register_opinion_feed(self):
        from data.stream_registry import StreamRegistry, StreamStatus
        registry = StreamRegistry()
        mock_adapter = MagicMock()
        registry.register_opinion_feed(mock_adapter)
        status = registry.get_stream_status()
        assert status["OPINION_FEED"]["status"] == StreamStatus.ACTIVE


# ═════════════════════════════════════════════════════════════════════
# ALTERNATIVE DATA SOURCES
# ═════════════════════════════════════════════════════════════════════

class TestAlternativeDataNewSources:
    def test_metaculus_source_name(self):
        from data.alternative_data import MetaculusDataSource
        source = MetaculusDataSource(feed=MagicMock())
        assert source.name == "Metaculus"

    def test_metaculus_source_is_available(self):
        from data.alternative_data import MetaculusDataSource
        source = MetaculusDataSource(feed=MagicMock())
        assert source.is_available() is True

    def test_manifold_source_name(self):
        from data.alternative_data import ManifoldDataSource
        source = ManifoldDataSource(feed=MagicMock())
        assert source.name == "Manifold"

    def test_manifold_source_is_available(self):
        from data.alternative_data import ManifoldDataSource
        source = ManifoldDataSource(feed=MagicMock())
        assert source.is_available() is True

    def test_manifold_get_feed(self):
        from data.alternative_data import ManifoldDataSource
        mock_feed = MagicMock()
        source = ManifoldDataSource(feed=mock_feed)
        assert source.get_feed() is mock_feed


# ═════════════════════════════════════════════════════════════════════
# SCHEMAS
# ═════════════════════════════════════════════════════════════════════

class TestNewSchemas:
    def test_market_category_enum(self):
        assert MarketCategory.POLITICS.value == "politics"
        assert MarketCategory.MACRO.value == "macro"

    def test_orderbook_defaults(self):
        ob = Orderbook(market_id="m1", platform="TEST")
        assert ob.bids == []
        assert ob.asks == []
        assert ob.spread == 1.0

    def test_prediction_position(self):
        pos = PredictionPosition(
            platform="BETFAIR", market_id="m1", title="Test",
            direction="YES", shares=100, entry_price=0.5,
            current_price=0.6, cost_usd=50,
            current_value_usd=60, unrealized_pnl_usd=10,
            unrealized_pnl_pct=0.2,
        )
        assert pos.platform == "BETFAIR"
        assert pos.unrealized_pnl_usd == 10

    def test_prediction_fill(self):
        fill = PredictionFill(
            platform="POLYMARKET", fill_id="PM-123",
            market_id="0xm1", direction="YES", side="BUY",
            price=0.65, size_shares=76.92, cost_usd=50.0,
        )
        assert fill.success is True
        assert fill.platform == "POLYMARKET"
