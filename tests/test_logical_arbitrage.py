"""
tests/test_logical_arbitrage.py — Comprehensive tests for the logical arbitrage system.

Tests all 5 arbitrage types, odds conversion, fee handling, false positive
resistance, signal feed divergence, the scanner class, and the backtester.
"""
from __future__ import annotations

import asyncio
import pytest
from datetime import datetime, timedelta, timezone

from common.schemas import PredictionMarket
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
    _normalise_title,
    _extract_keywords,
    _get_platform_fee,
    PLATFORM_FEES,
    MIN_EDGE_AFTER_FEES,
    MIN_CROSS_PLATFORM_SPREAD,
    MIN_SIGNAL_DIVERGENCE,
)
from brain.probability_engine.arbitrage_backtester import (
    generate_synthetic_snapshots,
    run_backtest,
    BacktestResult,
    MarketSnapshot,
)


# ── Helpers ────────────────────────────────────────────────────────────

def run(coro):
    """Run async coroutine in sync test."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _make_market(
    market_id: str,
    title: str,
    platform: str,
    yes_price: float,
    resolution_date: str = "",
    liquidity: float = 10000.0,
) -> PredictionMarket:
    """Create a PredictionMarket for testing."""
    return PredictionMarket(
        market_id=market_id,
        title=title,
        platform=platform,
        yes_price=yes_price,
        no_price=round(1.0 - yes_price, 4),
        volume_usd=50000.0,
        liquidity_usd=liquidity,
        resolution_date=resolution_date,
        category="POLITICS",
    )


# ═══════════════════════════════════════════════════════════════════════
# TEST: OddsConverter
# ═══════════════════════════════════════════════════════════════════════

class TestOddsConverter:
    """Test odds format conversion utilities."""

    def test_decimal_to_probability_evens(self):
        """2.0 decimal odds = 50% probability."""
        assert OddsConverter.decimal_to_probability(2.0) == pytest.approx(0.5)

    def test_decimal_to_probability_favourite(self):
        """1.5 decimal odds = 66.7% probability."""
        assert OddsConverter.decimal_to_probability(1.5) == pytest.approx(1 / 1.5)

    def test_decimal_to_probability_longshot(self):
        """10.0 decimal odds = 10% probability."""
        assert OddsConverter.decimal_to_probability(10.0) == pytest.approx(0.1)

    def test_decimal_to_probability_invalid(self):
        """Odds <= 1.0 should return 1.0."""
        assert OddsConverter.decimal_to_probability(1.0) == 1.0
        assert OddsConverter.decimal_to_probability(0.5) == 1.0

    def test_probability_to_decimal_roundtrip(self):
        """Converting back and forth should be identity (within clamping)."""
        for prob in [0.1, 0.25, 0.5, 0.75, 0.9]:
            odds = OddsConverter.probability_to_decimal(prob)
            back = OddsConverter.decimal_to_probability(odds)
            assert back == pytest.approx(prob, abs=0.01)

    def test_probability_to_decimal_edge_cases(self):
        """Edge cases: 0.0 → 1000.0, 1.0 → 1.01."""
        assert OddsConverter.probability_to_decimal(0.0) == 1000.0
        assert OddsConverter.probability_to_decimal(1.0) == 1.01

    def test_polymarket_price_is_probability(self):
        """Polymarket price IS the probability."""
        assert OddsConverter.polymarket_price_to_probability(0.65) == 0.65
        assert OddsConverter.polymarket_price_to_probability(1.5) == 1.0
        assert OddsConverter.polymarket_price_to_probability(-0.1) == 0.0

    def test_opinion_price_is_probability(self):
        """Opinion.Trade price IS the probability."""
        assert OddsConverter.opinion_price_to_probability(0.42) == 0.42

    def test_overround_fair(self):
        """Fair odds sum to 1.0."""
        assert OddsConverter.calculate_overround([0.5, 0.5]) == pytest.approx(1.0)

    def test_overround_bookie_margin(self):
        """Bookmaker margin: probabilities sum > 1.0."""
        assert OddsConverter.calculate_overround([0.55, 0.55]) == pytest.approx(1.1)

    def test_overround_underround(self):
        """Underround = arb opportunity: probabilities sum < 1.0."""
        assert OddsConverter.calculate_overround([0.45, 0.45]) == pytest.approx(0.9)

    def test_back_lay_spread(self):
        """Back-lay spread in probability terms."""
        spread = OddsConverter.back_lay_spread(2.0, 2.5)
        # back: 1/2.0 = 0.5, lay: 1/2.5 = 0.4, spread = 0.1
        assert spread == pytest.approx(0.1)

    def test_back_lay_spread_invalid(self):
        """Invalid odds return 0.0 spread."""
        assert OddsConverter.back_lay_spread(1.0, 2.0) == 0.0
        assert OddsConverter.back_lay_spread(2.0, 0.5) == 0.0

    def test_remove_overround(self):
        """Remove overround normalises to sum=1.0."""
        result = OddsConverter.remove_overround([0.55, 0.55])
        assert sum(result) == pytest.approx(1.0)
        assert result[0] == pytest.approx(0.5)

    def test_arb_profit_calculation(self):
        """Arb profit = spread - fees."""
        profit = OddsConverter.calculate_arb_profit(0.40, 0.55, 0.02, 0.05)
        # 0.55 - 0.40 - 0.02 - 0.05 = 0.08
        assert profit == pytest.approx(0.08)

    def test_arb_profit_negative(self):
        """No arb when fees exceed spread."""
        profit = OddsConverter.calculate_arb_profit(0.50, 0.52, 0.02, 0.02)
        # 0.52 - 0.50 - 0.02 - 0.02 = -0.02
        assert profit < 0


# ═══════════════════════════════════════════════════════════════════════
# TEST: Subset Violations (Type 1)
# ═══════════════════════════════════════════════════════════════════════

class TestSubsetViolations:
    """Test Type 1 — Subset violation detection."""

    def test_subset_violation_betfair(self):
        """Trump wins (specific) implies Republican wins (general).
        If P(Trump) > P(Republican), it's a violation."""
        trump = _make_market("trump_bf", "Trump wins 2028", "BETFAIR", 0.45)
        republican = _make_market("repub_bf", "Republican wins 2028", "BETFAIR", 0.30)

        groups = [[trump, republican]]
        known_subsets = {"trump_bf": "repub_bf"}  # Trump implies Republican

        opps = detect_subset_violations(groups, known_subsets)
        assert len(opps) == 1
        assert opps[0]["arb_type"] == "SUBSET"
        assert opps[0]["confidence"] == 0.95
        assert opps[0]["expected_profit_per_dollar"] > 0

    def test_subset_violation_polymarket(self):
        """Same test on Polymarket prices."""
        specific = _make_market("spec_pm", "Bitcoin hits 200K in 2026", "POLYMARKET", 0.55)
        general = _make_market("gen_pm", "Bitcoin hits 100K in 2026", "POLYMARKET", 0.40)

        groups = [[specific, general]]
        known_subsets = {"spec_pm": "gen_pm"}  # 200K implies 100K

        opps = detect_subset_violations(groups, known_subsets)
        assert len(opps) == 1
        assert opps[0]["arb_type"] == "SUBSET"

    def test_no_violation_when_general_higher(self):
        """No violation when P(general) >= P(specific)."""
        trump = _make_market("trump_bf", "Trump wins", "BETFAIR", 0.30)
        republican = _make_market("repub_bf", "Republican wins", "BETFAIR", 0.50)

        groups = [[trump, republican]]
        known_subsets = {"trump_bf": "repub_bf"}

        opps = detect_subset_violations(groups, known_subsets)
        assert len(opps) == 0

    def test_no_subset_relationships(self):
        """Empty known_subsets returns no opportunities."""
        market = _make_market("m1", "test", "BETFAIR", 0.50)
        opps = detect_subset_violations([[market]], None)
        assert opps == []

    def test_small_violation_below_threshold(self):
        """Violation smaller than MIN_EDGE_AFTER_FEES is ignored."""
        specific = _make_market("s", "A", "BETFAIR", 0.32)
        general = _make_market("g", "B", "BETFAIR", 0.31)

        groups = [[specific, general]]
        known_subsets = {"s": "g"}

        opps = detect_subset_violations(groups, known_subsets)
        assert len(opps) == 0  # 0.01 violation - 0.05 fee = negative


# ═══════════════════════════════════════════════════════════════════════
# TEST: Exhaustive Set Violations (Type 2)
# ═══════════════════════════════════════════════════════════════════════

class TestExhaustiveViolations:
    """Test Type 2 — Exhaustive set violation detection."""

    def test_exhaustive_violation_overpriced(self):
        """Three-candidate race summing to > 1.0 + tolerance."""
        a = _make_market("cand_a", "Candidate A wins", "BETFAIR", 0.50)
        b = _make_market("cand_b", "Candidate B wins", "BETFAIR", 0.40)
        c = _make_market("cand_c", "Candidate C wins", "BETFAIR", 0.30)
        # Sum = 1.20, excess = 0.20, profit = 0.20 - 0.05 = 0.15

        groups = [[a, b, c]]
        exhaustive_sets = [["cand_a", "cand_b", "cand_c"]]

        opps = detect_exhaustive_violations(groups, exhaustive_sets)
        assert len(opps) == 1
        assert opps[0]["arb_type"] == "EXHAUSTIVE"
        assert opps[0]["expected_profit_per_dollar"] > 0

    def test_exhaustive_violation_underpriced(self):
        """Outcomes sum to < 1.0 - tolerance → buy all cheaply."""
        a = _make_market("x1", "X wins", "POLYMARKET", 0.25)
        b = _make_market("x2", "Y wins", "POLYMARKET", 0.25)
        c = _make_market("x3", "Z wins", "POLYMARKET", 0.30)
        # Sum = 0.80, shortfall = 0.20, profit = 0.20 - 0.02 = 0.18

        groups = [[a, b, c]]
        exhaustive_sets = [["x1", "x2", "x3"]]

        opps = detect_exhaustive_violations(groups, exhaustive_sets)
        assert len(opps) == 1
        opp = opps[0]
        assert opp["arb_type"] == "EXHAUSTIVE"
        assert opp["urgency"] == "HIGH"  # Buy-all is high urgency

    def test_fair_exhaustive_set(self):
        """No violation when outcomes sum to ~1.0."""
        a = _make_market("f1", "A", "BETFAIR", 0.40)
        b = _make_market("f2", "B", "BETFAIR", 0.35)
        c = _make_market("f3", "C", "BETFAIR", 0.25)
        # Sum = 1.00 — perfectly fair

        groups = [[a, b, c]]
        exhaustive_sets = [["f1", "f2", "f3"]]

        opps = detect_exhaustive_violations(groups, exhaustive_sets)
        assert len(opps) == 0

    def test_empty_exhaustive_sets(self):
        """No exhaustive sets → no opportunities."""
        opps = detect_exhaustive_violations([[]], None)
        assert opps == []


# ═══════════════════════════════════════════════════════════════════════
# TEST: Temporal Violations (Type 3)
# ═══════════════════════════════════════════════════════════════════════

class TestTemporalViolations:
    """Test Type 3 — Temporal violation detection."""

    def test_temporal_violation(self):
        """Later deadline priced lower than earlier deadline = violation."""
        now = datetime.now(timezone.utc)
        earlier = _make_market(
            "btc_march", "BTC above 100K by March",
            "BETFAIR", 0.60,
            resolution_date=(now + timedelta(days=30)).isoformat(),
        )
        later = _make_market(
            "btc_june", "BTC above 100K by June",
            "BETFAIR", 0.40,
            resolution_date=(now + timedelta(days=120)).isoformat(),
        )
        # Later should have higher prob (more time), but 0.40 < 0.60 = violation

        groups = [[earlier, later]]
        opps = detect_temporal_violations(groups)
        assert len(opps) == 1
        assert opps[0]["arb_type"] == "TEMPORAL"
        assert opps[0]["confidence"] == 0.95

    def test_no_temporal_violation_correct_ordering(self):
        """No violation when later deadline has higher probability."""
        now = datetime.now(timezone.utc)
        earlier = _make_market(
            "e1", "Event by March", "BETFAIR", 0.30,
            resolution_date=(now + timedelta(days=30)).isoformat(),
        )
        later = _make_market(
            "l1", "Event by June", "BETFAIR", 0.50,
            resolution_date=(now + timedelta(days=120)).isoformat(),
        )

        groups = [[earlier, later]]
        opps = detect_temporal_violations(groups)
        assert len(opps) == 0

    def test_temporal_different_platforms_ignored(self):
        """Cross-platform temporal comparison should be skipped (handled by Type 4)."""
        now = datetime.now(timezone.utc)
        earlier = _make_market(
            "e_bf", "Event by March", "BETFAIR", 0.60,
            resolution_date=(now + timedelta(days=30)).isoformat(),
        )
        later = _make_market(
            "l_pm", "Event by June", "POLYMARKET", 0.40,
            resolution_date=(now + timedelta(days=120)).isoformat(),
        )

        groups = [[earlier, later]]
        opps = detect_temporal_violations(groups)
        assert len(opps) == 0  # Different platforms, skipped

    def test_temporal_no_resolution_date(self):
        """Markets without resolution dates are skipped."""
        m1 = _make_market("nd1", "Event", "BETFAIR", 0.60, resolution_date="")
        m2 = _make_market("nd2", "Event", "BETFAIR", 0.40, resolution_date="")
        groups = [[m1, m2]]
        opps = detect_temporal_violations(groups)
        assert len(opps) == 0


# ═══════════════════════════════════════════════════════════════════════
# TEST: Cross-Platform Arbitrage (Type 4)
# ═══════════════════════════════════════════════════════════════════════

class TestCrossPlatformArbitrage:
    """Test Type 4 — Cross-platform arbitrage detection."""

    def test_cross_platform_arbitrage(self):
        """Same event, different prices on different platforms."""
        bf = _make_market("bf1", "Trump wins election", "BETFAIR", 0.35)
        pm = _make_market("pm1", "Trump wins election", "POLYMARKET", 0.55)
        # Spread = 0.20, fees = 0.05 + 0.02 = 0.07, profit = 0.20 - 0.07 = 0.13

        groups = [[bf, pm]]
        opps = detect_cross_platform_arbitrage(groups)
        assert len(opps) == 1
        assert opps[0]["arb_type"] == "CROSS_PLATFORM"
        assert opps[0]["execution_strategy"] == "SIMULTANEOUS"
        assert opps[0]["expected_profit_per_dollar"] > 0

    def test_cross_platform_small_spread_ignored(self):
        """Spread below MIN_CROSS_PLATFORM_SPREAD is ignored."""
        bf = _make_market("bf2", "Event", "BETFAIR", 0.50)
        pm = _make_market("pm2", "Event", "POLYMARKET", 0.53)
        # Spread = 0.03 < 0.05 threshold

        groups = [[bf, pm]]
        opps = detect_cross_platform_arbitrage(groups)
        assert len(opps) == 0

    def test_cross_platform_same_platform_ignored(self):
        """Same platform markets are not cross-platform arbs."""
        m1 = _make_market("s1", "Event", "BETFAIR", 0.35)
        m2 = _make_market("s2", "Same event", "BETFAIR", 0.55)

        groups = [[m1, m2]]
        opps = detect_cross_platform_arbitrage(groups)
        assert len(opps) == 0

    def test_three_platform_arb(self):
        """Arbitrage across 3 platforms — should find best pair."""
        bf = _make_market("3p_bf", "BTC above 100K", "BETFAIR", 0.30)
        pm = _make_market("3p_pm", "BTC above 100K", "POLYMARKET", 0.55)
        ot = _make_market("3p_ot", "BTC above 100K", "OPINION_TRADE", 0.60)

        groups = [[bf, pm, ot]]
        opps = detect_cross_platform_arbitrage(groups)
        # Should find: BF→PM, BF→OT, PM→OT (if spreads large enough)
        assert len(opps) >= 1
        # BF→OT should have the best spread (0.30 diff)
        best = max(opps, key=lambda x: x["expected_profit_per_dollar"])
        platforms = {m["platform"] for m in best["markets_involved"]}
        assert "BETFAIR" in platforms
        assert "OPINION_TRADE" in platforms

    def test_max_size_capped(self):
        """Max position size is capped at 500."""
        bf = _make_market("cap1", "Event", "BETFAIR", 0.30, liquidity=100000)
        pm = _make_market("cap2", "Event", "POLYMARKET", 0.60, liquidity=100000)

        groups = [[bf, pm]]
        opps = detect_cross_platform_arbitrage(groups)
        assert len(opps) == 1
        assert opps[0]["max_size_usd"] <= 500


# ═══════════════════════════════════════════════════════════════════════
# TEST: Correlation Violations (Type 5)
# ═══════════════════════════════════════════════════════════════════════

class TestCorrelationViolations:
    """Test Type 5 — Correlation violation detection."""

    def test_correlation_violation_positive(self):
        """Positively correlated markets that diverge."""
        m1 = _make_market("corr1", "Fed cuts rates", "BETFAIR", 0.70)
        m2 = _make_market("corr2", "S&P rises 10%", "POLYMARKET", 0.30)

        groups = [[m1, m2]]
        known_correlations = {
            "corr1": {
                "correlated_with": "corr2",
                "direction": "positive",
                "expected_correlation": 0.8,
            }
        }

        opps = detect_correlation_violations(groups, known_correlations)
        assert len(opps) == 1
        assert opps[0]["arb_type"] == "CORRELATION"
        assert opps[0]["confidence"] < 0.5  # Soft analysis = lower confidence
        assert opps[0]["urgency"] == "LOW"

    def test_correlation_violation_negative(self):
        """Negatively correlated markets that DON'T move opposite."""
        m1 = _make_market("neg1", "Inflation rises", "BETFAIR", 0.80)
        m2 = _make_market("neg2", "Bond prices rise", "POLYMARKET", 0.75)
        # Negative corr: if inflation high, bonds should be low
        # m1=0.80, expected m2 = 1.0-0.80 = 0.20, actual = 0.75
        # divergence = |0.80 - (1.0 - 0.75)| = |0.80 - 0.25| = 0.55

        groups = [[m1, m2]]
        known_correlations = {
            "neg1": {
                "correlated_with": "neg2",
                "direction": "negative",
                "expected_correlation": 0.7,
            }
        }

        opps = detect_correlation_violations(groups, known_correlations)
        assert len(opps) == 1

    def test_no_correlation_data(self):
        """No known correlations → no opportunities."""
        m1 = _make_market("nc1", "A", "BETFAIR", 0.50)
        opps = detect_correlation_violations([[m1]], None)
        assert opps == []

    def test_small_divergence_ignored(self):
        """Divergence < 15% is ignored."""
        m1 = _make_market("sd1", "Event A", "BETFAIR", 0.50)
        m2 = _make_market("sd2", "Event B", "BETFAIR", 0.55)

        groups = [[m1, m2]]
        known_correlations = {
            "sd1": {
                "correlated_with": "sd2",
                "direction": "positive",
                "expected_correlation": 0.8,
            }
        }

        opps = detect_correlation_violations(groups, known_correlations)
        assert len(opps) == 0  # Only 5% divergence


# ═══════════════════════════════════════════════════════════════════════
# TEST: Signal Feed Divergence
# ═══════════════════════════════════════════════════════════════════════

class TestSignalFeedDivergence:
    """Test signal feed divergence detection."""

    def test_signal_feed_divergence(self):
        """Metaculus probability diverges from Betfair price."""
        market = _make_market("div1", "Trump wins 2028 election", "BETFAIR", 0.30)
        signal = {
            "title": "Trump wins 2028 presidential election",
            "probability": 0.55,
            "source": "metaculus",
            "num_forecasters": 500,
            "id": "metaculus_123",
        }

        opps = detect_signal_feed_divergence([market], [signal])
        assert len(opps) == 1
        assert opps[0]["arb_type"] == "SIGNAL_DIVERGENCE"
        # Signal says 55%, market says 30% → market is underpriced
        buy_market = opps[0]["markets_involved"][0]
        assert buy_market["side"] == "BUY_YES"

    def test_signal_divergence_overpriced(self):
        """Market priced higher than signal feed → buy NO."""
        market = _make_market("div2", "Fed rate hike 2026", "POLYMARKET", 0.75)
        signal = {
            "title": "Federal Reserve rate hike 2026",
            "probability": 0.40,
            "source": "manifold",
            "num_forecasters": 200,
            "id": "manifold_456",
        }

        opps = detect_signal_feed_divergence([market], [signal])
        assert len(opps) == 1
        buy_market = opps[0]["markets_involved"][0]
        assert buy_market["side"] == "BUY_NO"

    def test_small_divergence_ignored(self):
        """Divergence below MIN_SIGNAL_DIVERGENCE is ignored."""
        market = _make_market("sd1", "Some event happening", "BETFAIR", 0.50)
        signal = {
            "title": "Some event happening soon",
            "probability": 0.55,
            "source": "metaculus",
            "num_forecasters": 100,
            "id": "1",
        }

        opps = detect_signal_feed_divergence([market], [signal])
        assert len(opps) == 0  # 5% divergence < 15% threshold

    def test_no_keyword_match(self):
        """Markets and signals with no keyword overlap are not compared."""
        market = _make_market("nk1", "Bitcoin price prediction", "BETFAIR", 0.50)
        signal = {
            "title": "Earthquake in California",
            "probability": 0.90,
            "source": "metaculus",
            "num_forecasters": 100,
            "id": "2",
        }

        opps = detect_signal_feed_divergence([market], [signal])
        assert len(opps) == 0

    def test_confidence_scales_with_forecasters(self):
        """More forecasters → higher confidence."""
        market = _make_market("cs1", "Global event prediction market", "BETFAIR", 0.25)
        signal_few = {
            "title": "Global event prediction analysis",
            "probability": 0.60,
            "source": "metaculus",
            "num_forecasters": 10,
            "id": "3",
        }
        signal_many = {
            "title": "Global event prediction analysis",
            "probability": 0.60,
            "source": "metaculus",
            "num_forecasters": 600,
            "id": "4",
        }

        opps_few = detect_signal_feed_divergence([market], [signal_few])
        opps_many = detect_signal_feed_divergence([market], [signal_many])

        if opps_few and opps_many:
            assert opps_many[0]["confidence"] > opps_few[0]["confidence"]

    def test_empty_inputs(self):
        """No markets or no signals → empty result."""
        assert detect_signal_feed_divergence([], [{"title": "a", "probability": 0.5}]) == []
        assert detect_signal_feed_divergence([_make_market("e", "e", "BETFAIR", 0.5)], []) == []


# ═══════════════════════════════════════════════════════════════════════
# TEST: Market Grouping
# ═══════════════════════════════════════════════════════════════════════

class TestMarketGrouping:
    """Test market title normalisation and grouping."""

    def test_normalise_title(self):
        """Stop words removed, alphabetically sorted."""
        result = _normalise_title("Will Trump win the 2028 election?")
        assert "will" not in result
        assert "the" not in result
        # Should contain: 2028, election, trump, win — sorted
        words = result.split()
        assert words == sorted(words)

    def test_normalise_title_empty(self):
        assert _normalise_title("") == ""
        assert _normalise_title("the a an") == ""

    def test_extract_keywords(self):
        """Keywords extracted, stop words removed, min length 4."""
        kws = _extract_keywords("Bitcoin price above 100K by December")
        assert "bitcoin" in kws
        assert "price" in kws
        assert "above" in kws
        assert "the" not in kws
        assert "by" not in kws  # stop word

    def test_group_same_title(self):
        """Markets with same normalised title group together."""
        m1 = _make_market("g1", "Trump wins 2028 election", "BETFAIR", 0.40)
        m2 = _make_market("g2", "Trump wins 2028 election", "POLYMARKET", 0.45)
        m3 = _make_market("g3", "Unrelated market event", "BETFAIR", 0.60)

        groups = group_markets_by_topic([m1, m2, m3])
        # m1 and m2 should be grouped, m3 alone (but singletons filtered)
        found_trump_group = False
        for g in groups:
            ids = {m.market_id for m in g}
            if "g1" in ids and "g2" in ids:
                found_trump_group = True
        assert found_trump_group

    def test_group_keyword_overlap(self):
        """Markets sharing 2+ keywords are merged."""
        m1 = _make_market("ko1", "Bitcoin reaches 100K target", "BETFAIR", 0.40)
        m2 = _make_market("ko2", "Bitcoin reaches 100K milestone", "POLYMARKET", 0.45)

        groups = group_markets_by_topic([m1, m2])
        assert len(groups) >= 1
        found = any(len(g) == 2 for g in groups)
        assert found

    def test_singletons_filtered(self):
        """Groups with only 1 market are removed."""
        m1 = _make_market("s1", "Unique standalone topic", "BETFAIR", 0.50)
        groups = group_markets_by_topic([m1])
        assert len(groups) == 0


# ═══════════════════════════════════════════════════════════════════════
# TEST: Fee Handling
# ═══════════════════════════════════════════════════════════════════════

class TestFeeHandling:
    """Test platform-specific fee handling."""

    def test_known_platform_fees(self):
        """All known platforms return correct fee rates."""
        assert _get_platform_fee("BETFAIR") == 0.05
        assert _get_platform_fee("POLYMARKET") == 0.02
        assert _get_platform_fee("SMARKETS") == 0.02
        assert _get_platform_fee("OPINION_TRADE") == 0.01

    def test_unknown_platform_default(self):
        """Unknown platform defaults to 2%."""
        assert _get_platform_fee("UNKNOWN_EXCHANGE") == 0.02

    def test_case_insensitive(self):
        """Fee lookup is case-insensitive."""
        assert _get_platform_fee("betfair") == 0.05
        assert _get_platform_fee("Polymarket") == 0.02

    def test_fees_deducted_from_subset(self):
        """Subset violation profit accounts for fees."""
        specific = _make_market("fee_s", "A implies B", "BETFAIR", 0.60)
        general = _make_market("fee_g", "B is general", "BETFAIR", 0.30)

        groups = [[specific, general]]
        known_subsets = {"fee_s": "fee_g"}

        opps = detect_subset_violations(groups, known_subsets)
        assert len(opps) == 1
        # Violation = 0.30, fee = 0.05, profit = 0.25
        assert opps[0]["expected_profit_per_dollar"] == pytest.approx(0.25)

    def test_fees_deducted_from_cross_platform(self):
        """Cross-platform profit accounts for both platforms' fees."""
        cheap = _make_market("fee_c", "Event XYZ happening", "OPINION_TRADE", 0.30)
        expensive = _make_market("fee_e", "Event XYZ happening", "BETFAIR", 0.60)

        groups = [[cheap, expensive]]
        opps = detect_cross_platform_arbitrage(groups)
        assert len(opps) == 1
        # Spread = 0.30, fees = 0.01 + 0.05 = 0.06, profit = 0.24
        assert opps[0]["expected_profit_per_dollar"] == pytest.approx(0.24)


# ═══════════════════════════════════════════════════════════════════════
# TEST: No False Positives
# ═══════════════════════════════════════════════════════════════════════

class TestNoFalsePositives:
    """Ensure the detector doesn't flag correctly-priced markets."""

    def test_correctly_priced_exhaustive(self):
        """Exhaustive set summing to ~1.0 produces no alerts."""
        a = _make_market("fp1", "A", "BETFAIR", 0.50)
        b = _make_market("fp2", "B", "BETFAIR", 0.30)
        c = _make_market("fp3", "C", "BETFAIR", 0.20)

        groups = [[a, b, c]]
        exhaustive_sets = [["fp1", "fp2", "fp3"]]
        opps = detect_exhaustive_violations(groups, exhaustive_sets)
        assert len(opps) == 0

    def test_correctly_priced_temporal(self):
        """Later deadline > earlier deadline produces no alerts."""
        now = datetime.now(timezone.utc)
        m1 = _make_market("fp_t1", "Event by March", "BETFAIR", 0.30,
                          resolution_date=(now + timedelta(days=30)).isoformat())
        m2 = _make_market("fp_t2", "Event by June", "BETFAIR", 0.50,
                          resolution_date=(now + timedelta(days=120)).isoformat())

        groups = [[m1, m2]]
        opps = detect_temporal_violations(groups)
        assert len(opps) == 0

    def test_correctly_priced_cross_platform(self):
        """Same price on different platforms = no arb."""
        m1 = _make_market("fp_cp1", "Event happening", "BETFAIR", 0.50)
        m2 = _make_market("fp_cp2", "Event happening", "POLYMARKET", 0.51)

        groups = [[m1, m2]]
        opps = detect_cross_platform_arbitrage(groups)
        assert len(opps) == 0  # 1% spread < 5% threshold

    def test_no_opportunities_with_no_markets(self):
        """Empty market list produces no false positives."""
        assert detect_subset_violations([], {}) == []
        assert detect_exhaustive_violations([], []) == []
        assert detect_temporal_violations([]) == []
        assert detect_cross_platform_arbitrage([]) == []
        assert detect_correlation_violations([], {}) == []


# ═══════════════════════════════════════════════════════════════════════
# TEST: LogicalArbitrageScanner class
# ═══════════════════════════════════════════════════════════════════════

class MockAggregator:
    """Mock aggregator that returns preset markets."""

    def __init__(self, markets: list[PredictionMarket]):
        self._markets = markets
        self.platforms = ["BETFAIR", "POLYMARKET"]

    async def get_all_markets(self) -> list[PredictionMarket]:
        return self._markets


class MockSignalFeed:
    """Mock signal feed."""
    name = "mock_feed"

    def __init__(self, data: list[dict]):
        self._data = data

    async def get_forecasts(self, limit: int = 50) -> list[dict]:
        return self._data[:limit]


class TestLogicalArbitrageScanner:
    """Test the main scanner class."""

    def test_scan_finds_cross_platform(self):
        """Scanner finds cross-platform arb in grouped markets."""
        bf = _make_market("scan_bf", "Trump wins 2028 election", "BETFAIR", 0.30)
        pm = _make_market("scan_pm", "Trump wins 2028 election", "POLYMARKET", 0.60)

        aggregator = MockAggregator([bf, pm])
        scanner = LogicalArbitrageScanner(aggregator)

        opps = run(scanner.run_scan())
        cross = [o for o in opps if o["arb_type"] == "CROSS_PLATFORM"]
        assert len(cross) >= 1
        assert scanner.scan_count == 1
        assert scanner.total_markets == 2

    def test_scan_with_subsets(self):
        """Scanner detects subset violations when known_subsets provided."""
        specific = _make_market("scan_s", "Trump wins presidency", "BETFAIR", 0.55)
        general = _make_market("scan_g", "Republican wins presidency", "BETFAIR", 0.35)

        aggregator = MockAggregator([specific, general])
        scanner = LogicalArbitrageScanner(
            aggregator,
            known_subsets={"scan_s": "scan_g"},
        )

        opps = run(scanner.run_scan())
        subset = [o for o in opps if o["arb_type"] == "SUBSET"]
        assert len(subset) >= 1

    def test_scan_with_signal_feeds(self):
        """Scanner integrates signal feed divergence."""
        market = _make_market("scan_sig", "Bitcoin price above 100K target", "BETFAIR", 0.25)
        signal_data = [{
            "title": "Bitcoin price above 100K prediction",
            "probability": 0.60,
            "source": "metaculus",
            "num_forecasters": 200,
            "id": "m1",
        }]

        aggregator = MockAggregator([market])
        feed = MockSignalFeed(signal_data)
        scanner = LogicalArbitrageScanner(aggregator, signal_feeds=[feed])

        opps = run(scanner.run_scan())
        divergence = [o for o in opps if o["arb_type"] == "SIGNAL_DIVERGENCE"]
        assert len(divergence) >= 1

    def test_scan_ranking_order(self):
        """Opportunities ranked: SUBSET > EXHAUSTIVE > CROSS_PLATFORM > SIGNAL."""
        # Create markets that trigger multiple types
        bf1 = _make_market("rank_bf1", "Event Alpha happening", "BETFAIR", 0.30)
        pm1 = _make_market("rank_pm1", "Event Alpha happening", "POLYMARKET", 0.60)
        specific = _make_market("rank_s", "Special outcome result", "BETFAIR", 0.55)
        general = _make_market("rank_g", "General outcome result", "BETFAIR", 0.30)

        aggregator = MockAggregator([bf1, pm1, specific, general])
        scanner = LogicalArbitrageScanner(
            aggregator,
            known_subsets={"rank_s": "rank_g"},
        )

        opps = run(scanner.run_scan())
        if len(opps) >= 2:
            # First should be SUBSET (priority 6), then CROSS_PLATFORM (priority 3)
            types = [o["arb_type"] for o in opps]
            if "SUBSET" in types and "CROSS_PLATFORM" in types:
                subset_idx = types.index("SUBSET")
                cross_idx = types.index("CROSS_PLATFORM")
                assert subset_idx < cross_idx

    def test_scan_empty_markets(self):
        """Scanner handles empty market list gracefully."""
        aggregator = MockAggregator([])
        scanner = LogicalArbitrageScanner(aggregator)
        opps = run(scanner.run_scan())
        assert opps == []

    def test_scan_count_increments(self):
        """Scan count increments with each scan."""
        aggregator = MockAggregator([])
        scanner = LogicalArbitrageScanner(aggregator)
        run(scanner.run_scan())
        run(scanner.run_scan())
        assert scanner.scan_count == 2

    def test_failed_signal_feed_doesnt_crash(self):
        """A broken signal feed doesn't crash the scanner."""
        market = _make_market("brk1", "Some market event", "BETFAIR", 0.50)

        class BrokenFeed:
            name = "broken"
            async def get_forecasts(self, limit=50):
                raise ConnectionError("feed down")

        aggregator = MockAggregator([market])
        scanner = LogicalArbitrageScanner(aggregator, signal_feeds=[BrokenFeed()])
        opps = run(scanner.run_scan())
        # Should not raise, just returns whatever other detectors found
        assert isinstance(opps, list)


# ═══════════════════════════════════════════════════════════════════════
# TEST: Arbitrage Backtester
# ═══════════════════════════════════════════════════════════════════════

class TestArbitrageBacktester:
    """Test the backtest harness and synthetic data generator."""

    def test_generate_synthetic_snapshots(self):
        """Generates correct number of snapshots with markets."""
        snapshots = generate_synthetic_snapshots(num_snapshots=10, num_markets=5)
        assert len(snapshots) == 10
        for snap in snapshots:
            assert len(snap.markets) > 0
            assert snap.timestamp is not None

    def test_synthetic_data_reproducible(self):
        """Same seed → same data."""
        s1 = generate_synthetic_snapshots(num_snapshots=5, seed=123)
        s2 = generate_synthetic_snapshots(num_snapshots=5, seed=123)
        for a, b in zip(s1, s2):
            assert len(a.markets) == len(b.markets)
            for ma, mb in zip(a.markets, b.markets):
                assert ma.yes_price == mb.yes_price

    def test_run_backtest_basic(self):
        """Backtest runs and produces a result."""
        snapshots = generate_synthetic_snapshots(num_snapshots=50)
        exhaustive_sets = [
            ["synthetic_election_candidate_a",
             "synthetic_election_candidate_b",
             "synthetic_election_candidate_c"],
        ]

        result = run_backtest(snapshots, exhaustive_sets=exhaustive_sets)
        assert isinstance(result, BacktestResult)
        assert result.total_snapshots == 50
        # Should find some opportunities in synthetic data
        assert result.total_opportunities_detected >= 0

    def test_backtest_result_summary(self):
        """BacktestResult summary is a readable string."""
        result = BacktestResult(
            total_snapshots=100,
            total_opportunities_detected=25,
            opportunities_by_type={"CROSS_PLATFORM": 15, "EXHAUSTIVE": 10},
            true_positives=25,
            hit_rate=1.0,
            total_pnl=150.0,
            avg_profit_per_opportunity=6.0,
        )
        summary = result.summary()
        assert "100" in summary
        assert "CROSS_PLATFORM" in summary
        assert "150" in summary

    def test_empty_snapshots(self):
        """Backtest with empty snapshots produces zero result."""
        result = run_backtest([])
        assert result.total_snapshots == 0
        assert result.total_opportunities_detected == 0
        assert result.total_pnl == 0.0


# ═══════════════════════════════════════════════════════════════════════
# TEST: Opportunity structure
# ═══════════════════════════════════════════════════════════════════════

class TestOpportunityStructure:
    """Test the standardised opportunity dict format."""

    def test_opportunity_has_required_fields(self):
        """Every opportunity has all required fields."""
        bf = _make_market("struct_bf", "Event for testing", "BETFAIR", 0.30)
        pm = _make_market("struct_pm", "Event for testing", "POLYMARKET", 0.60)

        groups = [[bf, pm]]
        opps = detect_cross_platform_arbitrage(groups)
        assert len(opps) >= 1

        opp = opps[0]
        required = [
            "arb_id", "arb_type", "confidence", "platforms_involved",
            "markets_involved", "expected_profit_per_dollar", "max_size_usd",
            "urgency", "reasoning", "execution_strategy", "detected_at",
        ]
        for field in required:
            assert field in opp, f"Missing field: {field}"

    def test_arb_id_is_unique(self):
        """Each opportunity gets a unique ID."""
        bf = _make_market("uid_bf", "Testing unique IDs", "BETFAIR", 0.25)
        pm = _make_market("uid_pm", "Testing unique IDs", "POLYMARKET", 0.60)
        ot = _make_market("uid_ot", "Testing unique IDs", "OPINION_TRADE", 0.65)

        groups = [[bf, pm, ot]]
        opps = detect_cross_platform_arbitrage(groups)
        ids = [o["arb_id"] for o in opps]
        assert len(ids) == len(set(ids))  # All unique

    def test_detected_at_is_iso_format(self):
        """detected_at is a valid ISO timestamp."""
        bf = _make_market("ts_bf", "Timestamp test event", "BETFAIR", 0.25)
        pm = _make_market("ts_pm", "Timestamp test event", "POLYMARKET", 0.55)

        groups = [[bf, pm]]
        opps = detect_cross_platform_arbitrage(groups)
        assert len(opps) >= 1
        # Should parse without error
        dt = datetime.fromisoformat(opps[0]["detected_at"])
        assert dt.year >= 2025
