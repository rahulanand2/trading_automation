"""
brain/probability_engine/logical_arbitrage.py — Multi-platform logical arbitrage detection.

Scans ALL connected prediction market platforms via the PredictionMarketAdapter
interface and finds MATHEMATICAL MISPRICINGS across Betfair, Polymarket,
Opinion.Trade, and any other connected platform.

Five types of arbitrage detection:
  1. SUBSET VIOLATION — P(A implies B) but P(B) < P(A)
  2. EXHAUSTIVE SET — Mutually exclusive outcomes don't sum to ~100%
  3. TEMPORAL VIOLATION — Later deadline priced lower than earlier
  4. CROSS-PLATFORM — Same event, different prices on different platforms
  5. CORRELATION VIOLATION — Related events with inconsistent pricing

Plus signal feed divergence detection using Metaculus/Manifold as reference prices.

V2 module — part of the Probability Engine.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

from common.schemas import PredictionMarket
from brain.probability_engine.odds_converter import OddsConverter

log = logging.getLogger("logical_arbitrage")

# ── Platform fee rates ────────────────────────────────────────────────
PLATFORM_FEES = {
    "BETFAIR": 0.05,        # 2-5% on NET WINNINGS (use conservative 5%)
    "POLYMARKET": 0.02,     # 2% winner fee
    "SMARKETS": 0.02,       # 2% commission
    "OPINION_TRADE": 0.01,  # ~1% taker fee
}

# ── Detection thresholds ─────────────────────────────────────────────
# Minimum edge after fees to flag as opportunity
MIN_EDGE_AFTER_FEES = 0.02     # 2 percentage points
# Tolerance for exhaustive set (accounts for spread/fees)
EXHAUSTIVE_SUM_TOLERANCE = 0.04  # ±4% from 1.0
# Minimum spread for cross-platform arb
MIN_CROSS_PLATFORM_SPREAD = 0.05
# Minimum divergence from signal feeds
MIN_SIGNAL_DIVERGENCE = 0.15    # 15 percentage points
# How often to refresh market groups (seconds)
GROUP_CACHE_TTL_S = 1800        # 30 minutes


def _get_platform_fee(platform: str) -> float:
    """Get fee rate for a platform."""
    return PLATFORM_FEES.get(platform.upper(), 0.02)


def _make_opportunity(
    arb_type: str,
    confidence: float,
    markets_involved: list[dict],
    expected_profit_per_dollar: float,
    reasoning: str,
    max_size_usd: float = 500.0,
    urgency: str = "MEDIUM",
    execution_strategy: str = "SINGLE_PLATFORM",
) -> dict:
    """Create a standardised arbitrage opportunity dict."""
    platforms = list(set(m["platform"] for m in markets_involved))
    return {
        "arb_id": str(uuid.uuid4()),
        "arb_type": arb_type,
        "confidence": round(confidence, 3),
        "platforms_involved": platforms,
        "markets_involved": markets_involved,
        "expected_profit_per_dollar": round(expected_profit_per_dollar, 4),
        "max_size_usd": max_size_usd,
        "urgency": urgency,
        "reasoning": reasoning,
        "execution_strategy": execution_strategy,
        "detected_at": datetime.now(timezone.utc).isoformat(),
    }


def _market_to_dict(market: PredictionMarket, side: str = "BUY_YES") -> dict:
    """Convert PredictionMarket to opportunity market dict."""
    return {
        "platform": market.platform,
        "market_id": market.market_id,
        "description": market.title,
        "side": side,
        "price": market.yes_price,
        "implied_probability": market.yes_price,
        "platform_fee_rate": _get_platform_fee(market.platform),
    }


# ═════════════════════════════════════════════════════════════════════
# MARKET GROUPING
# ═════════════════════════════════════════════════════════════════════

def _normalise_title(title: str) -> str:
    """Normalise a market title for grouping.

    Strips stop words, punctuation, lowercases, sorts alphabetically
    for order-independent matching.
    """
    if not title:
        return ""
    stop_words = {
        "will", "the", "a", "an", "is", "be", "to", "of", "in",
        "by", "on", "at", "this", "that", "with", "for", "and",
        "or", "not", "it", "its", "do", "does", "did", "has",
        "have", "had", "was", "were", "been", "being", "what",
        "when", "where", "which", "there", "their", "about",
        "before", "after", "above", "below", "more", "than",
    }
    words = []
    for word in title.lower().split():
        cleaned = "".join(c for c in word if c.isalnum())
        if cleaned and cleaned not in stop_words and len(cleaned) > 2:
            words.append(cleaned)
    words.sort()
    return " ".join(words)


def _extract_keywords(title: str) -> set[str]:
    """Extract meaningful keywords from a market title."""
    stop_words = {
        "will", "the", "a", "an", "is", "be", "to", "of", "in",
        "by", "on", "at", "this", "that", "with", "for", "and",
        "or", "not", "it", "its", "do", "does", "did", "has",
        "have", "had", "was", "were", "been", "being",
    }
    words = set()
    for word in title.lower().split():
        cleaned = "".join(c for c in word if c.isalnum())
        if cleaned and cleaned not in stop_words and len(cleaned) > 3:
            words.add(cleaned)
    return words


def group_markets_by_topic(markets: list[PredictionMarket]) -> list[list[PredictionMarket]]:
    """Group markets by topic using keyword overlap.

    Markets sharing 2+ non-trivial keywords are grouped together.
    This is the fast, keyword-based grouping (no API calls).

    Args:
        markets: All markets from all platforms.

    Returns:
        List of groups, each group is a list of related markets.
    """
    # First pass: group by normalised title (exact match after normalisation)
    title_groups: dict[str, list[PredictionMarket]] = {}
    for m in markets:
        key = _normalise_title(m.title)
        if key:
            title_groups.setdefault(key, []).append(m)

    # Second pass: merge groups that share 2+ keywords
    group_list = list(title_groups.values())
    merged = _merge_overlapping_groups(group_list)

    # Filter out singleton groups (no comparison possible within group)
    return [g for g in merged if len(g) >= 2]


def _merge_overlapping_groups(
    groups: list[list[PredictionMarket]],
) -> list[list[PredictionMarket]]:
    """Merge groups that share significant keyword overlap."""
    if len(groups) <= 1:
        return groups

    # Build keyword sets per group
    group_keywords = []
    for group in groups:
        kws = set()
        for m in group:
            kws |= _extract_keywords(m.title)
        group_keywords.append(kws)

    # Simple pairwise merge if overlap >= 2 keywords
    merged_flags = [False] * len(groups)
    result = []

    for i in range(len(groups)):
        if merged_flags[i]:
            continue
        current = list(groups[i])
        current_kws = set(group_keywords[i])

        for j in range(i + 1, len(groups)):
            if merged_flags[j]:
                continue
            overlap = current_kws & group_keywords[j]
            if len(overlap) >= 2:
                current.extend(groups[j])
                current_kws |= group_keywords[j]
                merged_flags[j] = True

        result.append(current)

    return result


# ═════════════════════════════════════════════════════════════════════
# ARBITRAGE DETECTORS
# ═════════════════════════════════════════════════════════════════════

def detect_subset_violations(
    market_groups: list[list[PredictionMarket]],
    known_subsets: Optional[dict[str, str]] = None,
) -> list[dict]:
    """TYPE 1 — Detect subset violations within market groups.

    If event A logically implies event B, then P(B) MUST be >= P(A).
    Example: "Trump wins" implies "Republican wins", so
    P(Republican) >= P(Trump).

    Args:
        market_groups: Groups of related markets.
        known_subsets: Pre-computed subset relationships
            {market_id_specific: market_id_general}.

    Returns:
        List of arbitrage opportunity dicts.
    """
    if not known_subsets:
        return []

    opportunities = []
    # Build a flat lookup of all markets
    all_markets: dict[str, PredictionMarket] = {}
    for group in market_groups:
        for m in group:
            all_markets[m.market_id] = m

    for specific_id, general_id in known_subsets.items():
        specific = all_markets.get(specific_id)
        general = all_markets.get(general_id)
        if not specific or not general:
            continue

        # specific implies general → P(general) must be >= P(specific)
        if general.yes_price < specific.yes_price:
            violation_size = specific.yes_price - general.yes_price
            fee = _get_platform_fee(general.platform)
            profit = violation_size - fee

            if profit > MIN_EDGE_AFTER_FEES:
                opportunities.append(_make_opportunity(
                    arb_type="SUBSET",
                    confidence=0.95,
                    markets_involved=[
                        _market_to_dict(general, side="BUY_YES"),
                        _market_to_dict(specific, side="REFERENCE"),
                    ],
                    expected_profit_per_dollar=profit,
                    reasoning=(
                        f'"{specific.title}" (P={specific.yes_price:.2%}) implies '
                        f'"{general.title}" (P={general.yes_price:.2%}). '
                        f"P(general) must be >= P(specific) but {general.yes_price:.2%} < "
                        f"{specific.yes_price:.2%}. Violation = {violation_size:.2%}."
                    ),
                    urgency="HIGH",
                    execution_strategy=(
                        "SIMULTANEOUS" if specific.platform != general.platform
                        else "SINGLE_PLATFORM"
                    ),
                ))

    return opportunities


def detect_exhaustive_violations(
    market_groups: list[list[PredictionMarket]],
    exhaustive_sets: Optional[list[list[str]]] = None,
) -> list[dict]:
    """TYPE 2 — Detect exhaustive set violations.

    Mutually exclusive, collectively exhaustive outcomes MUST sum to ~100%.
    Deviation beyond fees indicates mispricing.

    For Betfair: overround is normal (exchange margin). Arb exists when
    overround EXCEEDS the commission rate + spread.
    For Polymarket: sum of YES prices should equal ~$1.00.

    Args:
        market_groups: Groups of related markets.
        exhaustive_sets: Known sets of mutually exclusive market IDs.

    Returns:
        List of arbitrage opportunity dicts.
    """
    if not exhaustive_sets:
        return []

    # Build flat lookup
    all_markets: dict[str, PredictionMarket] = {}
    for group in market_groups:
        for m in group:
            all_markets[m.market_id] = m

    opportunities = []
    for market_ids in exhaustive_sets:
        markets = [all_markets[mid] for mid in market_ids if mid in all_markets]
        if len(markets) < 2:
            continue

        probs = [m.yes_price for m in markets]
        overround = OddsConverter.calculate_overround(probs)

        # Determine the max platform fee in this set
        max_fee = max(_get_platform_fee(m.platform) for m in markets)

        if overround > 1.0 + EXHAUSTIVE_SUM_TOLERANCE:
            # Prices sum too high — sell the most overpriced
            excess = overround - 1.0
            profit = excess - max_fee
            if profit > MIN_EDGE_AFTER_FEES:
                # Find the most overpriced selection
                overpriced = max(markets, key=lambda m: m.yes_price)
                opportunities.append(_make_opportunity(
                    arb_type="EXHAUSTIVE",
                    confidence=0.90,
                    markets_involved=[_market_to_dict(m) for m in markets],
                    expected_profit_per_dollar=profit,
                    reasoning=(
                        f"Exhaustive set sums to {overround:.2%} (should be ~100%). "
                        f"Excess = {excess:.2%}. Most overpriced: "
                        f'"{overpriced.title}" at {overpriced.yes_price:.2%}.'
                    ),
                    urgency="MEDIUM",
                ))

        elif overround < 1.0 - EXHAUSTIVE_SUM_TOLERANCE:
            # Prices sum too low — buy all outcomes cheaply
            shortfall = 1.0 - overround
            profit = shortfall - max_fee
            if profit > MIN_EDGE_AFTER_FEES:
                opportunities.append(_make_opportunity(
                    arb_type="EXHAUSTIVE",
                    confidence=0.90,
                    markets_involved=[
                        _market_to_dict(m, side="BUY_YES") for m in markets
                    ],
                    expected_profit_per_dollar=profit,
                    reasoning=(
                        f"Exhaustive set sums to {overround:.2%} (should be ~100%). "
                        f"Shortfall = {shortfall:.2%}. Buy all outcomes for guaranteed profit."
                    ),
                    urgency="HIGH",
                ))

    return opportunities


def detect_temporal_violations(
    market_groups: list[list[PredictionMarket]],
) -> list[dict]:
    """TYPE 3 — Detect temporal violations within market groups.

    If market A has a LATER deadline than market B for the SAME event,
    then P(A) MUST be >= P(B). A later deadline strictly includes the
    earlier one.

    Example: "BTC > $100K by June" must be >= "BTC > $100K by March".

    Args:
        market_groups: Groups of related markets.

    Returns:
        List of arbitrage opportunity dicts.
    """
    opportunities = []

    for group in market_groups:
        # Filter to markets with resolution dates
        dated = [
            m for m in group
            if m.resolution_date and m.yes_price > 0
        ]
        if len(dated) < 2:
            continue

        # Sort by resolution date ascending
        try:
            dated.sort(key=lambda m: m.resolution_date)
        except (TypeError, ValueError):
            continue

        # Compare each pair: later deadline should have higher probability
        for i in range(len(dated)):
            for j in range(i + 1, len(dated)):
                earlier = dated[i]
                later = dated[j]

                # Only compare if on same platform (cross-platform temporal
                # comparison is handled by TYPE 4)
                if earlier.platform != later.platform:
                    continue

                # Later deadline should have probability >= earlier
                if later.yes_price < earlier.yes_price:
                    violation = earlier.yes_price - later.yes_price
                    fee = _get_platform_fee(later.platform)
                    profit = violation - fee

                    if profit > MIN_EDGE_AFTER_FEES:
                        opportunities.append(_make_opportunity(
                            arb_type="TEMPORAL",
                            confidence=0.95,
                            markets_involved=[
                                _market_to_dict(later, side="BUY_YES"),
                                _market_to_dict(earlier, side="REFERENCE"),
                            ],
                            expected_profit_per_dollar=profit,
                            reasoning=(
                                f'"{later.title}" (later deadline, P={later.yes_price:.2%}) '
                                f'is priced LOWER than "{earlier.title}" '
                                f"(earlier deadline, P={earlier.yes_price:.2%}). "
                                f"Later deadline includes earlier. Violation = {violation:.2%}."
                            ),
                            urgency="HIGH",
                        ))

    return opportunities


def detect_cross_platform_arbitrage(
    market_groups: list[list[PredictionMarket]],
) -> list[dict]:
    """TYPE 4 — Detect cross-platform arbitrage.

    Same event priced differently on different platforms.
    Buy on cheap platform, sell/lay on expensive platform.

    This is the primary UK-specific edge: Betfair vs Polymarket vs
    Opinion.Trade pricing divergences on the same event.

    Args:
        market_groups: Groups of related markets.

    Returns:
        List of arbitrage opportunity dicts.
    """
    opportunities = []

    for group in market_groups:
        # Only relevant if group spans 2+ platforms
        platforms = set(m.platform for m in group)
        if len(platforms) < 2:
            continue

        # Compare all cross-platform pairs
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                m1 = group[i]
                m2 = group[j]

                if m1.platform == m2.platform:
                    continue  # Same platform — not cross-platform

                # Ensure m1 is the cheaper one
                if m1.yes_price > m2.yes_price:
                    m1, m2 = m2, m1

                spread = m2.yes_price - m1.yes_price
                if spread < MIN_CROSS_PLATFORM_SPREAD:
                    continue

                fee_buy = _get_platform_fee(m1.platform)
                fee_sell = _get_platform_fee(m2.platform)
                profit = OddsConverter.calculate_arb_profit(
                    m1.yes_price, m2.yes_price, fee_buy, fee_sell,
                )

                if profit > MIN_EDGE_AFTER_FEES:
                    # Estimate max size from the lower liquidity side
                    max_size = min(
                        m1.liquidity_usd if m1.liquidity_usd > 0 else 500,
                        m2.liquidity_usd if m2.liquidity_usd > 0 else 500,
                        500,  # hard cap per CLAUDE.md risk rules
                    )

                    opportunities.append(_make_opportunity(
                        arb_type="CROSS_PLATFORM",
                        confidence=0.85,
                        markets_involved=[
                            _market_to_dict(m1, side="BUY_YES"),
                            _market_to_dict(m2, side="SELL_YES"),
                        ],
                        expected_profit_per_dollar=profit,
                        reasoning=(
                            f'Same event across platforms: '
                            f'"{m1.title}" on {m1.platform} at {m1.yes_price:.2%} vs '
                            f'"{m2.title}" on {m2.platform} at {m2.yes_price:.2%}. '
                            f"Spread = {spread:.2%}, profit after fees = {profit:.2%}."
                        ),
                        max_size_usd=max_size,
                        urgency="HIGH",
                        execution_strategy="SIMULTANEOUS",
                    ))

    return opportunities


def detect_correlation_violations(
    market_groups: list[list[PredictionMarket]],
    known_correlations: Optional[dict[str, dict]] = None,
) -> list[dict]:
    """TYPE 5 — Detect correlation violations (soft, lower confidence).

    Related markets that should move together but have diverged.
    This is NOT a mathematical certainty — requires judgment.

    Args:
        market_groups: Groups of related markets.
        known_correlations: Pre-computed correlation data:
            {market_id: {"correlated_with": market_id, "direction": "positive"|"negative",
                         "expected_correlation": float}}.

    Returns:
        List of arbitrage opportunity dicts with lower confidence.
    """
    if not known_correlations:
        return []

    all_markets: dict[str, PredictionMarket] = {}
    for group in market_groups:
        for m in group:
            all_markets[m.market_id] = m

    opportunities = []
    for mid, corr_info in known_correlations.items():
        m1 = all_markets.get(mid)
        m2 = all_markets.get(corr_info.get("correlated_with", ""))
        if not m1 or not m2:
            continue

        direction = corr_info.get("direction", "positive")
        expected_corr = corr_info.get("expected_correlation", 0.7)

        if direction == "positive":
            # Both should move same direction. Large divergence = violation.
            divergence = abs(m1.yes_price - m2.yes_price)
        else:
            # Negative correlation: should move opposite.
            divergence = abs(m1.yes_price - (1.0 - m2.yes_price))

        if divergence > 0.15:  # >15pp divergence
            # Lower confidence — this is soft analysis
            profit_estimate = divergence * 0.3  # conservative: capture 30% of divergence
            opportunities.append(_make_opportunity(
                arb_type="CORRELATION",
                confidence=0.50 * expected_corr,  # Scale by expected correlation strength
                markets_involved=[
                    _market_to_dict(m1),
                    _market_to_dict(m2),
                ],
                expected_profit_per_dollar=profit_estimate,
                reasoning=(
                    f"Correlation violation: "
                    f'"{m1.title}" ({m1.yes_price:.2%}) and '
                    f'"{m2.title}" ({m2.yes_price:.2%}) '
                    f"have {direction} correlation (expected r={expected_corr:.2f}) "
                    f"but diverged by {divergence:.2%}."
                ),
                urgency="LOW",
            ))

    return opportunities


def detect_signal_feed_divergence(
    platform_markets: list[PredictionMarket],
    signal_feed_data: list[dict],
) -> list[dict]:
    """Detect divergence between tradeable platform prices and signal feeds.

    Compares Metaculus/Manifold probability estimates against tradeable
    platform prices. Signal feeds can't be traded but serve as
    "reference prices" to identify which platform is mispriced.

    Args:
        platform_markets: Markets from tradeable platforms.
        signal_feed_data: Probability data from Metaculus/Manifold.
            Each dict: {title, probability, source, num_forecasters}.

    Returns:
        List of arbitrage opportunity dicts.
    """
    if not signal_feed_data or not platform_markets:
        return []

    opportunities = []

    for signal in signal_feed_data:
        signal_title = signal.get("title", "")
        signal_prob = signal.get("probability", 0.5)
        signal_source = signal.get("source", "unknown")
        num_forecasters = signal.get("num_forecasters", 0)

        if not signal_title or signal_prob <= 0:
            continue

        signal_keywords = _extract_keywords(signal_title)
        if not signal_keywords:
            continue

        # Find matching platform markets
        for market in platform_markets:
            market_keywords = _extract_keywords(market.title)
            overlap = signal_keywords & market_keywords
            if len(overlap) < 2:
                continue  # Not enough keyword match

            divergence = abs(signal_prob - market.yes_price)
            if divergence < MIN_SIGNAL_DIVERGENCE:
                continue

            # Determine direction
            if signal_prob > market.yes_price:
                side = "BUY_YES"
                reasoning_dir = "underpriced"
            else:
                side = "BUY_NO"
                reasoning_dir = "overpriced"

            # Scale confidence by number of forecasters
            base_confidence = 0.45
            if num_forecasters > 100:
                base_confidence = 0.55
            if num_forecasters > 500:
                base_confidence = 0.65

            fee = _get_platform_fee(market.platform)
            profit_estimate = divergence * 0.4 - fee  # Conservative: capture 40%

            if profit_estimate > MIN_EDGE_AFTER_FEES:
                market_dict = _market_to_dict(market, side=side)
                signal_dict = {
                    "platform": signal_source.upper(),
                    "market_id": str(signal.get("id", "")),
                    "description": signal_title,
                    "side": "REFERENCE",
                    "price": signal_prob,
                    "implied_probability": signal_prob,
                    "platform_fee_rate": 0.0,
                }
                opportunities.append(_make_opportunity(
                    arb_type="SIGNAL_DIVERGENCE",
                    confidence=base_confidence,
                    markets_involved=[market_dict, signal_dict],
                    expected_profit_per_dollar=profit_estimate,
                    reasoning=(
                        f"{signal_source} estimates {signal_prob:.2%} "
                        f"({num_forecasters} forecasters) but {market.platform} "
                        f"prices at {market.yes_price:.2%}. "
                        f"Divergence = {divergence:.2%}. Market appears {reasoning_dir}."
                    ),
                    urgency="LOW",
                ))

    return opportunities


# ═════════════════════════════════════════════════════════════════════
# MAIN SCANNER
# ═════════════════════════════════════════════════════════════════════

class LogicalArbitrageScanner:
    """Multi-platform logical arbitrage scanner.

    Scans ALL connected prediction market platforms for mathematical
    mispricings and cross-platform arbitrage opportunities.

    Usage:
        from connectors.prediction_markets.market_aggregator import PredictionMarketAggregator
        aggregator = PredictionMarketAggregator([betfair, polymarket, opinion])
        scanner = LogicalArbitrageScanner(aggregator)
        opportunities = await scanner.run_scan()
    """

    def __init__(
        self,
        aggregator,
        known_subsets: Optional[dict[str, str]] = None,
        exhaustive_sets: Optional[list[list[str]]] = None,
        known_correlations: Optional[dict[str, dict]] = None,
        signal_feeds: Optional[list] = None,
    ):
        """
        Args:
            aggregator: PredictionMarketAggregator with connected adapters.
            known_subsets: Subset relationships {specific_id: general_id}.
            exhaustive_sets: Lists of mutually exclusive market ID sets.
            known_correlations: Correlation data for soft analysis.
            signal_feeds: List of signal feed objects (Metaculus, Manifold).
        """
        self.aggregator = aggregator
        self.known_subsets = known_subsets or {}
        self.exhaustive_sets = exhaustive_sets or []
        self.known_correlations = known_correlations or {}
        self.signal_feeds = signal_feeds or []

        # Cache
        self._market_groups: list[list[PredictionMarket]] = []
        self._all_markets: list[PredictionMarket] = []
        self._last_group_time = 0.0
        self._scan_count = 0

    async def run_scan(self) -> list[dict]:
        """Run full arbitrage scan across ALL platforms.

        Fetches markets, groups them, runs all 5 detection types + signal
        feed divergence, ranks by confidence and profit.

        Returns:
            List of arbitrage opportunity dicts, ranked by
            (confidence, expected_profit) descending.
        """
        self._scan_count += 1
        log.info(f"Arbitrage scan #{self._scan_count} starting...")

        # Fetch all markets
        self._all_markets = await self.aggregator.get_all_markets()
        log.info(f"Fetched {len(self._all_markets)} markets across "
                 f"{len(self.aggregator.platforms)} platforms")

        # Group markets (use cache if fresh)
        now = time.monotonic()
        if now - self._last_group_time > GROUP_CACHE_TTL_S or not self._market_groups:
            self._market_groups = group_markets_by_topic(self._all_markets)
            self._last_group_time = now
            log.info(f"Grouped into {len(self._market_groups)} topic clusters")

        # Run all detectors
        opportunities: list[dict] = []

        subset = detect_subset_violations(self._market_groups, self.known_subsets)
        log.info(f"  Subset violations: {len(subset)}")
        opportunities.extend(subset)

        exhaustive = detect_exhaustive_violations(self._market_groups, self.exhaustive_sets)
        log.info(f"  Exhaustive violations: {len(exhaustive)}")
        opportunities.extend(exhaustive)

        temporal = detect_temporal_violations(self._market_groups)
        log.info(f"  Temporal violations: {len(temporal)}")
        opportunities.extend(temporal)

        cross_plat = detect_cross_platform_arbitrage(self._market_groups)
        log.info(f"  Cross-platform arbs: {len(cross_plat)}")
        opportunities.extend(cross_plat)

        correlation = detect_correlation_violations(
            self._market_groups, self.known_correlations,
        )
        log.info(f"  Correlation violations: {len(correlation)}")
        opportunities.extend(correlation)

        # Signal feed divergence
        signal_data = await self._fetch_signal_feed_data()
        if signal_data:
            divergence = detect_signal_feed_divergence(
                self._all_markets, signal_data,
            )
            log.info(f"  Signal feed divergences: {len(divergence)}")
            opportunities.extend(divergence)

        # Rank: mathematical certainties first, then cross-platform, then soft
        TYPE_PRIORITY = {
            "SUBSET": 6,
            "EXHAUSTIVE": 5,
            "TEMPORAL": 4,
            "CROSS_PLATFORM": 3,
            "SIGNAL_DIVERGENCE": 2,
            "CORRELATION": 1,
        }
        opportunities.sort(
            key=lambda x: (
                TYPE_PRIORITY.get(x["arb_type"], 0),
                x["confidence"],
                x["expected_profit_per_dollar"],
            ),
            reverse=True,
        )

        log.info(f"Scan #{self._scan_count} complete: {len(opportunities)} opportunities found")
        return opportunities

    async def _fetch_signal_feed_data(self) -> list[dict]:
        """Fetch probability data from all signal feeds."""
        all_signals = []
        for feed in self.signal_feeds:
            try:
                if hasattr(feed, "get_forecasts"):
                    data = await feed.get_forecasts(limit=50)
                elif hasattr(feed, "get_markets"):
                    data = await feed.get_markets(limit=50)
                else:
                    continue
                all_signals.extend(data)
            except Exception as e:
                log.debug(f"Signal feed {getattr(feed, 'name', '?')} failed: {e}")
        return all_signals

    @property
    def scan_count(self) -> int:
        return self._scan_count

    @property
    def market_group_count(self) -> int:
        return len(self._market_groups)

    @property
    def total_markets(self) -> int:
        return len(self._all_markets)
