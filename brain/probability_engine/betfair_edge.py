"""
brain/probability_engine/betfair_edge.py — Betfair-specific edge strategies.

Strategies specific to Betfair Exchange that exploit inefficiencies in how
UK betting markets are priced. These are the UK equivalent of Polymarket's
weather/oracle edges.

Five strategy types:
  1. POLITICAL INFORMATION EDGE — Claude-analyzed news vs Betfair political odds
  2. ECONOMIC EVENT EDGE — ML/data models vs Betfair economics markets
  3. IN-PLAY SPORTS MOMENTUM — Detect odds lag during live events
  4. MARKET MAKING — Provide liquidity on wide-spread markets
  5. LATE CERTAINTY — Near-resolution markets not at near-certainty pricing

V2 module — part of the Probability Engine.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Optional

from brain.probability_engine.odds_converter import OddsConverter

log = logging.getLogger("betfair_edge")

# ── Configuration ─────────────────────────────────────────────────────
MIN_POLITICAL_EDGE = 0.05        # 5 percentage points
MIN_ECONOMICS_EDGE = 0.05
MIN_MARKET_MAKING_SPREAD = 0.05  # 5% back-lay spread
MIN_LATE_CERTAINTY_EDGE = 0.10   # 10pp between objective and market
BETFAIR_COMMISSION = 0.05        # 5% commission on net winnings
MAX_POSITION_GBP = 500.0         # Per CLAUDE.md risk rules

# Strategy scan intervals (seconds)
POLITICAL_SCAN_INTERVAL = 300    # 5 minutes
ECONOMICS_SCAN_INTERVAL = 300    # 5 minutes
MARKET_MAKING_INTERVAL = 600     # 10 minutes
LATE_CERTAINTY_INTERVAL = 120    # 2 minutes


def _make_betfair_opportunity(
    strategy: str,
    confidence: float,
    market_info: dict,
    edge: float,
    reasoning: str,
    urgency: str = "MEDIUM",
    max_size_gbp: float = MAX_POSITION_GBP,
) -> dict:
    """Create a standardised Betfair opportunity dict."""
    return {
        "arb_type": f"BETFAIR_{strategy}",
        "arb_id": f"bf_{strategy.lower()}_{market_info.get('market_id', 'unknown')}_{int(time.time())}",
        "confidence": round(confidence, 3),
        "platforms_involved": ["BETFAIR"],
        "markets_involved": [market_info],
        "expected_profit_per_dollar": round(edge, 4),
        "max_size_usd": round(max_size_gbp, 2),  # GBP ≈ USD for sizing purposes
        "urgency": urgency,
        "reasoning": reasoning,
        "execution_strategy": "SINGLE_PLATFORM",
        "detected_at": datetime.now(timezone.utc).isoformat(),
    }


class BetfairEdgeEngine:
    """Betfair-specific trading strategies exploiting UK market inefficiencies.

    Requires:
      - BetfairAdapter instance for market data and trading
      - InformationEdge instance for Claude-powered analysis (optional)
      - NewsPipeline instance for news data (optional)

    Usage:
        engine = BetfairEdgeEngine(betfair_adapter, information_edge, news_pipeline)
        political_opps = await engine.scan_political_edge()
        economics_opps = await engine.scan_economics_edge()
        mm_opps = await engine.scan_market_making_opportunities()
        late_opps = await engine.scan_late_certainty()
    """

    def __init__(
        self,
        betfair_adapter=None,
        information_edge=None,
        news_pipeline=None,
        opinion_adapter=None,
    ):
        """
        Args:
            betfair_adapter: BetfairAdapter instance.
            information_edge: InformationEdge instance for Claude analysis.
            news_pipeline: NewsPipeline for news data.
            opinion_adapter: Optional OpinionTradeAdapter for cross-platform edges.
        """
        self._betfair = betfair_adapter
        self._intel = information_edge
        self._news = news_pipeline
        self._opinion = opinion_adapter
        self._scan_counts: dict[str, int] = {}

    def is_active(self) -> bool:
        """Check if Betfair adapter is available."""
        return self._betfair is not None

    # ── STRATEGY 1: Political Information Edge ─────────────────────────

    async def scan_political_edge(self) -> list[dict]:
        """Scan Betfair political markets for information edge.

        Process:
        1. Fetch active political markets from Betfair
        2. For each market, gather latest news
        3. Ask Claude: "Given this news, what is the true probability?"
        4. Compare to Betfair implied probability
        5. If edge > 5pp → generate signal

        Returns:
            List of opportunity dicts.
        """
        if not self.is_active():
            log.info("Betfair adapter not available for political edge scan")
            return []

        self._scan_counts["political"] = self._scan_counts.get("political", 0) + 1
        log.info(f"Political edge scan #{self._scan_counts['political']}")

        try:
            markets = await self._betfair.get_markets(category="politics", limit=50)
        except Exception as e:
            log.warning(f"Failed to fetch Betfair political markets: {e}")
            return []

        if not markets:
            return []

        opportunities = []
        for market in markets:
            try:
                opp = await self._evaluate_political_market(market)
                if opp:
                    opportunities.append(opp)
            except Exception as e:
                log.debug(f"Political evaluation failed for {market.market_id}: {e}")

        log.info(f"Political scan: {len(opportunities)} opportunities found")
        return opportunities

    async def _evaluate_political_market(self, market) -> Optional[dict]:
        """Evaluate a single political market for information edge."""
        # Get market title and current price
        title = market.title if hasattr(market, "title") else str(market)
        market_prob = market.yes_price if hasattr(market, "yes_price") else 0.5
        market_id = market.market_id if hasattr(market, "market_id") else ""

        if market_prob <= 0.01 or market_prob >= 0.99:
            return None  # Already at extreme — no edge

        # Gather news context
        news_items = []
        if self._news:
            news_items = self._news.get_news_for_event(title, limit=10)

        # Ask Claude for probability estimate
        if self._intel is None:
            return None  # Can't do information edge without Claude

        event = {
            "description": title,
            "resolution_criteria": "Market resolution on Betfair",
            "deadline": getattr(market, "resolution_date", "N/A"),
        }
        context = {
            "market_prices": {"betfair": market_prob},
            "news": [n.get("headline", "") for n in news_items],
        }

        estimate = await self._intel.estimate_event_probability(event, context)
        if "error" in estimate:
            return None

        claude_prob = estimate.get("estimated_probability", 0.5)
        claude_confidence = estimate.get("confidence_in_estimate", 0.5)
        recommended = estimate.get("recommended_direction", "NO_TRADE")

        if recommended == "NO_TRADE":
            return None

        # Calculate edge
        edge = abs(claude_prob - market_prob)
        if edge < MIN_POLITICAL_EDGE:
            return None

        # Deduct Betfair commission
        net_edge = edge - BETFAIR_COMMISSION
        if net_edge <= 0:
            return None

        # Direction
        if claude_prob > market_prob:
            side = "BACK"  # Buy YES (back)
            betfair_odds = OddsConverter.probability_to_decimal(market_prob)
        else:
            side = "LAY"  # Buy NO (lay)
            betfair_odds = OddsConverter.probability_to_decimal(market_prob)

        market_info = {
            "platform": "BETFAIR",
            "market_id": market_id,
            "description": title,
            "side": side,
            "price": market_prob,
            "betfair_odds": round(betfair_odds, 2),
            "implied_probability": market_prob,
            "claude_estimate": claude_prob,
            "platform_fee_rate": BETFAIR_COMMISSION,
        }

        reasoning_parts = estimate.get("evidence_for", [])
        reasoning_summary = "; ".join(reasoning_parts[:3]) if reasoning_parts else "Claude analysis"

        return _make_betfair_opportunity(
            strategy="POLITICAL",
            confidence=claude_confidence * 0.9,  # Discount slightly
            market_info=market_info,
            edge=net_edge,
            reasoning=(
                f'"{title}" — Betfair: {market_prob:.0%}, Claude: {claude_prob:.0%}. '
                f"Edge: {edge:.0%} (net: {net_edge:.0%}). {reasoning_summary}"
            ),
            urgency="HIGH" if edge > 0.15 else "MEDIUM",
        )

    # ── STRATEGY 2: Economic Event Edge ────────────────────────────────

    async def scan_economics_edge(self) -> list[dict]:
        """Scan Betfair economics markets for data-driven edge.

        Also cross-references with Opinion.Trade macro markets if connected.

        Returns:
            List of opportunity dicts.
        """
        if not self.is_active():
            return []

        self._scan_counts["economics"] = self._scan_counts.get("economics", 0) + 1
        log.info(f"Economics edge scan #{self._scan_counts['economics']}")

        try:
            markets = await self._betfair.get_markets(category="economics", limit=50)
        except Exception as e:
            log.warning(f"Failed to fetch economics markets: {e}")
            return []

        if not markets:
            # Try searching directly
            try:
                markets = await self._betfair.search_markets("interest rate OR inflation OR GDP")
            except Exception:
                return []

        opportunities = []
        for market in markets:
            try:
                opp = await self._evaluate_economics_market(market)
                if opp:
                    opportunities.append(opp)
            except Exception as e:
                log.debug(f"Economics evaluation failed for {getattr(market, 'market_id', '?')}: {e}")

        # Cross-reference with Opinion.Trade if available
        if self._opinion:
            try:
                cross_opps = await self._cross_reference_opinion_trade(markets)
                opportunities.extend(cross_opps)
            except Exception as e:
                log.debug(f"Opinion.Trade cross-reference failed: {e}")

        return opportunities

    async def _evaluate_economics_market(self, market) -> Optional[dict]:
        """Evaluate economics market using Claude + news data."""
        title = market.title if hasattr(market, "title") else str(market)
        market_prob = market.yes_price if hasattr(market, "yes_price") else 0.5
        market_id = market.market_id if hasattr(market, "market_id") else ""

        if market_prob <= 0.01 or market_prob >= 0.99:
            return None

        # Need Intel for economics analysis
        if self._intel is None:
            return None

        news_items = []
        if self._news:
            news_items = self._news.get_news_for_event(title, limit=10)

        event = {
            "description": title,
            "resolution_criteria": "Official economic data release or central bank decision",
            "deadline": getattr(market, "resolution_date", "N/A"),
        }
        context = {
            "market_prices": {"betfair": market_prob},
            "news": [n.get("headline", "") for n in news_items],
        }

        estimate = await self._intel.estimate_event_probability(event, context)
        if "error" in estimate:
            return None

        claude_prob = estimate.get("estimated_probability", 0.5)
        claude_confidence = estimate.get("confidence_in_estimate", 0.5)

        edge = abs(claude_prob - market_prob)
        if edge < MIN_ECONOMICS_EDGE:
            return None

        net_edge = edge - BETFAIR_COMMISSION
        if net_edge <= 0:
            return None

        side = "BACK" if claude_prob > market_prob else "LAY"

        market_info = {
            "platform": "BETFAIR",
            "market_id": market_id,
            "description": title,
            "side": side,
            "price": market_prob,
            "implied_probability": market_prob,
            "claude_estimate": claude_prob,
            "platform_fee_rate": BETFAIR_COMMISSION,
        }

        return _make_betfair_opportunity(
            strategy="ECONOMICS",
            confidence=claude_confidence * 0.85,
            market_info=market_info,
            edge=net_edge,
            reasoning=(
                f'"{title}" — Betfair: {market_prob:.0%}, model: {claude_prob:.0%}. '
                f"Edge: {edge:.0%} (net: {net_edge:.0%})."
            ),
            urgency="HIGH" if edge > 0.10 else "MEDIUM",
        )

    async def _cross_reference_opinion_trade(self, betfair_markets: list) -> list[dict]:
        """Find economics markets on both Betfair and Opinion.Trade."""
        try:
            opinion_markets = await self._opinion.get_markets(category="economics", limit=50)
        except Exception:
            return []

        if not opinion_markets:
            return []

        opportunities = []
        # Simple keyword matching between platforms
        for bf_market in betfair_markets:
            bf_title = (bf_market.title if hasattr(bf_market, "title") else "").lower()
            bf_prob = bf_market.yes_price if hasattr(bf_market, "yes_price") else 0.5

            for ot_market in opinion_markets:
                ot_title = (ot_market.title if hasattr(ot_market, "title") else "").lower()
                ot_prob = ot_market.yes_price if hasattr(ot_market, "yes_price") else 0.5

                # Check title similarity (shared keywords)
                bf_words = set(bf_title.split())
                ot_words = set(ot_title.split())
                overlap = bf_words & ot_words - {"the", "a", "to", "of", "in", "by", "will"}
                if len(overlap) < 3:
                    continue

                spread = abs(bf_prob - ot_prob)
                if spread < 0.05:
                    continue

                # Cross-platform edge
                fee_total = BETFAIR_COMMISSION + 0.01  # BF 5% + OT 1%
                net = spread - fee_total
                if net <= 0:
                    continue

                if bf_prob < ot_prob:
                    buy_platform, sell_platform = "BETFAIR", "OPINION_TRADE"
                    buy_price, sell_price = bf_prob, ot_prob
                else:
                    buy_platform, sell_platform = "OPINION_TRADE", "BETFAIR"
                    buy_price, sell_price = ot_prob, bf_prob

                opportunities.append(_make_betfair_opportunity(
                    strategy="ECON_CROSS_PLATFORM",
                    confidence=0.70,
                    market_info={
                        "platform": buy_platform,
                        "market_id": getattr(bf_market, "market_id", ""),
                        "description": bf_market.title if hasattr(bf_market, "title") else "",
                        "side": "BUY_YES",
                        "price": buy_price,
                        "implied_probability": buy_price,
                        "platform_fee_rate": BETFAIR_COMMISSION,
                    },
                    edge=net,
                    reasoning=(
                        f"Cross-platform economics edge: buy at {buy_price:.0%} on "
                        f"{buy_platform}, sell at {sell_price:.0%} on {sell_platform}. "
                        f"Spread: {spread:.0%}, net after fees: {net:.0%}."
                    ),
                    urgency="HIGH",
                ))

        return opportunities

    # ── STRATEGY 3: In-Play Sports Momentum ────────────────────────────

    async def scan_sports_momentum(self) -> list[dict]:
        """Detect momentum shifts in live sports markets.

        NOTE: This is HIGH FREQUENCY and competitive. Only produces
        signals if latency infrastructure is adequate.

        Currently a stub — requires Betfair Stream API integration
        for sub-100ms odds updates + external live score feeds.

        Returns:
            List of opportunity dicts (empty until Stream API connected).
        """
        if not self.is_active():
            return []

        # TODO: Implement when Betfair Stream API is connected
        # Requirements:
        # 1. betfairlightweight streaming client for real-time odds
        # 2. External live score feed (e.g., SportRadar, API-Football)
        # 3. Momentum detection model (odds should change after goal/point
        #    but often lag by 1-5 seconds on Betfair)
        # 4. Latency < 500ms from event to order placement
        log.debug("Sports momentum scanning not yet implemented (needs Stream API)")
        return []

    # ── STRATEGY 4: Market Making ──────────────────────────────────────

    async def scan_market_making_opportunities(self) -> list[dict]:
        """Find Betfair markets with wide spreads for market making.

        Places both back and lay orders around estimated fair probability
        to earn the spread when both sides fill.

        Returns:
            List of opportunity dicts.
        """
        if not self.is_active():
            return []

        self._scan_counts["market_making"] = self._scan_counts.get("market_making", 0) + 1
        log.info(f"Market making scan #{self._scan_counts['market_making']}")

        # Scan across all categories for wide spreads
        opportunities = []
        for category in ["politics", "economics"]:
            try:
                markets = await self._betfair.get_markets(category=category, limit=30)
            except Exception:
                continue

            for market in markets:
                try:
                    opp = await self._evaluate_market_making(market)
                    if opp:
                        opportunities.append(opp)
                except Exception as e:
                    log.debug(f"MM evaluation failed: {e}")

        return opportunities

    async def _evaluate_market_making(self, market) -> Optional[dict]:
        """Check if a market has a wide enough spread for market making."""
        market_id = market.market_id if hasattr(market, "market_id") else ""
        title = market.title if hasattr(market, "title") else ""

        try:
            orderbook = await self._betfair.get_orderbook(market_id)
        except Exception:
            return None

        if not orderbook:
            return None

        best_back = orderbook.best_bid if hasattr(orderbook, "best_bid") else 0.0
        best_lay = orderbook.best_ask if hasattr(orderbook, "best_ask") else 1.0

        # Convert to probabilities
        back_prob = best_back  # Already probability if from adapter
        lay_prob = best_lay

        # If the adapter returns decimal odds instead, convert
        if best_back > 1.0:
            back_prob = OddsConverter.decimal_to_probability(best_back)
        if best_lay > 1.0:
            lay_prob = OddsConverter.decimal_to_probability(best_lay)

        # Spread = ask - bid (lay - back in probability terms)
        spread = lay_prob - back_prob
        if spread < MIN_MARKET_MAKING_SPREAD:
            return None

        # Estimate fair probability (midpoint)
        fair_prob = (back_prob + lay_prob) / 2

        # Our back price slightly above fair, lay slightly below
        our_back = fair_prob + (spread * 0.15)  # Tighter than market
        our_lay = fair_prob - (spread * 0.15)

        # Potential profit per £1 at risk
        profit_per_unit = spread * 0.3 - BETFAIR_COMMISSION  # Conservative: capture 30% of spread
        if profit_per_unit <= 0:
            return None

        market_info = {
            "platform": "BETFAIR",
            "market_id": market_id,
            "description": title,
            "side": "MARKET_MAKE",
            "price": fair_prob,
            "implied_probability": fair_prob,
            "back_price": round(back_prob, 4),
            "lay_price": round(lay_prob, 4),
            "spread": round(spread, 4),
            "our_back": round(our_back, 4),
            "our_lay": round(our_lay, 4),
            "platform_fee_rate": BETFAIR_COMMISSION,
        }

        return _make_betfair_opportunity(
            strategy="MARKET_MAKING",
            confidence=0.55,  # Market making is medium-confidence
            market_info=market_info,
            edge=profit_per_unit,
            reasoning=(
                f'"{title}" — back {back_prob:.0%} / lay {lay_prob:.0%}, '
                f"spread {spread:.0%}. Fair estimate: {fair_prob:.0%}. "
                f"Place back at {our_back:.0%} and lay at {our_lay:.0%}."
            ),
            urgency="LOW",
            max_size_gbp=min(200.0, MAX_POSITION_GBP),  # Smaller for MM
        )

    # ── STRATEGY 5: Late Certainty Exploitation ────────────────────────

    async def scan_late_certainty(self) -> list[dict]:
        """Find markets near resolution that haven't reached near-certainty.

        Markets approaching resolution where the outcome is nearly certain
        but the price hasn't fully adjusted.

        Returns:
            List of opportunity dicts.
        """
        if not self.is_active():
            return []

        self._scan_counts["late_certainty"] = self._scan_counts.get("late_certainty", 0) + 1

        opportunities = []
        for category in ["politics", "economics", "sports"]:
            try:
                markets = await self._betfair.get_markets(category=category, limit=50)
            except Exception:
                continue

            for market in markets:
                try:
                    opp = await self._evaluate_late_certainty(market)
                    if opp:
                        opportunities.append(opp)
                except Exception as e:
                    log.debug(f"Late certainty evaluation failed: {e}")

        return opportunities

    async def _evaluate_late_certainty(self, market) -> Optional[dict]:
        """Check if a market is near resolution with mispriced certainty."""
        title = market.title if hasattr(market, "title") else ""
        market_id = market.market_id if hasattr(market, "market_id") else ""
        market_prob = market.yes_price if hasattr(market, "yes_price") else 0.5

        if not self._intel:
            return None

        # Only relevant for markets that aren't already near certainty
        if market_prob >= 0.90 or market_prob <= 0.10:
            return None  # Already priced near certainty

        # Ask Claude if the event outcome is now near-certain
        event = {
            "description": title,
            "resolution_criteria": "Near resolution — assess if outcome is now highly likely",
        }

        news_items = []
        if self._news:
            news_items = self._news.get_news_for_event(title, limit=5)

        context = {
            "market_prices": {"betfair": market_prob},
            "news": [n.get("headline", "") for n in news_items],
        }

        estimate = await self._intel.estimate_event_probability(event, context)
        if "error" in estimate:
            return None

        claude_prob = estimate.get("estimated_probability", 0.5)
        claude_confidence = estimate.get("confidence_in_estimate", 0.5)

        # Only flag if Claude thinks probability is near-certain (>0.85 or <0.15)
        # but market hasn't adjusted
        if 0.15 <= claude_prob <= 0.85:
            return None  # Claude doesn't think it's near certain

        edge = abs(claude_prob - market_prob)
        if edge < MIN_LATE_CERTAINTY_EDGE:
            return None

        net_edge = edge - BETFAIR_COMMISSION
        if net_edge <= 0:
            return None

        # High-confidence late certainty
        side = "BACK" if claude_prob > market_prob else "LAY"

        market_info = {
            "platform": "BETFAIR",
            "market_id": market_id,
            "description": title,
            "side": side,
            "price": market_prob,
            "implied_probability": market_prob,
            "claude_estimate": claude_prob,
            "platform_fee_rate": BETFAIR_COMMISSION,
        }

        return _make_betfair_opportunity(
            strategy="LATE_CERTAINTY",
            confidence=claude_confidence * 0.85,
            market_info=market_info,
            edge=net_edge,
            reasoning=(
                f'"{title}" — Market at {market_prob:.0%} but estimated '
                f"true probability is {claude_prob:.0%} (near-certain). "
                f"Edge: {edge:.0%} (net: {net_edge:.0%}). "
                f"Buy at {market_prob:.0%}, collect at resolution."
            ),
            urgency="HIGH",
        )

    # ── Aggregate scan ─────────────────────────────────────────────────

    async def scan_all(self) -> list[dict]:
        """Run all Betfair edge strategies and return combined opportunities.

        Returns:
            Combined, sorted list of all opportunities.
        """
        all_opps = []

        political = await self.scan_political_edge()
        all_opps.extend(political)

        economics = await self.scan_economics_edge()
        all_opps.extend(economics)

        market_making = await self.scan_market_making_opportunities()
        all_opps.extend(market_making)

        late_cert = await self.scan_late_certainty()
        all_opps.extend(late_cert)

        # Sort by confidence * edge
        all_opps.sort(
            key=lambda x: x["confidence"] * x["expected_profit_per_dollar"],
            reverse=True,
        )

        return all_opps

    @property
    def scan_counts(self) -> dict[str, int]:
        return dict(self._scan_counts)
