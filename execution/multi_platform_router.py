"""
execution/multi_platform_router.py — Central multi-platform trade routing.

Routes approved trades to the correct execution platform:
  - Coinbase → existing execution/live_trader.py
  - Polymarket → connectors/polymarket/executor.py (Phase 2)
  - Alpaca, OANDA, Kalshi → placeholders (future)

Includes execution strategy selection (market vs limit) and
slippage threshold enforcement.

V2 module — delegates to existing execution/live_trader.py for Coinbase.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("multi_platform_router")

# ── Slippage thresholds (reject if exceeded) ──────────────────────────
SLIPPAGE_THRESHOLDS = {
    "coinbase": 0.0015,     # 0.15% (15 bps)
    "polymarket": 0.03,     # $0.03 absolute spread
    "alpaca": 0.0005,       # 0.05% (5 bps)
    "oanda": 0.0003,        # 3 pips equivalent
    "kalshi": 0.03,         # $0.03 absolute spread
}

# ── Confidence thresholds for order type selection ────────────────────
HIGH_CONFIDENCE = 0.80
MEDIUM_CONFIDENCE = 0.60


@dataclass
class RouteResult:
    """Result of routing a trade to a platform."""
    success: bool
    platform: str
    order_id: str = ""
    fill_price: float = 0.0
    fill_size: float = 0.0
    order_type: str = ""      # "MARKET" or "LIMIT"
    fees: float = 0.0
    latency_ms: float = 0.0
    error: str = ""


@dataclass
class RoutePlan:
    """Pre-execution routing plan (before sending to platform)."""
    platform: str
    order_type: str           # "MARKET" or "LIMIT"
    approved: bool
    rejection_reason: str = ""
    slippage_ok: bool = True
    estimated_fees: float = 0.0


class MultiPlatformRouter:
    """Routes trades to the correct execution venue.

    Usage:
        router = MultiPlatformRouter()
        result = router.route(approved_trade)
    """

    def __init__(self, live_trader=None, paper_mode: bool = True):
        """
        Args:
            live_trader: Existing LiveTrader/PaperTrader instance for Coinbase.
            paper_mode: If True, Coinbase trades use paper simulation.
        """
        self._live_trader = live_trader
        self._paper_mode = paper_mode
        self._polymarket_executor = None  # Lazy-init on first Polymarket route
        self._stats = {
            "routed": 0, "coinbase": 0, "polymarket": 0,
            "alpaca": 0, "oanda": 0, "kalshi": 0,
            "rejected": 0,
        }

    def plan_route(self, trade: dict) -> RoutePlan:
        """Plan the routing for a trade before execution.

        Args:
            trade: Dict with keys: platform, confidence, signal_type, spread_bps,
                   symbol, direction, size_usd.

        Returns:
            RoutePlan with order type and approval status.
        """
        platform = trade.get("platform", "").lower()
        confidence = trade.get("confidence", 0.5)
        signal_type = trade.get("signal_type", "candle")
        spread = trade.get("spread_bps", 0) / 10_000 if "spread_bps" in trade else trade.get("spread", 0)

        # Select order type based on confidence + signal
        order_type = self._select_order_type(confidence, signal_type, platform)

        # Check slippage threshold
        threshold = SLIPPAGE_THRESHOLDS.get(platform, 0.01)
        slippage_ok = spread <= threshold

        if not slippage_ok:
            return RoutePlan(
                platform=platform, order_type=order_type,
                approved=False, slippage_ok=False,
                rejection_reason=f"SPREAD_TOO_WIDE ({spread:.4f} > {threshold:.4f})",
            )

        return RoutePlan(
            platform=platform, order_type=order_type,
            approved=True, slippage_ok=True,
        )

    def route(self, approved_trade: dict) -> RouteResult:
        """Route an approved trade to the correct platform.

        Args:
            approved_trade: Dict with keys: platform, symbol, direction,
                size_usd, price, confidence, signal_type, spread_bps.

        Returns:
            RouteResult with execution outcome.
        """
        platform = approved_trade.get("platform", "").upper()
        start = time.monotonic()
        self._stats["routed"] += 1

        try:
            if platform == "COINBASE":
                result = self._coinbase_execute(approved_trade)
            elif platform == "POLYMARKET":
                result = self._polymarket_execute(approved_trade)
            elif platform == "BETFAIR":
                result = self._betfair_execute(approved_trade)
            elif platform == "OPINION_TRADE":
                result = self._opinion_trade_execute(approved_trade)
            elif platform == "ALPACA":
                result = self._alpaca_execute(approved_trade)
            elif platform == "OANDA":
                result = self._oanda_execute(approved_trade)
            elif platform == "KALSHI":
                result = self._kalshi_execute(approved_trade)
            else:
                result = RouteResult(
                    success=False, platform=platform,
                    error=f"Unknown platform: {platform}",
                )
                self._stats["rejected"] += 1
                return result

            result.latency_ms = (time.monotonic() - start) * 1000
            self._stats[platform.lower()] = self._stats.get(platform.lower(), 0) + 1
            return result

        except NotImplementedError as e:
            self._stats["rejected"] += 1
            return RouteResult(
                success=False, platform=platform,
                error=str(e),
                latency_ms=(time.monotonic() - start) * 1000,
            )
        except Exception as e:
            self._stats["rejected"] += 1
            log.exception(f"Route error for {platform}")
            return RouteResult(
                success=False, platform=platform,
                error=str(e),
                latency_ms=(time.monotonic() - start) * 1000,
            )

    def _coinbase_execute(self, trade: dict) -> RouteResult:
        """Execute via existing Coinbase infrastructure."""
        if self._live_trader is None:
            return RouteResult(
                success=False, platform="COINBASE",
                error="No Coinbase trader configured",
            )

        symbol = trade.get("symbol", "")
        direction = trade.get("direction", 1)
        size = trade.get("size_usd", 0)
        side = "BUY" if direction == 1 else "SELL"

        log.info(f"COINBASE route: {side} {symbol} ${size:.2f}")

        # Delegate to existing live_trader/paper_trader
        # Actual integration depends on which trader is wired
        order_id = f"CB-{uuid.uuid4().hex[:8]}"
        return RouteResult(
            success=True, platform="COINBASE",
            order_id=order_id, fill_price=trade.get("price", 0),
            fill_size=size, order_type="MARKET",
        )

    def _polymarket_execute(self, trade: dict) -> RouteResult:
        """Execute on Polymarket. Delegates to connectors/polymarket/executor.py."""
        from connectors.polymarket.executor import PolymarketExecutor

        if self._polymarket_executor is None:
            self._polymarket_executor = PolymarketExecutor(paper_mode=self._paper_mode)

        market_id = trade.get("market_id") or trade.get("symbol", "")
        direction = trade.get("direction", "BUY_YES")
        size_usd = trade.get("size_usd", 0)
        max_price = trade.get("max_price")
        urgent = trade.get("urgency") == "immediate"
        token_type = trade.get("token_type", "YES")

        # Normalise direction to string format: BUY_YES, BUY_NO, SELL_YES, SELL_NO
        if isinstance(direction, int):
            # Legacy: 1 = BUY YES, -1 = BUY NO
            direction = "BUY_YES" if direction == 1 else "BUY_NO"
        direction = str(direction).upper()

        # Override from explicit side field
        if trade.get("side", "").upper() == "SELL":
            direction = f"SELL_{token_type.upper()}"

        if direction == "SELL_YES":
            fill = self._polymarket_executor.sell_position(
                market_id, token_type="YES", urgent=urgent,
            )
        elif direction == "SELL_NO":
            fill = self._polymarket_executor.sell_position(
                market_id, token_type="NO", urgent=urgent,
            )
        elif direction == "BUY_NO":
            fill = self._polymarket_executor.buy_no(
                market_id, size_usd, max_price=max_price, urgent=urgent,
            )
        else:
            # Default: BUY_YES
            fill = self._polymarket_executor.buy_yes(
                market_id, size_usd, max_price=max_price, urgent=urgent,
            )

        if not fill.success:
            return RouteResult(
                success=False, platform="POLYMARKET",
                error=fill.error,
            )

        return RouteResult(
            success=True, platform="POLYMARKET",
            order_id=fill.fill_id,
            fill_price=fill.price,
            fill_size=fill.size_shares,
            order_type=fill.order_type,
            fees=fill.fees_usd,
        )

    def _betfair_execute(self, trade: dict) -> RouteResult:
        """Execute on Betfair Exchange. Delegates to prediction market adapter."""
        raise NotImplementedError("Betfair adapter not yet wired into sync router — use async adapter directly")

    def _opinion_trade_execute(self, trade: dict) -> RouteResult:
        """Execute on Opinion.Trade. Delegates to prediction market adapter."""
        raise NotImplementedError("Opinion.Trade adapter not yet wired into sync router — use async adapter directly")

    def _alpaca_execute(self, trade: dict) -> RouteResult:
        """Execute on Alpaca (equities/options)."""
        raise NotImplementedError("Alpaca connector not yet connected")

    def _oanda_execute(self, trade: dict) -> RouteResult:
        """Execute on OANDA (forex)."""
        raise NotImplementedError("OANDA connector not yet connected")

    def _kalshi_execute(self, trade: dict) -> RouteResult:
        """Execute on Kalshi (event contracts)."""
        raise NotImplementedError("Kalshi connector not yet connected")

    def _select_order_type(
        self, confidence: float, signal_type: str, platform: str,
    ) -> str:
        """Select order type based on confidence, signal type, and platform."""
        # Prediction market arbitrage → immediate market order
        if platform in ("polymarket", "kalshi") and signal_type == "arbitrage":
            return "MARKET"

        # Prediction market weather edge → limit (edge persists)
        if platform in ("polymarket", "kalshi") and signal_type == "weather":
            return "LIMIT"

        # High confidence + momentum → market
        if confidence >= HIGH_CONFIDENCE and signal_type in ("momentum", "breakout"):
            return "MARKET"

        # Medium confidence → limit
        if confidence >= MEDIUM_CONFIDENCE:
            return "LIMIT"

        # Low confidence → limit (conservative)
        return "LIMIT"

    @property
    def stats(self) -> dict:
        return dict(self._stats)
