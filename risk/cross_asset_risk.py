"""
risk/cross_asset_risk.py — Cross-asset portfolio risk aggregation.

Aggregates exposure across Coinbase (crypto), Polymarket/Kalshi (prediction),
Alpaca (stocks), and OANDA (forex). Detects correlated positions and enforces
global portfolio limits.

V2 module — reads from existing risk/manager.py but does NOT modify it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("cross_asset_risk")

# ── Global portfolio limits ───────────────────────────────────────────
ASSET_CLASS_LIMITS = {
    "crypto": 0.25,       # Max 25% in crypto
    "stocks": 0.35,       # Max 35% in equities
    "forex": 0.20,        # Max 20% in forex
    "prediction": 0.20,   # Max 20% in prediction markets
}
CASH_RESERVE_PCT = 0.15          # Always keep 15% in cash
MAX_SINGLE_POSITION_PCT = 0.03   # Max 3% per position
MAX_GROSS_EXPOSURE_PCT = 1.20    # Max 120% gross exposure (allows leverage)

# ── Correlation rules ─────────────────────────────────────────────────
# (asset1_type, asset1_pattern, asset2_type, asset2_pattern) pairs that are correlated
CORRELATION_PAIRS = [
    # BTC spot + BTC prediction market
    ("crypto", "BTC", "prediction", "BTC"),
    # ETH spot + ETH prediction market
    ("crypto", "ETH", "prediction", "ETH"),
    # SOL spot + SOL prediction market
    ("crypto", "SOL", "prediction", "SOL"),
    # BTC spot + crypto market cap prediction
    ("crypto", "BTC", "prediction", "crypto market"),
    # Stock index + crypto (risk-on correlation)
    ("stocks", "SPY", "crypto", "BTC"),
]


@dataclass
class PositionExposure:
    """A single position's exposure data."""
    asset_class: str        # "crypto", "stocks", "forex", "prediction"
    symbol: str             # e.g. "BTC-USD", "AAPL", "EUR/USD", "BTC>100K"
    direction: int          # 1 = long, -1 = short
    size_usd: float         # Current USD value of position
    platform: str           # "coinbase", "alpaca", "oanda", "polymarket", "kalshi"
    unrealised_pnl: float = 0.0


@dataclass
class ExposureReport:
    """Full portfolio exposure breakdown."""
    by_asset_class: dict = field(default_factory=dict)  # class -> USD exposure
    by_platform: dict = field(default_factory=dict)     # platform -> USD exposure
    total_gross: float = 0.0
    total_net: float = 0.0  # Long - short
    cash_pct: float = 0.0
    portfolio_value: float = 0.0
    limit_breaches: list = field(default_factory=list)


class CrossAssetRisk:
    """Aggregates and monitors risk across all asset classes and platforms.

    Usage:
        car = CrossAssetRisk(portfolio_value=10_000.0)
        car.update_positions(crypto_positions, prediction_positions)
        exposure = car.get_total_exposure()
        check = car.check_global_limits(proposed_trade)
        correlations = car.detect_correlated_positions()
    """

    def __init__(
        self,
        portfolio_value: float = 10_000.0,
        asset_limits: Optional[dict] = None,
        cash_reserve_pct: float = CASH_RESERVE_PCT,
        max_single_pct: float = MAX_SINGLE_POSITION_PCT,
        max_gross_pct: float = MAX_GROSS_EXPOSURE_PCT,
    ):
        self.portfolio_value = portfolio_value
        self.asset_limits = asset_limits or dict(ASSET_CLASS_LIMITS)
        self.cash_reserve_pct = cash_reserve_pct
        self.max_single_pct = max_single_pct
        self.max_gross_pct = max_gross_pct
        self._positions: list[PositionExposure] = []

    def update_portfolio_value(self, value: float) -> None:
        self.portfolio_value = value

    def update_positions(self, positions: list[PositionExposure]) -> None:
        """Replace all tracked positions with the current snapshot."""
        self._positions = list(positions)

    def add_crypto_positions(self, positions: list[dict]) -> None:
        """Import positions from existing paper_portfolio/risk_manager format.

        Expected dict keys: pair, direction, size_gbp, unrealised (optional).
        """
        for p in positions:
            self._positions.append(PositionExposure(
                asset_class="crypto",
                symbol=p.get("pair", ""),
                direction=p.get("direction", 1),
                size_usd=p.get("size_gbp", 0) * 1.27,  # Approximate GBP->USD
                platform="coinbase",
                unrealised_pnl=p.get("unrealised", 0.0),
            ))

    def add_prediction_positions(self, positions: list[dict]) -> None:
        """Import prediction market positions.

        Expected dict keys: symbol, direction, size_usd, platform, unrealised_pnl.
        """
        for p in positions:
            self._positions.append(PositionExposure(
                asset_class="prediction",
                symbol=p.get("symbol", ""),
                direction=p.get("direction", 1),
                size_usd=p.get("size_usd", 0),
                platform=p.get("platform", "polymarket"),
                unrealised_pnl=p.get("unrealised_pnl", 0.0),
            ))

    def add_stock_positions(self, positions: list[dict]) -> None:
        """Placeholder: import equity positions from Alpaca."""
        for p in positions:
            self._positions.append(PositionExposure(
                asset_class="stocks",
                symbol=p.get("symbol", ""),
                direction=p.get("direction", 1),
                size_usd=p.get("size_usd", 0),
                platform="alpaca",
                unrealised_pnl=p.get("unrealised_pnl", 0.0),
            ))

    def add_forex_positions(self, positions: list[dict]) -> None:
        """Placeholder: import forex positions from OANDA."""
        for p in positions:
            self._positions.append(PositionExposure(
                asset_class="forex",
                symbol=p.get("symbol", ""),
                direction=p.get("direction", 1),
                size_usd=p.get("size_usd", 0),
                platform="oanda",
                unrealised_pnl=p.get("unrealised_pnl", 0.0),
            ))

    def get_total_exposure(self) -> dict:
        """Aggregate exposure by asset class and platform.

        Returns:
            Dict with keys: by_asset_class, by_platform, total_gross,
            total_net, cash_pct, positions_count, portfolio_value.
        """
        by_class: dict[str, float] = {}
        by_platform: dict[str, float] = {}
        total_gross = 0.0
        total_net = 0.0

        for pos in self._positions:
            abs_size = abs(pos.size_usd)
            by_class[pos.asset_class] = by_class.get(pos.asset_class, 0) + abs_size
            by_platform[pos.platform] = by_platform.get(pos.platform, 0) + abs_size
            total_gross += abs_size
            total_net += pos.direction * pos.size_usd

        deployed_pct = total_gross / self.portfolio_value if self.portfolio_value > 0 else 0
        cash_pct = max(0.0, 1.0 - deployed_pct)

        return {
            "by_asset_class": by_class,
            "by_platform": by_platform,
            "total_gross": total_gross,
            "total_net": total_net,
            "gross_pct": deployed_pct,
            "cash_pct": cash_pct,
            "positions_count": len(self._positions),
            "portfolio_value": self.portfolio_value,
        }

    def check_global_limits(self, proposed_trade: dict) -> dict:
        """Check if a proposed trade fits within global portfolio limits.

        Args:
            proposed_trade: dict with keys: asset_class, size_usd, symbol.

        Returns:
            {"approved": bool, "reason": str, "breaches": list}
        """
        asset_class = proposed_trade.get("asset_class", "")
        size_usd = proposed_trade.get("size_usd", 0)
        breaches = []

        exposure = self.get_total_exposure()

        # 1. Single position limit
        if self.portfolio_value > 0 and size_usd / self.portfolio_value > self.max_single_pct:
            breaches.append(
                f"SINGLE_POSITION: {size_usd / self.portfolio_value:.1%} > {self.max_single_pct:.0%}"
            )

        # 2. Asset class limit
        current_class_exposure = exposure["by_asset_class"].get(asset_class, 0)
        class_limit = self.asset_limits.get(asset_class, 0.25)
        if self.portfolio_value > 0:
            new_pct = (current_class_exposure + size_usd) / self.portfolio_value
            if new_pct > class_limit:
                breaches.append(
                    f"ASSET_CLASS_{asset_class.upper()}: {new_pct:.1%} > {class_limit:.0%}"
                )

        # 3. Gross exposure limit
        new_gross = exposure["total_gross"] + size_usd
        if self.portfolio_value > 0 and new_gross / self.portfolio_value > self.max_gross_pct:
            breaches.append(
                f"GROSS_EXPOSURE: {new_gross / self.portfolio_value:.1%} > {self.max_gross_pct:.0%}"
            )

        # 4. Cash reserve
        new_cash_pct = 1.0 - (new_gross / self.portfolio_value) if self.portfolio_value > 0 else 0
        if new_cash_pct < self.cash_reserve_pct:
            breaches.append(
                f"CASH_RESERVE: {new_cash_pct:.1%} < {self.cash_reserve_pct:.0%}"
            )

        if breaches:
            return {
                "approved": False,
                "reason": "; ".join(breaches),
                "breaches": breaches,
            }

        return {"approved": True, "reason": "", "breaches": []}

    def detect_correlated_positions(self) -> list[dict]:
        """Find pairs of positions with correlated exposure.

        Returns:
            List of dicts: {"position_a": ..., "position_b": ..., "correlation_type": ...}
        """
        correlated = []

        for rule_a_class, rule_a_pattern, rule_b_class, rule_b_pattern in CORRELATION_PAIRS:
            positions_a = [
                p for p in self._positions
                if p.asset_class == rule_a_class
                and rule_a_pattern.upper() in p.symbol.upper()
            ]
            positions_b = [
                p for p in self._positions
                if p.asset_class == rule_b_class
                and rule_b_pattern.upper() in p.symbol.upper()
            ]

            for pa in positions_a:
                for pb in positions_b:
                    if pa is pb:
                        continue
                    # Same direction = correlated risk; opposite = hedged
                    if pa.direction == pb.direction:
                        correlated.append({
                            "position_a": {
                                "symbol": pa.symbol, "class": pa.asset_class,
                                "direction": pa.direction, "size_usd": pa.size_usd,
                            },
                            "position_b": {
                                "symbol": pb.symbol, "class": pb.asset_class,
                                "direction": pb.direction, "size_usd": pb.size_usd,
                            },
                            "correlation_type": "SAME_DIRECTION",
                            "combined_exposure": pa.size_usd + pb.size_usd,
                            "rule": f"{rule_a_pattern}<->{rule_b_pattern}",
                        })

        return correlated
