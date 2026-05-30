"""
common/schemas.py — Shared data schemas for the AlphaMachine multi-agent system.

Defines the canonical data structures that flow between agents via the
TaskQueue and ResultBus. All agents produce and consume these types,
ensuring a consistent contract across the system.

Part of AlphaMachine V2 infrastructure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ── Asset Classes ────────────────────────────────────────────────────

class AssetClass(str, Enum):
    CRYPTO = "crypto"
    EQUITIES = "equities"
    FOREX = "forex"
    PREDICTION = "prediction"   # Polymarket, Kalshi
    COMMODITIES = "commodities"


class Direction(int, Enum):
    LONG = 1
    SHORT = -1
    FLAT = 0


class SignalStrength(str, Enum):
    STRONG = "strong"       # High conviction, full size
    MODERATE = "moderate"   # Medium conviction, reduced size
    WEAK = "weak"           # Low conviction, minimum size or skip


# ── Core Schemas ─────────────────────────────────────────────────────

@dataclass
class Opportunity:
    """A scored trading opportunity from any asset class."""
    asset_class: AssetClass
    symbol: str                       # e.g. "BTC-USD", "AAPL", "EUR/USD"
    direction: Direction
    probability: float                # Estimated probability of profit (0.0-1.0)
    edge_bps: float                   # Expected edge in basis points
    signal_strength: SignalStrength
    source_strategy: str              # Which strategy/model generated this
    regime: str = ""                  # Market regime at time of signal
    confidence: float = 0.0           # Model confidence (0.0-1.0)
    metadata: dict = field(default_factory=dict)


@dataclass
class PositionRequest:
    """A request to open a position, sent from Brain to Execution."""
    opportunity: Opportunity
    size_base: float                  # Desired position size in base currency
    size_quote: float                 # Desired position size in quote currency
    stop_loss_pct: float              # SL distance as decimal
    take_profit_pct: float            # TP distance as decimal
    connector: str                    # Which connector to route through
    order_type: str = "market"        # "market" or "limit"
    limit_price: Optional[float] = None
    urgency: str = "normal"           # "immediate", "normal", "patient"


@dataclass
class ExecutionResult:
    """Result of an execution attempt, returned to Brain."""
    success: bool
    position_id: str = ""
    fill_price: float = 0.0
    fill_size: float = 0.0
    fees: float = 0.0
    slippage_bps: float = 0.0
    connector: str = ""
    error: str = ""


@dataclass
class MarketSnapshot:
    """Point-in-time market state for a single instrument."""
    symbol: str
    asset_class: AssetClass
    price: float
    bid: float = 0.0
    ask: float = 0.0
    volume_24h: float = 0.0
    change_24h_pct: float = 0.0
    regime: str = ""
    volatility: float = 0.0
    atr: float = 0.0
    metadata: dict = field(default_factory=dict)


@dataclass
class WhaleAlert:
    """Large transaction or order detected by whale tracker."""
    symbol: str
    direction: Direction              # Inferred direction of whale activity
    size_usd: float                   # Estimated USD value
    alert_type: str                   # "large_order", "wallet_transfer", "accumulation"
    confidence: float = 0.0
    source: str = ""                  # "on-chain", "orderbook", "exchange_flow"
    metadata: dict = field(default_factory=dict)


@dataclass
class PredictionMarket:
    """State of a prediction market contract."""
    platform: str                     # "polymarket" or "kalshi"
    market_id: str
    title: str
    yes_price: float                  # 0.0-1.0 (implied probability)
    no_price: float
    volume_usd: float = 0.0
    liquidity_usd: float = 0.0
    resolution_date: str = ""
    category: str = ""
    metadata: dict = field(default_factory=dict)


class MarketCategory(str, Enum):
    """Categories of prediction market events."""
    POLITICS = "politics"
    ECONOMICS = "economics"
    MACRO = "macro"
    CRYPTO = "crypto"
    SPORTS = "sports"
    WEATHER = "weather"
    ENTERTAINMENT = "entertainment"
    SCIENCE = "science"
    CULTURE = "culture"
    GEOPOLITICS = "geopolitics"
    OTHER = "other"


@dataclass
class Orderbook:
    """Orderbook snapshot for a prediction market."""
    market_id: str
    platform: str
    bids: list = field(default_factory=list)    # [[price, size], ...]
    asks: list = field(default_factory=list)    # [[price, size], ...]
    best_bid: float = 0.0
    best_ask: float = 1.0
    spread: float = 1.0
    bid_depth_usd: float = 0.0
    ask_depth_usd: float = 0.0
    metadata: dict = field(default_factory=dict)


@dataclass
class PredictionPosition:
    """An open position on a prediction market platform."""
    platform: str
    market_id: str
    title: str
    direction: str              # "YES" or "NO"
    shares: float
    entry_price: float
    current_price: float
    cost_usd: float
    current_value_usd: float
    unrealized_pnl_usd: float
    unrealized_pnl_pct: float
    fees_usd: float = 0.0
    metadata: dict = field(default_factory=dict)


@dataclass
class PredictionFill:
    """Result of a prediction market trade execution."""
    platform: str
    fill_id: str
    market_id: str
    direction: str              # "YES" or "NO"
    side: str                   # "BUY" or "SELL"
    price: float
    size_shares: float
    cost_usd: float
    fees_usd: float = 0.0
    success: bool = True
    error: str = ""
    timestamp: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class WeatherData:
    """Weather data point from NOAA for commodity correlation."""
    region: str
    metric: str                       # "temperature", "precipitation", "drought_index"
    value: float
    forecast_horizon_days: int = 0
    commodity_impact: str = ""        # Which commodity this affects
    metadata: dict = field(default_factory=dict)
