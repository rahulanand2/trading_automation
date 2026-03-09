"""
Order type helpers and data classes for both paper and live execution.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP_LIMIT = "STOP_LIMIT"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


@dataclass
class Order:
    pair: str
    side: OrderSide
    order_type: OrderType
    size: float                       # In base asset units (e.g. BTC)
    price: Optional[float] = None     # For limit orders
    stop_price: Optional[float] = None
    order_id: Optional[str] = None
    status: OrderStatus = OrderStatus.PENDING
    filled_price: Optional[float] = None
    filled_size: Optional[float] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    filled_at: Optional[datetime] = None
    fee: float = 0.0
    strategy: str = ""

    def is_filled(self) -> bool:
        return self.status == OrderStatus.FILLED

    def notional_value(self) -> float:
        price = self.filled_price or self.price or 0.0
        size = self.filled_size or self.size
        return price * size


def market_order(pair: str, side: OrderSide, size: float, strategy: str = "") -> Order:
    return Order(pair=pair, side=side, order_type=OrderType.MARKET, size=size, strategy=strategy)


def limit_order(pair: str, side: OrderSide, size: float, price: float, strategy: str = "") -> Order:
    return Order(pair=pair, side=side, order_type=OrderType.LIMIT, size=size, price=price, strategy=strategy)


def stop_limit_order(
    pair: str,
    side: OrderSide,
    size: float,
    stop_price: float,
    limit_price: float,
    strategy: str = "",
) -> Order:
    return Order(
        pair=pair,
        side=side,
        order_type=OrderType.STOP_LIMIT,
        size=size,
        stop_price=stop_price,
        price=limit_price,
        strategy=strategy,
    )
