"""
LiveTrader — real order execution via Coinbase Advanced Trade API.

⛔ GATED: This module validates live trading prerequisites on import.
   It will raise LiveTradingNotAuthorisedException if:
     - PAPER_TRADING is True
     - LIVE_TRADING_ENABLED is False
     - Backtest results don't exist or haven't passed thresholds
     - API keys are missing

All order methods log full request/response and retry once on transient errors.
On any unexpected error, all open orders are cancelled and trading halts.
"""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from config.settings import settings
from execution.order_types import Order, OrderSide, OrderStatus, OrderType
from monitor.telegram_alerts import TelegramAlerter
from risk.manager import RiskManager

logger = logging.getLogger(__name__)

# Prerequisites are checked at instantiation time, not import time,
# so that test suites can still import this module safely.


class LiveTrader:
    """
    Live order execution. Identical interface to PaperTrader — swap by changing
    instantiation in run_live.py.
    """

    def __init__(self, risk_manager: RiskManager, strategy_name: str = "unknown") -> None:
        # Hard gate — raises if prerequisites not met
        settings.validate_live_trading_prerequisites()

        self.risk_manager = risk_manager
        self.strategy_name = strategy_name
        self.alerter = TelegramAlerter()
        self.open_orders: dict[str, Order] = {}
        self.open_positions: dict[str, dict] = {}
        self._client = self._init_client()
        logger.warning(
            "🔴 LiveTrader initialised — REAL ORDERS WILL BE PLACED. "
            "Ensure you have reviewed backtest results and completed paper trading."
        )
        self.alerter.send_message(
            f"🔴 Live trading session started\n"
            f"Strategy: {strategy_name}\n"
            f"Pairs: {', '.join(settings.trading_pairs)}"
        )

    def _init_client(self):
        from coinbase.rest import RESTClient
        return RESTClient(
            api_key=settings.coinbase_api_key,
            api_secret=settings.coinbase_api_secret,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Order management
    # ─────────────────────────────────────────────────────────────────────────

    def place_market_order(self, pair: str, side: OrderSide, size: float) -> Optional[Order]:
        order = Order(
            pair=pair,
            side=side,
            order_type=OrderType.MARKET,
            size=size,
            order_id=str(uuid.uuid4()),
            strategy=self.strategy_name,
        )
        return self._execute_with_retry(order, self._place_market)

    def place_limit_order(self, pair: str, side: OrderSide, size: float, price: float) -> Optional[Order]:
        order = Order(
            pair=pair,
            side=side,
            order_type=OrderType.LIMIT,
            size=size,
            price=price,
            order_id=str(uuid.uuid4()),
            strategy=self.strategy_name,
        )
        return self._execute_with_retry(order, self._place_limit)

    def place_stop_loss(self, pair: str, side: OrderSide, size: float, stop_price: float) -> Optional[Order]:
        order = Order(
            pair=pair,
            side=side,
            order_type=OrderType.STOP_LIMIT,
            size=size,
            stop_price=stop_price,
            price=stop_price * 0.999,  # Limit slightly below stop to ensure fill
            order_id=str(uuid.uuid4()),
            strategy=self.strategy_name,
        )
        return self._execute_with_retry(order, self._place_stop_limit)

    def cancel_order(self, order_id: str) -> bool:
        try:
            logger.info(f"Cancelling order {order_id}")
            self._client.cancel_orders(order_ids=[order_id])
            if order_id in self.open_orders:
                self.open_orders[order_id].status = OrderStatus.CANCELLED
            return True
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            return False

    def cancel_all_orders(self) -> None:
        """Emergency: cancel all open orders. Called on errors and shutdown."""
        if not self.open_orders:
            return
        order_ids = list(self.open_orders.keys())
        try:
            logger.warning(f"Cancelling all {len(order_ids)} open orders.")
            self._client.cancel_orders(order_ids=order_ids)
            for oid in order_ids:
                if oid in self.open_orders:
                    self.open_orders[oid].status = OrderStatus.CANCELLED
            self.open_orders.clear()
            self.alerter.send_risk_alert("ALL_ORDERS_CANCELLED", f"Cancelled {len(order_ids)} orders.")
        except Exception as e:
            logger.critical(f"Failed to cancel all orders: {e}")
            self.alerter.send_error(f"CRITICAL: Failed to cancel orders: {e}")

    def get_open_orders(self) -> dict:
        try:
            response = self._client.list_orders(order_status=["OPEN"])
            return {o.order_id: o for o in getattr(response, "orders", [])}
        except Exception as e:
            logger.error(f"Failed to fetch open orders: {e}")
            return {}

    def get_portfolio_balance(self) -> dict:
        try:
            response = self._client.get_portfolios()
            portfolios = getattr(response, "portfolios", [])
            if portfolios:
                breakdown = self._client.get_portfolio_breakdown(portfolio_uuid=portfolios[0].uuid)
                return {"raw": breakdown, "mode": "live"}
        except Exception as e:
            logger.error(f"Failed to fetch portfolio balance: {e}")
        return {"value": self.risk_manager.portfolio_value, "mode": "live"}

    # ─────────────────────────────────────────────────────────────────────────
    # Internal execution helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _execute_with_retry(self, order: Order, place_fn) -> Optional[Order]:
        for attempt in range(2):
            try:
                result = place_fn(order)
                self.open_orders[order.order_id] = order
                self.alerter.send_trade_opened(
                    pair=order.pair,
                    side=order.side.value,
                    size=order.size,
                    price=order.filled_price or order.price or 0,
                    strategy=self.strategy_name,
                    paper=False,
                )
                return order
            except Exception as e:
                if attempt == 0:
                    logger.warning(f"Order attempt 1 failed: {e}. Retrying...")
                    time.sleep(1)
                else:
                    logger.error(f"Order failed after retry: {e}")
                    self._emergency_halt(str(e))
                    return None
        return None

    def _place_market(self, order: Order):
        client_order_id = str(uuid.uuid4())
        side = "BUY" if order.side == OrderSide.BUY else "SELL"
        logger.info(f"[LIVE] Market {side} {order.size} {order.pair}")
        response = self._client.market_order(
            client_order_id=client_order_id,
            product_id=order.pair,
            side=side,
            base_size=str(order.size),
        )
        logger.info(f"Market order response: {response}")
        return response

    def _place_limit(self, order: Order):
        client_order_id = str(uuid.uuid4())
        side = "BUY" if order.side == OrderSide.BUY else "SELL"
        logger.info(f"[LIVE] Limit {side} {order.size} {order.pair} @ {order.price}")
        response = self._client.limit_order_gtc(
            client_order_id=client_order_id,
            product_id=order.pair,
            side=side,
            base_size=str(order.size),
            limit_price=str(order.price),
        )
        logger.info(f"Limit order response: {response}")
        return response

    def _place_stop_limit(self, order: Order):
        client_order_id = str(uuid.uuid4())
        side = "BUY" if order.side == OrderSide.BUY else "SELL"
        logger.info(f"[LIVE] Stop-limit {side} {order.size} {order.pair} stop={order.stop_price}")
        response = self._client.stop_limit_order_gtc(
            client_order_id=client_order_id,
            product_id=order.pair,
            side=side,
            base_size=str(order.size),
            limit_price=str(order.price),
            stop_price=str(order.stop_price),
            stop_direction="STOP_DIRECTION_STOP_DOWN" if side == "SELL" else "STOP_DIRECTION_STOP_UP",
        )
        logger.info(f"Stop-limit order response: {response}")
        return response

    def _emergency_halt(self, reason: str) -> None:
        """On critical error: cancel all orders, halt trading, alert."""
        logger.critical(f"Emergency halt triggered: {reason}")
        self.cancel_all_orders()
        self.risk_manager.trading_halted = True
        self.risk_manager.halt_reason = f"Emergency halt: {reason}"
        self.alerter.send_error(f"Emergency halt triggered: {reason}")
