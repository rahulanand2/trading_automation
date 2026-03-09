"""
PaperTrader — full paper trading simulation with identical interface to LiveTrader.

Simulates fills at next-bar open + slippage, applies real Coinbase fees, and logs
every trade to logs/paper_trades.csv. Sends Telegram alerts for monitoring.
"""
from __future__ import annotations

import csv
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from config.settings import settings
from execution.order_types import Order, OrderSide, OrderStatus, OrderType
from monitor.telegram_alerts import TelegramAlerter
from risk.manager import RiskManager

logger = logging.getLogger(__name__)

SLIPPAGE_BPS = 5
TAKER_FEE_RATE = 0.006  # Coinbase taker fee
MAKER_FEE_RATE = 0.004  # Coinbase maker fee (limit orders)
FEE_RATE = TAKER_FEE_RATE  # Default for backward compat


class PaperTrader:
    """
    Paper trading engine. Mirrors LiveTrader's interface — swap in LiveTrader
    by changing the class without modifying any other code.
    """

    def __init__(self, risk_manager: RiskManager, strategy_name: str = "unknown") -> None:
        self.risk_manager = risk_manager
        self.strategy_name = strategy_name
        self.alerter = TelegramAlerter()
        self.open_orders: dict[str, Order] = {}
        self.open_positions: dict[str, dict] = {}
        self.trade_log_path = settings.logs_dir / "paper_trades.csv"
        self._init_log_file()

    # ─────────────────────────────────────────────────────────────────────────
    # Public interface (mirrors LiveTrader)
    # ─────────────────────────────────────────────────────────────────────────

    def place_market_order(self, pair: str, side: OrderSide, size: float) -> Order:
        order = Order(
            pair=pair,
            side=side,
            order_type=OrderType.MARKET,
            size=size,
            order_id=str(uuid.uuid4()),
            strategy=self.strategy_name,
        )
        self.open_orders[order.order_id] = order
        return order

    def place_limit_order(self, pair: str, side: OrderSide, size: float, price: float) -> Order:
        """Place a limit order at the specified price. Uses maker fee rate."""
        order = Order(
            pair=pair,
            side=side,
            order_type=OrderType.LIMIT,
            size=size,
            price=price,
            order_id=str(uuid.uuid4()),
            strategy=self.strategy_name,
        )
        self.open_orders[order.order_id] = order
        return order

    def fill_pending_orders(self, current_bar: pd.Series) -> list[Order]:
        """
        Call this at each new bar to simulate fill at bar's open price.
        Returns list of newly filled orders.
        """
        filled = []
        for order_id, order in list(self.open_orders.items()):
            fill_price = self._simulate_fill(order, current_bar)
            if fill_price is None:
                continue

            fee_rate = MAKER_FEE_RATE if order.order_type == OrderType.LIMIT else TAKER_FEE_RATE
            fee = abs(fill_price * order.size) * fee_rate
            order.filled_price = fill_price
            order.filled_size = order.size
            order.fee = fee
            order.status = OrderStatus.FILLED
            order.filled_at = datetime.now(timezone.utc)

            self.risk_manager.portfolio_value -= fee

            # Track open position
            if order.side == OrderSide.BUY:
                self.open_positions[order.pair] = {
                    "side": 1,
                    "entry_price": fill_price,
                    "size": order.size,
                    "entry_time": order.filled_at,
                    "stop_loss": fill_price * (1 - settings.stop_loss_percent),
                    "take_profit": fill_price * (1 + settings.take_profit_percent),
                }
            else:
                # Close existing long position if it exists
                if order.pair in self.open_positions:
                    pos = self.open_positions.pop(order.pair)
                    pnl = (fill_price - pos["entry_price"]) * pos["size"] - fee - (pos["entry_price"] * pos["size"] * FEE_RATE)
                    pnl_pct = pnl / (pos["entry_price"] * pos["size"]) * 100
                    self._log_trade(order, pos, fill_price, pnl, pnl_pct)
                    self.risk_manager.update_daily_pnl(pnl)
                    self.alerter.send_trade_closed(
                        pair=order.pair,
                        side="SELL",
                        size=order.size,
                        entry=pos["entry_price"],
                        exit_price=fill_price,
                        pnl=pnl,
                        pnl_percent=pnl_pct,
                        paper=True,
                    )

            del self.open_orders[order_id]
            filled.append(order)

            logger.info(
                f"[PAPER] {order.side.value} {order.size:.6f} {order.pair} @ ${fill_price:,.2f} "
                f"(fee: ${fee:.2f})"
            )
            self.alerter.send_trade_opened(
                pair=order.pair,
                side=order.side.value,
                size=order.size,
                price=fill_price,
                strategy=self.strategy_name,
                paper=True,
            )

        return filled

    def check_stop_loss_take_profit(self, current_bar: pd.Series) -> None:
        """Check and close positions that hit SL/TP on the current bar."""
        for pair, pos in list(self.open_positions.items()):
            low, high = current_bar.get("low", 0), current_bar.get("high", float("inf"))
            sl_hit = low <= pos["stop_loss"]
            tp_hit = high >= pos["take_profit"]
            if sl_hit or tp_hit:
                exit_price = pos["stop_loss"] if sl_hit else pos["take_profit"]
                reason = "stop_loss" if sl_hit else "take_profit"
                size = pos["size"]
                fee = exit_price * size * FEE_RATE
                pnl = (exit_price - pos["entry_price"]) * size - fee
                pnl_pct = pnl / (pos["entry_price"] * size) * 100
                self._log_trade_direct(pair, pos, exit_price, pnl, pnl_pct, reason)
                self.risk_manager.update_daily_pnl(pnl)
                del self.open_positions[pair]
                logger.info(f"[PAPER] {reason.upper()} hit for {pair}: P&L ${pnl:.2f} ({pnl_pct:.2f}%)")

    def get_portfolio_balance(self) -> dict:
        return {
            "value": self.risk_manager.portfolio_value,
            "open_positions": len(self.open_positions),
            "mode": "paper",
        }

    def get_open_orders(self) -> dict:
        return dict(self.open_orders)

    def cancel_all_orders(self) -> None:
        for order in self.open_orders.values():
            order.status = OrderStatus.CANCELLED
        cancelled_count = len(self.open_orders)
        self.open_orders.clear()
        logger.info(f"[PAPER] Cancelled {cancelled_count} pending orders.")

    # ─────────────────────────────────────────────────────────────────────────

    def _simulate_fill(self, order: Order, bar: pd.Series) -> Optional[float]:
        base_price = bar.get("open", bar.get("close", None))
        if base_price is None:
            return None
        slippage = SLIPPAGE_BPS / 10_000
        if order.side == OrderSide.BUY:
            return base_price * (1 + slippage)
        return base_price * (1 - slippage)

    def _init_log_file(self) -> None:
        if not self.trade_log_path.exists():
            settings.logs_dir.mkdir(parents=True, exist_ok=True)
            with open(self.trade_log_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "pair", "side", "size", "entry_price", "exit_price",
                    "pnl", "pnl_pct", "entry_time", "exit_time", "exit_reason", "strategy",
                ])
                writer.writeheader()

    def _log_trade(self, order: Order, pos: dict, exit_price: float, pnl: float, pnl_pct: float) -> None:
        self._log_trade_direct(order.pair, pos, exit_price, pnl, pnl_pct, "signal")

    def _log_trade_direct(
        self, pair: str, pos: dict, exit_price: float, pnl: float, pnl_pct: float, reason: str
    ) -> None:
        row = {
            "pair": pair,
            "side": "BUY" if pos["side"] > 0 else "SELL",
            "size": pos["size"],
            "entry_price": pos["entry_price"],
            "exit_price": exit_price,
            "pnl": round(pnl, 4),
            "pnl_pct": round(pnl_pct, 4),
            "entry_time": pos.get("entry_time", ""),
            "exit_time": datetime.now(timezone.utc).isoformat(),
            "exit_reason": reason,
            "strategy": self.strategy_name,
        }
        try:
            with open(self.trade_log_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writerow(row)
        except Exception as e:
            logger.error(f"Failed to write trade log: {e}")
