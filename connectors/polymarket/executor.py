"""
connectors/polymarket/executor.py — Trade execution on Polymarket.

Handles order placement, position tracking, and P&L calculation
via the CLOB API. Supports paper mode for simulation.

Factors in the 2% winner fee for all P&L calculations.
Uses web3.py for USDC.e balance checking on Polygon.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from connectors.polymarket.client import (
    PolymarketClient,
    PolymarketAPIError,
    OrderbookEmptyError,
)
from connectors.polymarket.config import (
    PAPER_FILL_SLIPPAGE_PCT,
    PAPER_MODE,
    PAPER_STARTING_BALANCE,
    POLYGON_RPC_URL,
    USDC_E_CONTRACT,
    USDC_E_DECIMALS,
    WINNER_FEE_PCT,
)

log = logging.getLogger("polymarket_executor")


@dataclass
class PolymarketFill:
    """Result of an order fill on Polymarket."""
    fill_id: str
    market_id: str
    token_type: str           # "YES" or "NO"
    side: str                 # "BUY" or "SELL"
    price: float              # Fill price (0.0-1.0)
    size_shares: float        # Number of shares filled
    cost_usd: float           # Total cost in USDC
    fees_usd: float = 0.0    # Estimated resolution fee impact
    order_type: str = "LIMIT"
    timestamp: str = ""
    success: bool = True
    error: str = ""


@dataclass
class PolymarketPosition:
    """An open position on Polymarket."""
    market_id: str
    question: str
    token_type: str           # "YES" or "NO"
    shares: float
    entry_price: float
    current_price: float
    cost_usd: float
    current_value_usd: float
    unrealized_pnl_usd: float
    unrealized_pnl_pct: float
    winner_fee_usd: float     # Estimated 2% fee if position wins
    net_pnl_usd: float        # PnL after winner fee


class PolymarketExecutor:
    """Executes trades on Polymarket via CLOB API.

    Supports paper mode for simulation without real orders.
    All P&L calculations factor in the 2% winner fee.

    Usage:
        executor = PolymarketExecutor(paper_mode=True)
        fill = executor.buy_yes(market_id, amount_usd=50.0)
        positions = executor.get_positions()
    """

    def __init__(
        self,
        client: Optional[PolymarketClient] = None,
        paper_mode: bool = PAPER_MODE,
        db_path: str = "data/polymarket_trades.db",
        paper_db_path: str = "data/paper_positions.db",
    ):
        self._client = client or PolymarketClient()
        self._paper_mode = paper_mode
        self._lock = threading.Lock()

        # Paper mode state (in-memory + SQLite)
        self._paper_balance = PAPER_STARTING_BALANCE if paper_mode else 0.0
        self._paper_positions: dict[str, dict] = {}  # key -> position data
        self._paper_fills: list[dict] = []
        self._open_orders: list[dict] = []

        # SQLite: trade history (both paper and live)
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db_conn = sqlite3.connect(db_path, check_same_thread=False)
        self._db_conn.execute("PRAGMA journal_mode=WAL")
        self._init_trades_schema()

        # SQLite: paper positions (persist across restarts)
        if paper_mode:
            Path(paper_db_path).parent.mkdir(parents=True, exist_ok=True)
            self._paper_db = sqlite3.connect(paper_db_path, check_same_thread=False)
            self._paper_db.execute("PRAGMA journal_mode=WAL")
            self._init_paper_schema()
            self._load_paper_state()
            log.info(f"Polymarket executor in PAPER mode (balance: ${self._paper_balance:.2f})")
        else:
            self._paper_db = None
            log.info("Polymarket executor in LIVE mode")

    # ── SQLite Schema ──────────────────────────────────────────────────

    def _init_trades_schema(self) -> None:
        self._db_conn.executescript("""
            CREATE TABLE IF NOT EXISTS trades (
                trade_id TEXT PRIMARY KEY,
                market_id TEXT NOT NULL,
                question TEXT DEFAULT '',
                direction TEXT NOT NULL,
                token_type TEXT NOT NULL,
                quantity REAL NOT NULL DEFAULT 0,
                entry_price REAL NOT NULL DEFAULT 0,
                exit_price REAL DEFAULT NULL,
                fees REAL NOT NULL DEFAULT 0,
                pnl REAL DEFAULT NULL,
                timestamp TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'paper'
            );
            CREATE INDEX IF NOT EXISTS idx_trades_market ON trades(market_id);
            CREATE INDEX IF NOT EXISTS idx_trades_ts ON trades(timestamp);
        """)
        self._db_conn.commit()

    def _init_paper_schema(self) -> None:
        self._paper_db.executescript("""
            CREATE TABLE IF NOT EXISTS positions (
                key TEXT PRIMARY KEY,
                market_id TEXT NOT NULL,
                token_type TEXT NOT NULL,
                shares REAL NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0,
                entry_price REAL NOT NULL DEFAULT 0,
                question TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS state (
                key TEXT PRIMARY KEY,
                value TEXT
            );
        """)
        self._paper_db.commit()

    def _load_paper_state(self) -> None:
        """Load paper positions and balance from SQLite on startup."""
        if not self._paper_db:
            return
        # Load balance
        row = self._paper_db.execute(
            "SELECT value FROM state WHERE key='balance'"
        ).fetchone()
        if row:
            self._paper_balance = float(row[0])
        # Load positions
        for r in self._paper_db.execute("SELECT * FROM positions").fetchall():
            key, market_id, token_type, shares, cost_usd, entry_price, question = r
            if shares > 0:
                self._paper_positions[key] = {
                    "market_id": market_id,
                    "token_type": token_type,
                    "shares": shares,
                    "cost_usd": cost_usd,
                    "entry_price": entry_price,
                    "question": question,
                }

    def _save_paper_state(self) -> None:
        """Persist paper positions and balance to SQLite."""
        if not self._paper_db:
            return
        with self._lock:
            self._paper_db.execute(
                "INSERT OR REPLACE INTO state (key, value) VALUES ('balance', ?)",
                (str(self._paper_balance),),
            )
            # Clear and re-insert all positions
            self._paper_db.execute("DELETE FROM positions")
            for key, pos in self._paper_positions.items():
                self._paper_db.execute(
                    "INSERT INTO positions (key, market_id, token_type, shares, cost_usd, entry_price, question) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (key, pos["market_id"], pos["token_type"], pos["shares"],
                     pos["cost_usd"], pos["entry_price"], pos.get("question", "")),
                )
            self._paper_db.commit()

    def _record_trade(self, fill_id: str, market_id: str, direction: str,
                      token_type: str, quantity: float, price: float,
                      fees: float = 0.0, pnl: float = None, question: str = "") -> None:
        """Write a trade record to the trades SQLite database."""
        mode = "paper" if self._paper_mode else "live"
        with self._lock:
            self._db_conn.execute(
                "INSERT OR REPLACE INTO trades "
                "(trade_id, market_id, question, direction, token_type, quantity, "
                "entry_price, fees, pnl, timestamp, mode) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (fill_id, market_id, question, direction, token_type,
                 quantity, price, fees, pnl,
                 datetime.now(timezone.utc).isoformat(), mode),
            )
            self._db_conn.commit()

    # ── Order Management ─────────────────────────────────────────────

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order.

        Args:
            order_id: The order ID to cancel.

        Returns:
            True if cancelled, False if not found.
        """
        if self._paper_mode:
            before = len(self._open_orders)
            self._open_orders = [o for o in self._open_orders if o.get("order_id") != order_id]
            return len(self._open_orders) < before

        # Live mode: cancel via CLOB
        if self._client._clob_client and self._client.is_authenticated():
            try:
                self._client._clob_client.cancel(order_id)
                return True
            except Exception as e:
                log.error(f"Cancel order {order_id} failed: {e}")
                return False
        return False

    def get_open_orders(self) -> list[dict]:
        """Get all pending (unfilled) orders.

        Returns:
            List of order dicts with order_id, market_id, side, price, size, status.
        """
        if self._paper_mode:
            return list(self._open_orders)

        # Live mode: query CLOB
        if self._client._clob_client and self._client.is_authenticated():
            try:
                orders = self._client._clob_client.get_orders()
                return orders if isinstance(orders, list) else []
            except Exception as e:
                log.error(f"Get open orders failed: {e}")
                return []
        return []

    def cancel_all_orders(self) -> int:
        """Cancel all pending orders (emergency).

        Returns:
            Number of orders cancelled.
        """
        if self._paper_mode:
            count = len(self._open_orders)
            self._open_orders.clear()
            return count

        # Live mode: cancel all via CLOB
        if self._client._clob_client and self._client.is_authenticated():
            try:
                self._client._clob_client.cancel_all()
                log.warning("EMERGENCY: All Polymarket orders cancelled")
                return -1  # Unknown count from API
            except Exception as e:
                log.error(f"Cancel all orders failed: {e}")
                return 0
        return 0

    def get_wallet_balance(self) -> dict:
        """Get wallet balance details.

        Returns:
            Dict with usdc_balance, mode (paper/live), and available flag.
        """
        balance = self.get_balance()
        return {
            "usdc_balance": balance,
            "mode": "paper" if self._paper_mode else "live",
            "available": balance > 0,
        }

    def close(self) -> None:
        """Close database connections."""
        if self._paper_mode:
            self._save_paper_state()
        with self._lock:
            self._db_conn.close()
            if self._paper_db:
                self._paper_db.close()

    # ── Order Placement ──────────────────────────────────────────────

    def buy_yes(
        self,
        market_id: str,
        amount_usd: float,
        max_price: Optional[float] = None,
        urgent: bool = False,
    ) -> PolymarketFill:
        """Buy YES shares on a market.

        Args:
            market_id: The condition_id of the market.
            amount_usd: Amount in USDC to spend.
            max_price: Max YES price to accept (None = use current).
            urgent: If True, use market order instead of limit.

        Returns:
            PolymarketFill with execution details.
        """
        return self._execute_order(
            market_id=market_id,
            token_type="YES",
            side="BUY",
            amount_usd=amount_usd,
            max_price=max_price,
            urgent=urgent,
        )

    def buy_no(
        self,
        market_id: str,
        amount_usd: float,
        max_price: Optional[float] = None,
        urgent: bool = False,
    ) -> PolymarketFill:
        """Buy NO shares on a market.

        Args:
            market_id: The condition_id of the market.
            amount_usd: Amount in USDC to spend.
            max_price: Max NO price to accept (None = use current).
            urgent: If True, use market order instead of limit.

        Returns:
            PolymarketFill with execution details.
        """
        return self._execute_order(
            market_id=market_id,
            token_type="NO",
            side="BUY",
            amount_usd=amount_usd,
            max_price=max_price,
            urgent=urgent,
        )

    def sell_position(
        self,
        market_id: str,
        token_type: str = "YES",
        urgent: bool = False,
    ) -> PolymarketFill:
        """Sell an existing position.

        Args:
            market_id: The condition_id of the market.
            token_type: "YES" or "NO".
            urgent: If True, use market order.

        Returns:
            PolymarketFill with execution details.
        """
        if self._paper_mode:
            return self._paper_sell(market_id, token_type)

        # Live mode — look up position and place sell order
        return self._execute_order(
            market_id=market_id,
            token_type=token_type,
            side="SELL",
            amount_usd=0,  # Sell all shares
            urgent=urgent,
        )

    def get_positions(self) -> list[PolymarketPosition]:
        """Get all open positions with current P&L.

        Returns:
            List of PolymarketPosition with entry_price, current_price,
            unrealized PnL (including 2% winner fee).
        """
        if self._paper_mode:
            return self._paper_get_positions()

        # Live mode — query CLOB API
        # Placeholder: live position querying requires authenticated API
        log.warning("Live position querying not yet implemented")
        return []

    def get_trade_history(self, since: Optional[str] = None) -> list[dict]:
        """Get historical fills.

        Args:
            since: ISO timestamp to filter from.

        Returns:
            List of fill dicts.
        """
        if self._paper_mode:
            if since:
                return [f for f in self._paper_fills if f.get("timestamp", "") >= since]
            return list(self._paper_fills)

        # Live mode — placeholder
        return []

    def get_balance(self) -> float:
        """Get available USDC balance.

        In paper mode: returns simulated balance.
        In live mode: queries USDC.e on Polygon via web3.
        """
        if self._paper_mode:
            return self._paper_balance

        return self._get_onchain_balance()

    # ── Internal: Order Execution ────────────────────────────────────

    def _execute_order(
        self,
        market_id: str,
        token_type: str,
        side: str,
        amount_usd: float,
        max_price: Optional[float] = None,
        urgent: bool = False,
    ) -> PolymarketFill:
        """Execute an order (paper or live)."""
        if self._paper_mode:
            if side == "SELL":
                return self._paper_sell(market_id, token_type)
            return self._paper_buy(market_id, token_type, amount_usd, max_price)

        return self._live_execute(
            market_id, token_type, side, amount_usd, max_price, urgent,
        )

    def _live_execute(
        self,
        market_id: str,
        token_type: str,
        side: str,
        amount_usd: float,
        max_price: Optional[float] = None,
        urgent: bool = False,
    ) -> PolymarketFill:
        """Execute via CLOB REST API."""
        fill_id = f"PM-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()

        try:
            # Get market details to find token_id
            market = self._client.get_market(market_id)
            tokens = market.get("tokens") or market.get("clobTokenIds") or []
            token_idx = 0 if token_type == "YES" else 1

            if isinstance(tokens, list) and len(tokens) > token_idx:
                token_id = (tokens[token_idx].get("token_id", "")
                           if isinstance(tokens[token_idx], dict)
                           else str(tokens[token_idx]))
            else:
                return PolymarketFill(
                    fill_id=fill_id, market_id=market_id,
                    token_type=token_type, side=side,
                    price=0, size_shares=0, cost_usd=0,
                    timestamp=now, success=False,
                    error="Could not resolve token_id from market",
                )

            # Get current price
            price_data = self._client.get_price(token_id)
            current_price = price_data["yes_price"]

            if max_price is not None and current_price > max_price:
                return PolymarketFill(
                    fill_id=fill_id, market_id=market_id,
                    token_type=token_type, side=side,
                    price=current_price, size_shares=0, cost_usd=0,
                    timestamp=now, success=False,
                    error=f"Price {current_price:.4f} exceeds max {max_price:.4f}",
                )

            # Calculate shares
            shares = amount_usd / current_price if current_price > 0 else 0
            order_type = "MARKET" if urgent else "LIMIT"

            # Place order via CLOB
            if self._client._clob_client and self._client.is_authenticated():
                try:
                    from py_clob_client.order_builder.constants import BUY, SELL
                    clob_side = BUY if side == "BUY" else SELL

                    order = self._client._clob_client.create_and_post_order(
                        token_id=token_id,
                        price=current_price,
                        size=shares,
                        side=clob_side,
                    )
                    log.info(f"CLOB order placed: {order}")

                    return PolymarketFill(
                        fill_id=order.get("id", fill_id),
                        market_id=market_id,
                        token_type=token_type, side=side,
                        price=current_price,
                        size_shares=shares,
                        cost_usd=amount_usd,
                        fees_usd=self._estimate_winner_fee(amount_usd, current_price),
                        order_type=order_type,
                        timestamp=now,
                    )
                except ImportError:
                    pass
                except Exception as e:
                    log.error(f"CLOB order placement failed: {e}")
                    return PolymarketFill(
                        fill_id=fill_id, market_id=market_id,
                        token_type=token_type, side=side,
                        price=current_price, size_shares=0, cost_usd=0,
                        timestamp=now, success=False,
                        error=f"Order placement failed: {e}",
                    )

            # Fallback: not authenticated
            return PolymarketFill(
                fill_id=fill_id, market_id=market_id,
                token_type=token_type, side=side,
                price=current_price, size_shares=0, cost_usd=0,
                timestamp=now, success=False,
                error="Not authenticated — set POLYMARKET_API_KEY and POLYMARKET_PRIVATE_KEY",
            )

        except Exception as e:
            log.error(f"Order execution error: {e}")
            return PolymarketFill(
                fill_id=fill_id, market_id=market_id,
                token_type=token_type, side=side,
                price=0, size_shares=0, cost_usd=0,
                timestamp=now, success=False, error=str(e),
            )

    # ── Paper Mode ───────────────────────────────────────────────────

    def _paper_buy(
        self,
        market_id: str,
        token_type: str,
        amount_usd: float,
        max_price: Optional[float] = None,
    ) -> PolymarketFill:
        """Simulate a buy order in paper mode."""
        fill_id = f"PAPER-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()

        if amount_usd > self._paper_balance:
            return PolymarketFill(
                fill_id=fill_id, market_id=market_id,
                token_type=token_type, side="BUY",
                price=0, size_shares=0, cost_usd=0,
                timestamp=now, success=False,
                error=f"Insufficient balance (${self._paper_balance:.2f} < ${amount_usd:.2f})",
            )

        market = {}
        sim_price = 0.5
        try:
            market = self._client.get_market(market_id)
            tokens = market.get("tokens") or market.get("clobTokenIds") or []
            token_idx = 0 if token_type == "YES" else 1

            if isinstance(tokens, list) and len(tokens) > token_idx:
                token_id = (tokens[token_idx].get("token_id", "")
                           if isinstance(tokens[token_idx], dict)
                           else str(tokens[token_idx]))
            else:
                token_id = ""

            # Get price
            if token_id:
                price_data = self._client.get_price(token_id)
                sim_price = price_data["yes_price"]
            else:
                outcome_prices = market.get("outcomePrices")
                if isinstance(outcome_prices, list) and len(outcome_prices) > token_idx:
                    sim_price = float(outcome_prices[token_idx])

        except Exception:
            pass

        # Apply simulated slippage
        sim_price = sim_price * (1.0 + PAPER_FILL_SLIPPAGE_PCT)
        sim_price = min(sim_price, 0.99)

        if max_price is not None and sim_price > max_price:
            return PolymarketFill(
                fill_id=fill_id, market_id=market_id,
                token_type=token_type, side="BUY",
                price=sim_price, size_shares=0, cost_usd=0,
                timestamp=now, success=False,
                error=f"Price {sim_price:.4f} exceeds max {max_price:.4f}",
            )

        shares = amount_usd / sim_price if sim_price > 0 else 0

        # Update paper state
        self._paper_balance -= amount_usd
        key = f"{market_id}_{token_type}"
        existing = self._paper_positions.get(key, {})
        old_shares = existing.get("shares", 0)
        old_cost = existing.get("cost_usd", 0)

        self._paper_positions[key] = {
            "market_id": market_id,
            "token_type": token_type,
            "shares": old_shares + shares,
            "cost_usd": old_cost + amount_usd,
            "entry_price": (old_cost + amount_usd) / (old_shares + shares) if (old_shares + shares) > 0 else sim_price,
            "question": market.get("question", "") if isinstance(market, dict) else "",
        }

        fill = PolymarketFill(
            fill_id=fill_id, market_id=market_id,
            token_type=token_type, side="BUY",
            price=sim_price, size_shares=shares,
            cost_usd=amount_usd,
            fees_usd=self._estimate_winner_fee(amount_usd, sim_price),
            order_type="LIMIT", timestamp=now,
        )
        self._paper_fills.append({
            "fill_id": fill_id, "market_id": market_id,
            "token_type": token_type, "side": "BUY",
            "price": sim_price, "shares": shares,
            "cost_usd": amount_usd, "timestamp": now,
        })
        log.info(
            f"PAPER BUY {token_type} on {market_id}: "
            f"{shares:.2f} shares @ ${sim_price:.4f} = ${amount_usd:.2f}"
        )
        self._record_trade(
            fill_id, market_id, "BUY", token_type, shares, sim_price,
            fees=fill.fees_usd,
            question=market.get("question", "") if isinstance(market, dict) else "",
        )
        self._save_paper_state()
        return fill

    def _paper_sell(self, market_id: str, token_type: str) -> PolymarketFill:
        """Simulate selling a position in paper mode."""
        fill_id = f"PAPER-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()
        key = f"{market_id}_{token_type}"

        position = self._paper_positions.get(key)
        if not position or position["shares"] <= 0:
            return PolymarketFill(
                fill_id=fill_id, market_id=market_id,
                token_type=token_type, side="SELL",
                price=0, size_shares=0, cost_usd=0,
                timestamp=now, success=False,
                error="No position to sell",
            )

        # Get current price
        try:
            market = self._client.get_market(market_id)
            tokens = market.get("tokens") or market.get("clobTokenIds") or []
            token_idx = 0 if token_type == "YES" else 1
            if isinstance(tokens, list) and len(tokens) > token_idx:
                token_id = (tokens[token_idx].get("token_id", "")
                           if isinstance(tokens[token_idx], dict)
                           else str(tokens[token_idx]))
                price_data = self._client.get_price(token_id)
                sell_price = price_data["yes_price"]
            else:
                sell_price = 0.5
        except Exception:
            sell_price = 0.5

        # Apply sell slippage (negative)
        sell_price = sell_price * (1.0 - PAPER_FILL_SLIPPAGE_PCT)
        sell_price = max(sell_price, 0.01)

        proceeds = position["shares"] * sell_price
        self._paper_balance += proceeds
        shares_sold = position["shares"]

        fill = PolymarketFill(
            fill_id=fill_id, market_id=market_id,
            token_type=token_type, side="SELL",
            price=sell_price, size_shares=shares_sold,
            cost_usd=proceeds, order_type="LIMIT", timestamp=now,
        )
        self._paper_fills.append({
            "fill_id": fill_id, "market_id": market_id,
            "token_type": token_type, "side": "SELL",
            "price": sell_price, "shares": shares_sold,
            "cost_usd": proceeds, "timestamp": now,
        })
        del self._paper_positions[key]

        # Calculate realized PnL
        pnl = proceeds - position["cost_usd"]

        log.info(
            f"PAPER SELL {token_type} on {market_id}: "
            f"{shares_sold:.2f} shares @ ${sell_price:.4f} = ${proceeds:.2f} (PnL: ${pnl:.2f})"
        )
        self._record_trade(
            fill_id, market_id, "SELL", token_type, shares_sold, sell_price,
            pnl=pnl,
            question=position.get("question", ""),
        )
        self._save_paper_state()
        return fill

    def _paper_get_positions(self) -> list[PolymarketPosition]:
        """Get paper positions with current P&L."""
        positions = []
        for key, pos in self._paper_positions.items():
            if pos["shares"] <= 0:
                continue

            # Try to get current price
            try:
                market = self._client.get_market(pos["market_id"])
                tokens = market.get("tokens") or market.get("clobTokenIds") or []
                token_idx = 0 if pos["token_type"] == "YES" else 1
                if isinstance(tokens, list) and len(tokens) > token_idx:
                    token_id = (tokens[token_idx].get("token_id", "")
                               if isinstance(tokens[token_idx], dict)
                               else str(tokens[token_idx]))
                    price_data = self._client.get_price(token_id)
                    current_price = price_data["yes_price"]
                else:
                    current_price = pos["entry_price"]
            except Exception:
                current_price = pos["entry_price"]

            current_value = pos["shares"] * current_price
            unrealized_pnl = current_value - pos["cost_usd"]
            unrealized_pnl_pct = (unrealized_pnl / pos["cost_usd"]) if pos["cost_usd"] > 0 else 0.0

            # Winner fee: if position wins (current_price > entry_price),
            # we'll owe 2% of the payout (shares * 1.0 - cost)
            winner_fee = 0.0
            if current_price > pos["entry_price"]:
                # Max payout is shares * $1.00
                potential_profit = pos["shares"] - pos["cost_usd"]
                winner_fee = max(0, potential_profit * WINNER_FEE_PCT)

            positions.append(PolymarketPosition(
                market_id=pos["market_id"],
                question=pos.get("question", ""),
                token_type=pos["token_type"],
                shares=pos["shares"],
                entry_price=pos["entry_price"],
                current_price=current_price,
                cost_usd=pos["cost_usd"],
                current_value_usd=current_value,
                unrealized_pnl_usd=unrealized_pnl,
                unrealized_pnl_pct=unrealized_pnl_pct,
                winner_fee_usd=winner_fee,
                net_pnl_usd=unrealized_pnl - winner_fee,
            ))
        return positions

    # ── On-chain Balance ─────────────────────────────────────────────

    def _get_onchain_balance(self) -> float:
        """Query USDC.e balance on Polygon via web3.py."""
        try:
            from web3 import Web3

            w3 = Web3(Web3.HTTPProvider(POLYGON_RPC_URL))
            if not w3.is_connected():
                log.warning("Cannot connect to Polygon RPC")
                return 0.0

            # Minimal ERC20 ABI for balanceOf
            erc20_abi = [
                {
                    "constant": True,
                    "inputs": [{"name": "_owner", "type": "address"}],
                    "name": "balanceOf",
                    "outputs": [{"name": "balance", "type": "uint256"}],
                    "type": "function",
                }
            ]

            contract = w3.eth.contract(
                address=Web3.to_checksum_address(USDC_E_CONTRACT),
                abi=erc20_abi,
            )

            # Derive address from private key
            from eth_account import Account
            account = Account.from_key(self._client._private_key)
            raw_balance = contract.functions.balanceOf(account.address).call()
            return raw_balance / (10 ** USDC_E_DECIMALS)

        except ImportError:
            log.debug("web3 not installed — cannot query on-chain balance")
            return 0.0
        except Exception as e:
            log.warning(f"Failed to query USDC.e balance: {e}")
            return 0.0

    # ── Fee Helpers ──────────────────────────────────────────────────

    @staticmethod
    def _estimate_winner_fee(cost_usd: float, price: float) -> float:
        """Estimate the 2% winner fee for a position.

        The fee is charged on the profit if the position wins (resolves YES
        for YES tokens, resolves NO for NO tokens). The fee applies to
        the difference between the payout ($1/share) and the cost.

        Args:
            cost_usd: Amount spent.
            price: Entry price per share.

        Returns:
            Estimated fee in USD.
        """
        if price <= 0 or price >= 1.0:
            return 0.0
        shares = cost_usd / price
        max_payout = shares * 1.0  # $1 per winning share
        potential_profit = max_payout - cost_usd
        return max(0.0, potential_profit * WINNER_FEE_PCT)

    @property
    def paper_mode(self) -> bool:
        return self._paper_mode

    @property
    def paper_balance(self) -> float:
        return self._paper_balance
