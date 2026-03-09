"""
TelegramAlerter — sends formatted trade and risk alerts via Telegram Bot API.

All methods are non-blocking (fire-and-forget). Failures are logged but never
raise exceptions, so alerting issues never interrupt trading.
"""
from __future__ import annotations

import logging
import traceback
from typing import Optional

from config.settings import settings

logger = logging.getLogger(__name__)


class TelegramAlerter:
    """
    Sends Telegram messages for trade events, risk alerts, and daily summaries.
    Silently no-ops if TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID are not configured.
    """

    def __init__(self) -> None:
        self._enabled = settings.has_telegram()
        if not self._enabled:
            logger.debug("Telegram alerts disabled (keys not configured).")

    def send_trade_opened(
        self,
        pair: str,
        side: str,
        size: float,
        price: float,
        strategy: str,
        paper: bool = True,
    ) -> None:
        mode = "📝 PAPER" if paper else "💰 LIVE"
        icon = "🟢" if side.upper() == "BUY" else "🔴"
        msg = (
            f"{icon} {mode} Trade Opened\n"
            f"Pair: {pair}\n"
            f"Side: {side.upper()}\n"
            f"Size: {size:.6f}\n"
            f"Price: ${price:,.2f}\n"
            f"Strategy: {strategy}\n"
            f"Value: ${size * price:,.2f}"
        )
        self._send(msg)

    def send_trade_closed(
        self,
        pair: str,
        side: str,
        size: float,
        entry: float,
        exit_price: float,
        pnl: float,
        pnl_percent: float,
        paper: bool = True,
    ) -> None:
        mode = "📝 PAPER" if paper else "💰 LIVE"
        icon = "✅" if pnl >= 0 else "❌"
        sign = "+" if pnl >= 0 else ""
        msg = (
            f"{icon} {mode} Trade Closed\n"
            f"Pair: {pair} | {side.upper()}\n"
            f"Entry: ${entry:,.2f} → Exit: ${exit_price:,.2f}\n"
            f"P&L: {sign}${pnl:,.2f} ({sign}{pnl_percent:.2f}%)\n"
            f"Size: {size:.6f}"
        )
        self._send(msg)

    def send_daily_summary(
        self,
        total_pnl: float,
        win_rate: float,
        open_positions: int,
        portfolio_value: float,
    ) -> None:
        sign = "+" if total_pnl >= 0 else ""
        icon = "📈" if total_pnl >= 0 else "📉"
        msg = (
            f"{icon} Daily Summary\n"
            f"Daily P&L: {sign}${total_pnl:,.2f}\n"
            f"Win Rate (today): {win_rate:.1f}%\n"
            f"Open Positions: {open_positions}\n"
            f"Portfolio Value: ${portfolio_value:,.2f}"
        )
        self._send(msg)

    def send_risk_alert(self, alert_type: str, message: str) -> None:
        msg = f"🚨 Risk Alert — {alert_type}\n{message}"
        self._send(msg)

    def send_error(self, error_message: str, tb: Optional[str] = None) -> None:
        msg = f"⚠️ System Error\n{error_message}"
        if tb:
            # Truncate long tracebacks
            msg += f"\n\n```\n{tb[-800:]}\n```"
        self._send(msg)

    def send_message(self, text: str) -> None:
        """Send a raw custom message."""
        self._send(text)

    # ─────────────────────────────────────────────────────────────────────────

    def _send(self, text: str) -> None:
        if not self._enabled:
            logger.debug(f"[Telegram suppressed] {text[:80]}")
            return
        try:
            import asyncio
            asyncio.run(self._send_async(text))
        except RuntimeError:
            # Already inside an event loop (e.g. pytest-asyncio)
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(asyncio.run, self._send_async(text))
                future.result(timeout=10)
        except Exception as e:
            logger.warning(f"Telegram send failed: {e}")

    async def _send_async(self, text: str) -> None:
        try:
            from telegram import Bot
            bot = Bot(token=settings.telegram_bot_token)
            await bot.send_message(
                chat_id=settings.telegram_chat_id,
                text=text,
                parse_mode="Markdown",
            )
        except Exception as e:
            logger.warning(f"Telegram async send failed: {e}")
