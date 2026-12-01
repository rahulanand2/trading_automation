"""
Centralised configuration — single source of truth for all settings.
Loads from .env, validates types, and enforces safety gates.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")


class LiveTradingNotAuthorisedException(Exception):
    """Raised when live trading prerequisites are not met."""


@dataclass
class Settings:
    # ── API credentials (presence-checked, never logged) ──────────────────────
    coinbase_api_key: str = field(default_factory=lambda: os.getenv("COINBASE_API_KEY", ""))
    coinbase_api_secret: str = field(default_factory=lambda: os.getenv("COINBASE_API_SECRET", ""))
    cdp_api_key_name: str = field(default_factory=lambda: os.getenv("CDP_API_KEY_NAME", ""))
    cdp_api_key_private_key: str = field(default_factory=lambda: os.getenv("CDP_API_KEY_PRIVATE_KEY", ""))

    # ── Trading config ─────────────────────────────────────────────────────────
    trading_pairs: list[str] = field(
        default_factory=lambda: os.getenv("TRADING_PAIRS", "BTC-USD,ETH-USD,SOL-USD").split(",")
    )
    primary_timeframe: str = field(default_factory=lambda: os.getenv("PRIMARY_TIMEFRAME", "1h"))
    paper_trading: bool = field(
        default_factory=lambda: os.getenv("PAPER_TRADING", "True").lower() == "true"
    )
    live_trading_enabled: bool = field(
        default_factory=lambda: os.getenv("LIVE_TRADING_ENABLED", "False").lower() == "true"
    )

    # ── Risk parameters ────────────────────────────────────────────────────────
    max_portfolio_risk_per_trade: float = field(
        default_factory=lambda: float(os.getenv("MAX_PORTFOLIO_RISK_PER_TRADE", "0.01"))
    )
    max_daily_loss_percent: float = field(
        default_factory=lambda: float(os.getenv("MAX_DAILY_LOSS_PERCENT", "0.03"))
    )
    max_open_positions: int = field(
        default_factory=lambda: int(os.getenv("MAX_OPEN_POSITIONS", "3"))
    )
    max_position_size_percent: float = field(
        default_factory=lambda: float(os.getenv("MAX_POSITION_SIZE_PERCENT", "0.15"))
    )
    stop_loss_percent: float = field(
        default_factory=lambda: float(os.getenv("STOP_LOSS_PERCENT", "0.03"))
    )
    take_profit_percent: float = field(
        default_factory=lambda: float(os.getenv("TAKE_PROFIT_PERCENT", "0.09"))
    )

    # ── Backtest thresholds ────────────────────────────────────────────────────
    min_sharpe_ratio: float = field(
        default_factory=lambda: float(os.getenv("MIN_SHARPE_RATIO", "1.0"))
    )
    min_win_rate: float = field(
        default_factory=lambda: float(os.getenv("MIN_WIN_RATE", "0.45"))
    )
    max_acceptable_drawdown: float = field(
        default_factory=lambda: float(os.getenv("MAX_ACCEPTABLE_DRAWDOWN", "0.20"))
    )
    min_trades_required: int = 200

    # ── Monitoring ─────────────────────────────────────────────────────────────
    telegram_bot_token: str = field(default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", ""))
    telegram_chat_id: str = field(default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", ""))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # -- LLM models -----------------------------------------------------------------
    llm_model_default: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL_DEFAULT") or "claude-sonnet-4-20250514"
    )
    llm_model_opus: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL_OPUS") or "claude-opus-4-20250514"
    )

    # ── Override flags ─────────────────────────────────────────────────────────
    override_drawdown_halt: bool = field(
        default_factory=lambda: os.getenv("OVERRIDE_DRAWDOWN_HALT", "False").lower() == "true"
    )
    large_transaction_confirmed: bool = field(
        default_factory=lambda: os.getenv("LARGE_TRANSACTION_CONFIRMED", "False").lower() == "true"
    )

    # ── Paths ──────────────────────────────────────────────────────────────────
    base_dir: Path = field(default_factory=lambda: BASE_DIR)
    cache_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "cache")
    reports_dir: Path = field(default_factory=lambda: BASE_DIR / "reports")
    logs_dir: Path = field(default_factory=lambda: BASE_DIR / "logs")
    backtest_results_path: Path = field(
        default_factory=lambda: BASE_DIR / "config" / "backtest_results.json"
    )
    optimised_params_path: Path = field(
        default_factory=lambda: BASE_DIR / "config" / "optimised_params.json"
    )

    def __post_init__(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def validate_live_trading_prerequisites(self) -> None:
        """
        Hard gate before any live order can be placed.
        Raises LiveTradingNotAuthorisedException with a clear reason if any check fails.
        """
        errors: list[str] = []

        if self.paper_trading:
            errors.append("PAPER_TRADING is True — set to False when ready for live trading.")

        if not self.live_trading_enabled:
            errors.append("LIVE_TRADING_ENABLED is False — must be explicitly set to True.")

        if not self.coinbase_api_key or not self.coinbase_api_secret:
            errors.append("COINBASE_API_KEY or COINBASE_API_SECRET is missing.")

        if not self.backtest_results_path.exists():
            errors.append(
                f"Backtest results not found at {self.backtest_results_path}. "
                "Run: python scripts/run_backtest.py first."
            )
        else:
            with open(self.backtest_results_path) as f:
                results = json.load(f)
            if not results.get("passed_thresholds", False):
                failed = results.get("failed_metrics", [])
                errors.append(
                    f"Backtest thresholds not met. Failed metrics: {failed}. "
                    "Improve strategy and re-run backtests."
                )

        if errors:
            msg = "\n".join(f"  ✗ {e}" for e in errors)
            raise LiveTradingNotAuthorisedException(
                f"\n⛔ Live trading blocked — prerequisites not met:\n{msg}"
            )

    def has_telegram(self) -> bool:
        return bool(self.telegram_bot_token and self.telegram_chat_id)

    def __str__(self) -> str:
        return (
            f"Settings("
            f"pairs={self.trading_pairs}, "
            f"timeframe={self.primary_timeframe}, "
            f"paper={self.paper_trading}, "
            f"live_enabled={self.live_trading_enabled})"
        )


# Module-level singleton — import this everywhere
settings = Settings()
