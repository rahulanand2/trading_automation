"""
connectors/polymarket/config.py — Polymarket connector configuration.

All API keys and URLs from environment variables.
Fee constants and default values for paper trading mode.
"""
from __future__ import annotations

import os

# ── API Configuration ────────────────────────────────────────────────
POLYMARKET_API_KEY = os.getenv("POLYMARKET_API_KEY", "")
POLYMARKET_PRIVATE_KEY = os.getenv("POLYMARKET_PRIVATE_KEY", "")
POLYMARKET_PROXY_URL = os.getenv("POLYMARKET_PROXY_URL", "")

# ── Endpoints ────────────────────────────────────────────────────────
CLOB_BASE_URL = "https://clob.polymarket.com"
GAMMA_BASE_URL = "https://gamma-api.polymarket.com"
WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"

# ── Polygon RPC (for USDC.e balance checks) ─────────────────────────
POLYGON_RPC_URL = os.getenv("POLYGON_RPC_URL", "https://polygon-rpc.com")
USDC_E_CONTRACT = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"
USDC_E_DECIMALS = 6

# ── Fees ─────────────────────────────────────────────────────────────
WINNER_FEE_PCT = 0.02       # 2% fee on winning positions
MAKER_FEE_PCT = 0.0         # No maker fee on CLOB
TAKER_FEE_PCT = 0.0         # No taker fee on CLOB (fee is on resolution)

# ── Rate Limiting ────────────────────────────────────────────────────
MAX_REQUESTS_PER_SECOND = 10
BACKOFF_BASE_S = 1.0
BACKOFF_MAX_S = 60.0
BACKOFF_MULTIPLIER = 2.0

# ── Market Categories ────────────────────────────────────────────────
SUPPORTED_CATEGORIES = [
    "crypto",
    "politics",
    "weather",
    "sports",
    "economics",
    "science",
    "entertainment",
    "business",
]

# ── Paper Trading Defaults ───────────────────────────────────────────
# ALPHA_MODE env var controls paper vs live: "paper" (default) or "live"
_alpha_mode = os.getenv("ALPHA_MODE", "paper").lower()
PAPER_MODE = _alpha_mode != "live"
PAPER_FILL_SLIPPAGE_PCT = 0.005   # 0.5% simulated slippage in paper mode
PAPER_STARTING_BALANCE = 1000.0   # $1000 USDC paper balance

# ── Retry / Resilience ──────────────────────────────────────────────
MAX_RETRIES = 3                   # Retry transient errors (5xx, timeout)
REQUEST_TIMEOUT_S = 10            # Per-request timeout
WS_MAX_RECONNECT_ATTEMPTS = 10   # Max WebSocket reconnection attempts

# ── WebSocket ────────────────────────────────────────────────────────
WS_RECONNECT_DELAY_S = 3.0
WS_RECONNECT_MAX_DELAY_S = 60.0
WS_PING_INTERVAL_S = 30.0
