# Trading Automation

[![Tests](https://github.com/rahulanand2/trading_automation/actions/workflows/tests.yml/badge.svg)](https://github.com/rahulanand2/trading_automation/actions/workflows/tests.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Safety-first automated trading system. It started as a Coinbase crypto bot and
is being extended into a multi-asset system (AlphaMachine V2).

- **Path B** — Spot trading via Coinbase Advanced Trade API (Python)
- **Path A** — On-chain execution via Coinbase AgentKit MCP (Node.js)
- **V2** — Prediction-market connectors (stocks and forex planned) with an
  LLM-assisted "brain" layer, all behind the same risk manager and
  paper-trading defaults

Requires Python 3.12+ (pandas-ta needs it). Node.js is only needed for the AgentKit path.

---

## Architecture

```
                        ┌─────────────────────────────┐
                        │     Claude Code Session      │
                        │  (coinbase-agentkit MCP)     │
                        └──────────────┬──────────────┘
                                       │ Path A: on-chain
                        ┌──────────────▼──────────────┐
                        │   agentkit/mcp_server.js     │
                        │  swap, transfer, balance,    │
                        │  price (Pyth oracle)         │
                        └─────────────────────────────┘

Path B: Spot Trading
────────────────────
Coinbase API
    │
    ▼
data/fetcher.py ──────► data/cache/*.parquet
    │
    ▼
data/preprocessor.py  (RSI, MACD, BB, EMA, ATR, volume)
    │
    ▼
strategies/*.py ──────► signal (-1 / 0 / 1) + signal_strength
    │
    ▼
risk/manager.py ──────► approve_trade() gate
    │                   (ATR sizing, daily loss, drawdown, correlation)
    ▼
execution/paper_trader.py   ← PAPER_TRADING=True (default)
execution/live_trader.py    ← LIVE_TRADING_ENABLED=True (gated)
    │
    ▼
monitor/telegram_alerts.py + monitor/dashboard.py
```

---

## Quick Start (5 steps)

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Edit .env — fill in COINBASE_API_KEY and COINBASE_API_SECRET

# 3. Download historical data
python scripts/download_data.py --pair BTC-USD --period 24months

# 4. Run backtest + optimisation
python scripts/run_backtest.py --strategy rsi_mean_reversion --pair BTC-USD

# 5. If backtest passes, start paper trading
python scripts/run_paper.py --strategy rsi_mean_reversion --pair BTC-USD
```

---

## Backtest First — Always

The system enforces a hard gate: you cannot run live trading until
`config/backtest_results.json` exists and `passed_thresholds` is `true`.

Minimum thresholds (defined in `config/settings.py`):

| Metric | Minimum |
|--------|---------|
| Sharpe Ratio (annualised) | ≥ 1.0 |
| Win Rate | ≥ 45% |
| Max Drawdown | ≤ 20% |
| OOS / IS Sharpe Ratio | ≥ 0.5 (overfitting guard) |
| Trade count | ≥ 200 |

The backtester uses **walk-forward optimisation** — not simple in-sample grid
search — to avoid overfitting. OOS parameters are selected, not IS parameters.

Fee assumptions baked in: 0.6% taker fee + 5 bps slippage per fill.
Signals at bar N execute at bar N+1 open (no look-ahead bias).

---

## How to Add a New Strategy

1. Create `strategies/my_strategy.py` inheriting `BaseStrategy`
2. Implement all abstract methods:
   - `generate_signals(df)` → adds `signal` (1/0/-1) and `signal_strength` (0–1) columns
   - `get_parameters()` → returns `dict`
   - `get_parameter_ranges()` → returns `dict[str, list]` for optimiser
3. Add to `STRATEGY_REGISTRY` in `scripts/run_backtest.py`, `run_paper.py`, `run_live.py`
4. Add tests to `tests/test_strategies.py`
5. Run backtest: `python scripts/run_backtest.py --strategy my_strategy --pair BTC-USD`

**Contract:** Signals must use only data up to bar N (no future leakage).
See `tests/test_strategies.py::test_no_lookahead_bias` for the automated check.

---

## Risk Parameters

All in `.env` / `config/settings.py`:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `MAX_PORTFOLIO_RISK_PER_TRADE` | 1% | Risk per trade (drives ATR-based sizing) |
| `MAX_DAILY_LOSS_PERCENT` | 3% | Halt all trading for the day if hit |
| `MAX_OPEN_POSITIONS` | 3 | Hard cap on concurrent positions |
| `MAX_POSITION_SIZE_PERCENT` | 15% | Max portfolio % in any single position |
| `STOP_LOSS_PERCENT` | 3% | Default stop-loss distance |
| `TAKE_PROFIT_PERCENT` | 9% | Default take-profit (1:3 R:R) |
| `MAX_ACCEPTABLE_DRAWDOWN` | 20% | Halt and alert if exceeded |

BTC and ETH are treated as correlated — the system will not open simultaneous
longs on both pairs.

---

## AlphaMachine V2 — Multi-Asset Extension

V2 code lives in its own directories and composes the V1 modules without
modifying them. Every V2 trade still goes through `risk/manager.py`, and every
connector runs in paper mode unless `ALPHA_MODE=live`.

| Directory | What it does |
|-----------|--------------|
| `brain/` | Orchestrator, probability engine (Betfair, weather and logical-arbitrage edges), news and regime detection |
| `connectors/` | Polymarket, Betfair and Opinion prediction markets, NOAA weather, FMP market data. Kalshi, Alpaca (stocks) and OANDA (forex) are placeholders for now |
| `hands/` | Market microstructure monitoring, including whale-order tracking |
| `common/` | Shared task queue, event bus, state store and data schemas |
| `forecasting/` | Feature building and forecasting models |

Scanners for V2 strategies live in `scripts/` (for example
`run_betfair_scanner.py`, `run_weather_scanner.py`, `run_arbitrage_scanner.py`).
See `AGENTS.md` for the agent-to-module mapping.

---

## AgentKit MCP — On-Chain Actions (Path A)

Setup (run once):

```bash
bash scripts/setup_agentkit_mcp.sh
```

After restarting Claude Code, use natural language:

```
"What is my wallet balance on Base network?"
"Get the current price of BTC"
"Show my last 10 on-chain transactions"
"Swap 0.01 ETH to USDC" ← requires CDP keys + spend limit check
```

Single-transaction spend limit: **$500** (override with `LARGE_TRANSACTION_CONFIRMED=true`).

---

## Running Tests

```bash
# All tests
python -m pytest tests/ -v

# Single file
python -m pytest tests/test_risk_manager.py -v

# Single test
python -m pytest tests/test_strategies.py::test_no_lookahead_bias -v
```

---

## Deployment (VPS + systemd)

```bash
# Create systemd service
sudo nano /etc/systemd/system/coinbase-paper.service
```

```ini
[Unit]
Description=Coinbase Paper Trader
After=network.target

[Service]
WorkingDirectory=/path/to/trading_automation
ExecStart=/usr/bin/python3 scripts/run_paper.py --strategy rsi_mean_reversion --pair BTC-USD
Restart=always
RestartSec=30
EnvironmentFile=/path/to/trading_automation/.env

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable coinbase-paper
sudo systemctl start coinbase-paper
sudo journalctl -u coinbase-paper -f
```

---

## Troubleshooting

**`LiveTradingNotAuthorisedException`**
Run backtests first. Check `config/backtest_results.json` for failure details.

**`No data available`**
Run `python scripts/download_data.py --pair BTC-USD`. Verify API keys in `.env`.

**`Only N bars after preprocessing`**
Download more data (`--period 24months`) or use a longer timeframe.

**`Telegram alerts not sending`**
Check `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env`.
The system silently suppresses missing keys — check `logs/trading_bot.log`.

**`coinbase-advanced-py` import error**
```bash
pip install coinbase-advanced-py --upgrade
```

---

## Records and Tax

UK CGT applies to crypto profits. The system logs all trades (paper and live) to:
- `logs/paper_trades.csv`
- `logs/live_trades.csv`

Retain these files for tax reporting purposes.

---

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup
and the safety rules, then pick an issue labelled
[`good first issue`](https://github.com/rahulanand2/trading_automation/labels/good%20first%20issue).
Report security problems privately as described in [SECURITY.md](SECURITY.md).

---

## Disclaimer

This software is for research and education. It is not financial advice.
Trading crypto, prediction markets and other assets can lose money, and
backtest results don't guarantee future performance. Run it in paper mode
first, and use live trading at your own risk.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
Copyright 2026 Rahul Anand.
