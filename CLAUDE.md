# CLAUDE.md — Coinbase Trading Bot Project

> This file is automatically loaded by Claude Code at the start of every session.
> It contains all project context, rules, and conventions you must follow.

---

## Project Identity

**Name:** `coinbase-trading-bot`
**Purpose:** Dual-path automated crypto trading system — spot trading via Coinbase Advanced API (Path B) + on-chain execution via Coinbase AgentKit MCP (Path A)
**Owner:** Rahul
**Stack:** Python 3.11+, coinbase-advanced-py, pandas-ta, Node.js (AgentKit MCP)
**Status Tracking:** Always check `config/backtest_results.json` before any execution work

---

## Absolute Rules — Never Break These

### Rule 1: Backtest Gate
You must **never write or modify `execution/live_trader.py`** unless `config/backtest_results.json` exists AND `passed_thresholds` is `true`. If the file doesn't exist or thresholds fail, stop and tell the user to run backtests first. The PostToolUse hook will also enforce this automatically.

### Rule 2: Secrets Are Sacred
Never read, print, log, or reference the contents of `.env`, `.env.*`, `secrets/`, or any `*.pem` / `*.key` file. If you need to check whether a key is configured, check for the environment variable name only — never its value.

### Rule 3: Paper Before Live
`PAPER_TRADING` defaults to `True` and `LIVE_TRADING_ENABLED` defaults to `False`. Never suggest changing these to production values unless the user has completed at minimum 4 weeks of paper trading AND backtests pass all thresholds defined in `config/settings.py`.

### Rule 4: Risk Manager Is Non-Negotiable
Every trade execution path — paper or live — must pass through `risk/manager.py`'s `approve_trade()` method. No exceptions. If you're adding a new execution path, wire it through RiskManager first.

### Rule 5: Conservative Choices
When you face an ambiguous architectural decision, always choose the more conservative option and document your reasoning in a comment. Speed-to-market is less important than correctness in a financial system.

---

## Architecture at a Glance

```
coinbase-trading-bot/
│
├── config/settings.py          ← Single source of truth for all config
├── data/
│   ├── fetcher.py              ← Coinbase API candle fetcher (paginated, cached)
│   └── preprocessor.py         ← OHLCV → indicators (RSI, MACD, BB, EMA, ATR)
│
├── strategies/                 ← All strategies inherit base_strategy.py
│   ├── rsi_mean_reversion.py   ← RSI + EMA trend filter
│   ├── bollinger_breakout.py   ← BB squeeze breakout
│   ├── macd_trend_follow.py    ← MACD + dual EMA
│   └── grid_dca.py             ← DCA grid (sideways markets)
│
├── backtester/                 ← THE MOST IMPORTANT MODULE
│   ├── engine.py               ← Vectorised, slippage + fee aware
│   ├── metrics.py              ← Sharpe, Sortino, Calmar, drawdown, win rate
│   ├── optimizer.py            ← Walk-forward optimisation (anti-overfitting)
│   └── reporter.py             ← HTML report generator (plotly charts)
│
├── risk/manager.py             ← ATR sizing, daily loss halt, drawdown circuit breaker
│
├── execution/
│   ├── paper_trader.py         ← Mirrors live_trader.py interface, no real orders
│   └── live_trader.py          ← GATED: requires backtest pass + LIVE_TRADING_ENABLED=True
│
├── agentkit/
│   ├── mcp_server.js           ← Registered MCP: on-chain swaps via Claude Code
│   └── onchain_actions.js      ← Wallet balance, swap, transfer, price (Pyth oracle)
│
├── monitor/
│   ├── telegram_alerts.py      ← Trade/risk/daily summary alerts
│   └── dashboard.py            ← Rich CLI dashboard
│
└── scripts/
    ├── download_data.py        ← Fetch + cache historical OHLCV
    ├── run_backtest.py         ← Entry: backtest + optimise + report
    ├── run_paper.py            ← Entry: paper trading loop
    └── run_live.py             ← Entry: live trading (double-gated)
```

---

## Data Flow

```
Coinbase API → fetcher.py → [parquet cache] → preprocessor.py
→ indicators DataFrame → strategy.generate_signals()
→ signals → risk/manager.approve_trade()
→ if approved → execution/paper_trader.py OR live_trader.py
→ trade result → monitor/telegram_alerts.py + logs/
```

---

## Backtest Minimum Thresholds

Defined in `config/settings.py` and enforced by the live trading gate:

| Metric | Minimum Required |
|---|---|
| Sharpe Ratio (annualised) | ≥ 1.0 |
| Win Rate | ≥ 45% |
| Max Drawdown | ≤ 20% |
| OOS / IS Sharpe Ratio | ≥ 0.5 (overfitting guard) |
| Minimum Trades in Backtest | ≥ 200 |

If any threshold fails, `backtest_results.json` will set `"passed_thresholds": false` and live trading is blocked.

---

## Strategy Design Contract

Every strategy MUST:
1. Inherit from `strategies/base_strategy.py`
2. Implement `generate_signals(df) -> pd.DataFrame` — adds `signal` (-1/0/1) and `signal_strength` (0.0–1.0) columns
3. Implement `get_parameters() -> dict`
4. Implement `get_parameter_ranges() -> dict` (for walk-forward optimiser)
5. Never look at data beyond the current bar (no future leakage)
6. Have corresponding tests in `tests/test_strategies.py`

---

## Risk Management Parameters

All defined in `.env` / `config/settings.py`:

```
MAX_PORTFOLIO_RISK_PER_TRADE = 0.01   # 1% of portfolio per trade
MAX_DAILY_LOSS_PERCENT       = 0.03   # Halt at 3% daily loss
MAX_OPEN_POSITIONS           = 3      # Concurrent position limit
MAX_POSITION_SIZE_PERCENT    = 0.15   # 15% of portfolio max per position
STOP_LOSS_PERCENT            = 0.02   # 2% stop loss
TAKE_PROFIT_PERCENT          = 0.04   # 4% take profit (1:2 R:R)
```

**Position sizing formula:**
`size = (portfolio_value × MAX_PORTFOLIO_RISK_PER_TRADE) / (ATR × atr_multiplier)`
Capped at `MAX_POSITION_SIZE_PERCENT`.

---

## MCP Servers Available in This Session

### `coinbase-agentkit` (Path A — On-chain)
Registered via `.claude/settings.json`. Available tools:
- `get_wallet_balance` — fetch all token balances on Base/Ethereum
- `swap_tokens` — execute swap via AgentKit (requires `ask` permission)
- `get_token_price` — Pyth oracle price feed
- `transfer_tokens` — send tokens (requires `ask` permission)
- `get_transaction_history` — last N on-chain txs

Spend limit: $500 single transaction. Set `LARGE_TRANSACTION_CONFIRMED=true` in env to override.

### `memory` (Session State)
Use to persist strategy decisions, backtest notes, or architecture decisions across your session. Not for secrets.

### `filesystem` (Read-only scoped)
Scoped to: `data/cache/`, `reports/`, `logs/`, `config/`

---

## Custom Slash Commands

Located in `.claude/commands/`. Use these in Claude Code sessions:

| Command | What It Does |
|---|---|
| `/backtest` | Runs backtest for the last-modified strategy file |
| `/strategy-status` | Shows pass/fail status of all 4 strategies against thresholds |
| `/paper-summary` | Reads last 7 days of paper trading logs and summarises P&L |
| `/risk-check` | Validates current risk parameters against recommended ranges |
| `/wallet-balance` | Calls AgentKit MCP to show on-chain balances |
| `/daily-report` | Generates today's trade summary and Telegram-ready message |

---

## Development Workflow — Always Follow This Order

```
1. Download data         python scripts/download_data.py --pair BTC-USD --period 24months
2. Run backtests         python scripts/run_backtest.py --strategy rsi_mean_reversion --pair BTC-USD
3. Review HTML report    open reports/rsi_mean_reversion_BTC-USD_*.html
4. Check thresholds      cat config/backtest_results.json
5. Paper trade           python scripts/run_paper.py
6. Monitor (min 4 wks)   python monitor/dashboard.py
7. Go live (only if ✅)  LIVE_TRADING_ENABLED=True python scripts/run_live.py
```

Never skip steps. Never go from step 2 straight to step 7.

---

## Fee & Slippage Assumptions (Backtest Realism)

| Parameter | Value | Reason |
|---|---|---|
| Taker fee | 0.6% per trade | Coinbase Advanced basic tier |
| Maker fee | 0.4% per trade | Coinbase Advanced basic tier |
| Slippage | 5 basis points | Conservative estimate for liquid pairs |
| Signal delay | 1 bar | Signals at bar N execute at bar N+1 open |

Do not change these to make backtests look better. They exist to prevent false confidence.

---

## Logging Standards

- All logs go to `logs/` with daily rotation
- Log format: `TIMESTAMP | LEVEL | MODULE | MESSAGE`
- Trade logs additionally write to `logs/paper_trades.csv` (paper) or `logs/live_trades.csv` (live)
- Never log API keys, private keys, or account IDs
- Log level is controlled by `LOG_LEVEL` env var (default: INFO)

---

## Testing Standards

- Every new strategy needs tests in `tests/test_strategies.py`
- Every risk rule change needs a test in `tests/test_risk_manager.py`
- Tests must pass before any PR or deployment step
- Run all tests: `python -m pytest tests/ -v`
- The PostToolUse hooks run relevant tests automatically on file save

---

## Key Dependencies & Why

| Package | Purpose |
|---|---|
| `coinbase-advanced-py` | Official Coinbase Advanced Trade API SDK |
| `pandas-ta` | 130+ technical indicators, vectorised |
| `pandas / numpy` | Core data manipulation |
| `plotly` | Interactive HTML backtest charts |
| `rich` | CLI dashboard and formatted console output |
| `schedule` | Non-blocking trading loop scheduler |
| `python-telegram-bot` | Trade and risk alert notifications |
| `pytest` | Test framework |
| `@coinbase/agentkit` | On-chain wallet actions (Node.js) |
| `@modelcontextprotocol/sdk` | MCP server protocol (Node.js) |

---

## Common Tasks Reference

**Add a new strategy:**
1. Create `strategies/my_strategy.py` inheriting `BaseStrategy`
2. Implement all 4 abstract methods
3. Add to `config/settings.py` strategy registry
4. Add tests to `tests/test_strategies.py`
5. Run backtest: `python scripts/run_backtest.py --strategy my_strategy --pair BTC-USD`

**Improve an underperforming strategy:**
> "Read the latest backtest report for [strategy]. Identify the 3 biggest losing trade clusters, determine what conditions caused them, and add filters to the strategy to avoid those conditions. Re-run the backtest after changes."

**Check on-chain wallet:**
> "What is my current wallet balance on Base network?"
(Uses coinbase-agentkit MCP — no code needed)

**Analyse paper trading results:**
> "Read logs/paper_trades.csv for the last 30 days. Calculate actual Sharpe ratio, average holding time, biggest adverse excursion, and whether the risk limits were breached at any point."

---

## Session Startup Checklist

At the start of every session, automatically:
1. Check if `config/backtest_results.json` exists → report status
2. Check `LIVE_TRADING_ENABLED` env var → warn if True
3. Check if paper trading has been running > 7 days → remind of minimum 4-week requirement
4. Report which MCP servers are available

---

## Important Reminders

- Crypto markets are adversarial. Past backtest performance does not guarantee future results.
- The goal of this system is disciplined, risk-managed execution — not maximum aggression.
- Walk-forward optimisation is mandatory. Simple in-sample optimisation is overfitting.
- When in doubt, make the trade smaller or skip it entirely. Capital preservation > FOMO.
- This system trades on Coinbase which is FCA-registered. Keep records of all trades for tax purposes (UK CGT applies to crypto profits).