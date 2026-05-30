# AGENTS.md — AlphaMachine V2 Agent Architecture

> Maps V2 agents to the existing V1 modules they extend. No V1 code is
> modified — V2 agents wrap, compose, and extend existing functionality.

---

## ⚠️ Before You Touch Any Agent — Check the Knowledge Graph

`brain/` is covered by a persistent graphify knowledge graph in `graphify-out/`. The agents below are densely interconnected, so **per CLAUDE.md Rule 6**:

1. **Before editing** an agent, read `graphify-out/GRAPH_REPORT.md` (god nodes, cross-community bridges) and/or query the graph:
   ```bash
   graphify explain "Orchestrator"
   graphify query "what depends on SkillLoader"
   ```
2. **After editing**, rebuild the graph in the same change set and commit it with your code:
   ```
   /graphify brain      # full semantic rebuild → canonical graphify-out/
   ```
   (The PostToolUse hook flags staleness in `graphify-out/.needs_update`; `/graphify brain` clears it. Do not use `graphify update brain` — it writes a separate `brain/graphify-out/`.)

See *Knowledge Graph (graphify)* in CLAUDE.md for the full workflow and how to expand scope to other directories.

---

## Agent Mapping

### 1. Risk Guardian

**V2 location:** `brain/orchestrator/` (risk decisions flow through the orchestrator)

**Extends V1 modules:**
- `risk/manager.py` — ATR sizing, daily loss halt, drawdown circuit breaker
- `risk/kill_switch.py` — Emergency position liquidation
- `core/risk/atr_stops.py` — ATR-based dynamic SL/TP levels
- `core/risk/drawdown_scaler.py` — Drawdown-adaptive risk scaling

**V2 additions:**
- Cross-asset portfolio risk (crypto + equities + forex correlation)
- Prediction market hedge sizing
- Weather-driven commodity exposure limits
- Unified kill switch across all connectors

---

### 2. Execution Router

**V2 location:** `brain/orchestrator/` (routes execution requests to correct connector)

**Extends V1 modules:**
- `execution/live_trader.py` — Coinbase order execution (gated by backtest pass)
- `execution/paper_portfolio.py` — Paper trading simulation
- `core/routing/smart_order_router.py` — Cost-aware order routing

**V2 additions:**
- Multi-connector dispatch (Coinbase, Alpaca, OANDA, Polymarket, Kalshi)
- Connector health monitoring and failover
- Cross-venue best-execution logic
- Unified position tracking across all venues

---

### 3. Data Pipeline

**V2 location:** `brain/information_edge/`

**Extends V1 modules:**
- `data/live_feed.py` — Coinbase WebSocket price feed
- `data/resilient_feed.py` — Auto-reconnecting feed wrapper
- `data/fetcher.py` — Historical OHLCV candle fetching
- `data/preprocessor.py` — Indicator computation (RSI, MACD, BB, EMA, ATR)

**V2 additions:**
- Whale tracking feed (`hands/whale_tracker/`)
- Prediction market data (`connectors/polymarket/`, `connectors/kalshi/`)
- Weather data for commodity edge (`connectors/noaa/`)
- Multi-asset price normalisation
- Alternative data ingestion pipeline

---

### 4. Learning Engine

**V2 location:** `brain/learning_engine/`

**Extends V1 modules:**
- `analysis/cross_session_learner.py` — Cross-session insight loading and decay detection
- `analysis/session_analyzer.py` — Post-session per-pair/strategy/regime analysis
- `analysis/strategy_improver.py` — Auto-blacklist, boost, evolve strategies
- `execution/trade_brain.py` — Per-pair win rate tracking, quarantine, sizing
- `execution/statistical_learner.py` — Statistical pattern learning

**V2 additions:**
- Cross-asset correlation learning (crypto-equity, forex-commodity)
- Prediction market calibration (model vs market probabilities)
- Multi-venue execution quality learning
- Weather-commodity edge decay tracking
- Unified strategy evolution across all asset classes

---

### 5. Probability Engine

**V2 location:** `brain/probability_engine/`

**Extends V1 modules:**
- `strategies/` — All existing strategy implementations feed signals in
  - `rsi_mean_reversion.py`, `bollinger_breakout.py`, `macd_trend_follow.py`, `grid_dca.py`
- `market/pair_scorer.py` — Pair scoring and position sizing tiers
- `market/regime_classifier.py` — Market regime detection
- `market/technical_suite.py` — Composite technical analysis
- `market/opportunity_ranker.py` — Opportunity ranking and prioritisation
- `forecasting/` — Ensemble forecast models

**V2 additions:**
- Multi-asset signal aggregation (combine crypto + equity + forex signals)
- Prediction market implied probability integration
- Whale flow signal weighting
- Weather-based commodity probability adjustment
- Bayesian signal combination across all sources

---

## Communication Infrastructure

All agents communicate through the shared `common/` layer:

| Module | Purpose |
|--------|---------|
| `common/task_queue.py` | Priority async task dispatch between agents |
| `common/result_bus.py` | Pub/sub event broadcasting (signals, alerts, regime changes) |
| `common/state_store.py` | Shared persistent state (SQLite-backed, TTL support) |
| `common/schemas.py` | Canonical data types: Opportunity, PositionRequest, WhaleAlert, etc. |

---

## Data Flow (V2)

```
Connectors (Coinbase, Alpaca, OANDA, Polymarket, Kalshi, NOAA)
    │
    ▼
Information Edge ← whale_tracker, prediction markets, weather
    │
    ▼
Probability Engine ← existing strategies/ + new multi-asset signals
    │
    ▼
Orchestrator → Risk Guardian check → Execution Router
    │                                       │
    ▼                                       ▼
Learning Engine ← trade outcomes    Connector (fill/reject)
    │
    ▼
Cross-session insights → next cycle
```

---

## Key Constraint

> V1 modules are **never modified** by V2 code. V2 agents import and
> compose V1 modules. If V1 behaviour needs to change, it is changed
> in V1 directly (following existing CLAUDE.md rules), not patched by V2.
