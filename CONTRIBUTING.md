# Contributing

Thanks for helping out! This is a trading system, so correctness and safety
come before speed. This guide covers setup, the project's safety rules and how
to send a pull request.

New here? Look for issues labelled
[`good first issue`](https://github.com/rahulanand2/trading_automation/labels/good%20first%20issue).
Comment on one to claim it before you start.

## Setup

Requires Python 3.12+.

```bash
git clone https://github.com/<your-username>/trading_automation.git
cd trading_automation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # API keys are optional for running tests
python -m pytest -q     # should be all green before you change anything
```

You don't need any exchange or API keys to work on most of the code. Tests
use mocks and paper mode.

## Safety rules (pull requests that break these won't be merged)

1. **Never weaken the live-trading gate.** `execution/live_trader.py` only runs
   when `config/backtest_results.json` passes every threshold in
   `config/settings.py`. Don't change that file or those thresholds to make
   something pass.
2. **Every order goes through the risk manager.** Any new execution path,
   paper or live, must call `risk/manager.py`'s `approve_trade()`.
3. **Paper mode is the default.** `PAPER_TRADING=True`,
   `LIVE_TRADING_ENABLED=False` and `ALPHA_MODE=paper` must stay the defaults.
   New connectors must support paper mode before anything else.
4. **No secrets.** Never commit `.env`, keys, wallets or account IDs, and never
   log them.
5. **Keep backtests honest.** Don't lower fee or slippage assumptions, and never
   let a strategy read data after the current bar.

## Where things live

| Area | Notes |
|------|-------|
| `strategies/` | Inherit `BaseStrategy`; add tests to `tests/test_strategies.py` |
| `backtester/` | Walk-forward optimisation; fees and slippage are deliberate |
| `risk/`, `core/risk/` | Any rule change needs a test in `tests/test_risk_manager.py` |
| `connectors/` | One folder per market; paper mode first |
| `brain/` | V2 intelligence layer, see the note below |

**About `brain/`:** this folder has a code knowledge graph in `graphify-out/`.
Read `graphify-out/GRAPH_REPORT.md` before changing a heavily connected class.
If you can't rebuild the graph yourself, say so in your pull request and the
maintainer will run `/graphify brain` after merging.

See `README.md` for the architecture and `AGENTS.md` for how V2 modules map
onto V1.

## Pull requests

1. Fork the repo and create a branch from `master`.
2. Keep each pull request to one change, small enough to review in one sitting.
3. Add or update tests. Every bug fix should come with a test that fails
   without the fix.
4. Run `python -m pytest -q` and make sure everything passes. CI runs the same
   suite on Python 3.12 and 3.13.
5. Fill in the pull request checklist.

## Reporting bugs and security issues

Open a [bug report](https://github.com/rahulanand2/trading_automation/issues/new/choose)
for normal bugs. For anything that could leak keys or move real money, follow
[SECURITY.md](SECURITY.md) instead of opening a public issue.

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).
