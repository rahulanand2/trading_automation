# Code Review Skill

Review code changes against trading bot standards.

## Checklist
1. **Risk gate**: Does every trade path go through `risk/manager.py`?
2. **Paper mode**: Are PAPER_TRADING/LIVE_TRADING_ENABLED defaults preserved?
3. **Backtest gate**: Is `live_trader.py` still gated by `backtest_results.json`?
4. **No secrets**: Are .env values, API keys, or private keys exposed anywhere?
5. **Thread safety**: Are shared resources (SQLite, portfolio) properly locked?
6. **Error handling**: Do Coinbase API calls have try/except with timeouts?
7. **Conservative defaults**: When ambiguous, is the safer option chosen?
8. **Tests**: Are there tests for new functionality?

## Process
1. Read the changed files
2. Check each item in the checklist
3. Flag any violations with severity (CRITICAL / WARNING / INFO)
4. Suggest fixes for any violations found