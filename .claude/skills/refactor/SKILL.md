# Refactor Skill

Safely refactor trading bot code while preserving correctness.

## Rules
1. **Never break the risk gate** — RiskManager.approve_trade() must remain in every execution path
2. **Never change fee/slippage constants** — these exist to prevent false backtest confidence
3. **Run tests after every change** — `python3 -m pytest tests/ -v`
4. **Preserve interfaces** — public method signatures must not change without updating all callers
5. **Thread safety** — any shared state must use locks (portfolio, SQLite connections)

## Process
1. Identify the refactoring target
2. Read all files that import/use the target
3. Make the change
4. Run the full test suite
5. Verify no regressions in test count (276 pass, 10 skipped)