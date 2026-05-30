# Prompt: Add a New Strategy

Use this when adding a new trading strategy to the bot.

## Steps
1. Create `strategies/my_strategy.py` inheriting `BaseStrategy`
2. Implement: `generate_signals(df)`, `get_parameters()`, `get_parameter_ranges()`
3. Add to `config/settings.py` strategy registry
4. Add tests to `tests/test_strategies.py`
5. Run backtest: `python3 scripts/run_backtest.py --strategy my_strategy --pair BTC-USD`
6. Create ADR in `docs/decisions/` if the strategy introduces new concepts

## Strategy Contract
- `generate_signals(df)` adds `signal` (-1/0/1) and `signal_strength` (0.0-1.0)
- Never look beyond current bar (no future leakage)
- Must handle edge cases: empty df, insufficient history, NaN values
