## What does this change?

<!-- One or two sentences. Link the issue it fixes, e.g. "Fixes #12". -->

## How was it tested?

<!-- Tests added or updated, and anything you checked by hand. -->

## Checklist

- [ ] `python -m pytest -q` passes
- [ ] Bug fixes include a test that fails without the fix
- [ ] No secrets, keys or account IDs in code, logs or tests
- [ ] Any new order path goes through `risk/manager.py` `approve_trade()`
- [ ] Paper mode stays the default, and the live-trading gate and backtest thresholds are unchanged
- [ ] If I changed `brain/`, I rebuilt the graph with `/graphify brain` or noted that I couldn't
