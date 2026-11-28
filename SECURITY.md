# Security policy

This project can place real trades and handle exchange and wallet keys, so
security bugs matter here.

## Reporting a vulnerability

Please **don't open a public issue** for a security problem. Report it
privately through GitHub instead: open the repository's **Security** tab and
choose **Report a vulnerability**.

Examples of what to report privately:

- A way to place live orders while the backtest gate or paper mode should
  block them
- A way to bypass `risk/manager.py`, the kill switch or spend limits
- Keys, secrets or account details being logged, cached or exposed
- Unsafe handling of wallet private keys or signed transactions

Include the steps to reproduce, what you expected and what happened. You
should get a reply within 7 days.

## Supported versions

Only the latest code on `master` gets security fixes.
