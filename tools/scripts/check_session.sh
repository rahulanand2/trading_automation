#!/bin/bash
# Quick check if bot is running and healthy
echo "=== Bot Process ==="
ps aux | grep run_autonomous_bot | grep -v grep || echo "NOT RUNNING"

echo ""
echo "=== Dashboard ==="
ps aux | grep "dashboard/server" | grep -v grep || echo "NOT RUNNING"

echo ""
echo "=== Latest Status ==="
if [ -f data/dashboard_state.json ]; then
    python3 -c "
import json
with open('data/dashboard_state.json') as f:
    d = json.load(f)
p = d.get('portfolio', {})
s = d.get('session', {})
pairs = d.get('pairs', [])
print(f'Pairs: {len(pairs)}')
print(f'Open: {p.get(\"open_count\", 0)} | Closed: {p.get(\"closed_count\", 0)}')
print(f'P&L: GBP{p.get(\"day_pnl_gbp\", 0):+.2f} (realised: {p.get(\"realised_gbp\", 0):+.2f}, unrealised: {p.get(\"unrealised_gbp\", 0):+.2f})')
print(f'DD: {p.get(\"drawdown_pct\", 0):.1f}% | Halted: {p.get(\"halted\", False)}')
print(f'Session: {s.get(\"elapsed_min\", 0):.0f}min / {s.get(\"target_hours\", 0)}h')
"
else
    echo "No dashboard state found — bot may not be running"
fi
