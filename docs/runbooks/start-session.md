# Runbook: Start a Trading Session

## Standard Session (196 pairs, aggressive)
```bash
python3 scripts/run_autonomous_bot.py --capital 200 --hours 9 --watchlist-size 500
```

## Conservative Session (20 pairs)
```bash
python3 scripts/run_autonomous_bot.py --capital 200 --hours 9
```

## Start Dashboard
```bash
python3 dashboard/server.py
# Open http://localhost:5001
```

## Startup Phases
1. **Phase 1**: Market scan — discovers 865+ pairs, scores top candidates
2. **Phase 2**: Init components — portfolio, preprocessor, brain, protection
3. **Phase 3**: Data warm-up — fetches 500 candles per pair, seeds history
4. **Phase 3b**: Forecasting — loads LSTM/XGBoost/TFT/GARCH models
5. **Phase 3c**: Strategy engine — seeds 15 strategies, starts harvester
6. **Phase 4**: Wire event chain — breakouts, grids, DCA, triggers
7. **Phase 5**: Connect WebSocket — live ticker stream
8. **Phase 6**: Session loop — status every 60s, rescore every 1h

## Health Checks
- `KillSwitch=OK` in status line
- `Feed=0.8+` means healthy WebSocket
- `DD < 10%` means within drawdown limits
- Dashboard at http://localhost:5001 shows real-time state
