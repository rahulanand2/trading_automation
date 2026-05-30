#!/usr/bin/env python3
"""
Fully autonomous trading bot.
No hardcoded pairs. No human selection required.
Discovers, scores, and trades the best coins from ALL of Coinbase.

Usage:
    python3 scripts/run_autonomous_bot.py --capital 200 --hours 8
    python3 scripts/run_autonomous_bot.py --capital 200 --hours 24 --watchlist-size 15
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

# ── Project imports ──────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from config.settings import settings
from data.candle_builder import CandleBuilder
from data.dynamic_candle_manager import DynamicCandleManager, DynamicCandleConfig, TriggerType
from data.event_ledger import EventLedger
from data.fetcher import CoinbaseDataFetcher
from data.resilient_feed import ResilientFeed
from data.preprocessor import DataPreprocessor
from execution.paper_portfolio import PaperPortfolio, make_tp_targets
from execution.breakout_detector import BreakoutDetector
from execution.execution_quality import ExecutionQualityMonitor
from execution.statistical_learner import StatisticalLearner
from execution.trade_brain import TradeBrain
from market.microstructure import MicrostructureMonitor
from market.volatility_estimator import VolatilityEstimator
from market.watchlist_manager import WatchlistManager
from market.opportunity_scanner import OpportunityScanner
from market.pair_universe import PairUniverse
from market.pair_scorer import PairScorer
from risk.kill_switch import KillSwitch
from risk.protection_engine import ProtectionEngine

# v7: Intelligent exit + regime classifier + short manager + opportunity ranker
from market import technical_suite as tech_suite_mod
from market import regime_classifier as regime_mod
from market.opportunity_ranker import OpportunityRanker
from execution.intelligent_exit import IntelligentExitManager
from execution.short_manager import validate_short_entry

# v8: Historical data store + forecasting ensemble
from data.historical_store import HistoricalStore, HistoricalResume
from data.candle_writer import CandleWriter
from forecasting.ensemble import ForecastEnsemble

# v9: Strategy engine — dynamic strategy selection + evolution
from strategies.strategy_pipeline import StrategyPipeline

# v10: Cross-session learning database + post-session analysis
from analysis.session_store import SessionStore
from analysis.session_analyzer import SessionAnalyzer
from analysis.cross_session_learner import CrossSessionLearner

# v11: Quantitative skills — Kelly, VaR, correlation, advanced analytics
from risk.quant_sizing import QuantSizer
from market.correlation_matrix import CorrelationMatrix
from analysis.quant_analytics import QuantAnalytics

# v13: Trade Outcome Journal — structured decision log with future-price tracking
from core.journal.trade_journal import TradeJournal, JournalEntry
from core.journal.outcome_filler import OutcomeFiller

# v14: Strategy Scorecard — real-time per-strategy performance tracking + dynamic weighting
from core.strategy.strategy_scorecard import StrategyScorecard

# v14: Smart Order Router — unified execution cost model + pre-execution quality gate
from core.execution.smart_order_router import SmartOrderRouter

# v14: ATR-based dynamic stop-loss and take-profit
from core.risk.atr_stops import ATRStopCalculator
from core.risk.drawdown_scaler import DrawdownScaler
from core.optimisation.gate_calibrator import GateCalibrator

# Strategy imports — actual class names from codebase
from strategies.rsi_mean_reversion import RSIMeanReversion
from strategies.bollinger_breakout import BollingerBreakout
from strategies.macd_trend_follow import MACDTrendFollow
from strategies.grid_dca import GridDCA
from strategies.multi_strategy import MultiStrategy
from strategies.tiered_signal import TieredSignalStrategy
from strategies.grid_live import GridLive
from strategies.dca_manager import DCAManager

console = Console()
log = logging.getLogger("autonomous_bot")

STRATEGY_MAP = {
    "rsi_mean_reversion": RSIMeanReversion,
    "bollinger_breakout":  BollingerBreakout,
    "macd_trend_follow":   MACDTrendFollow,
    "grid_dca":            GridDCA,
    "multi_strategy":      MultiStrategy,
    "tiered_signal":       TieredSignalStrategy,
}

# Regime → strategy routing (3Commas model: different bot for each regime)
REGIME_STRATEGY = {
    "BULL_TREND":     "tiered_signal",     # Trending → tiered entry
    "BEAR_TREND":     "tiered_signal",     # Trending → tiered entry
    "LOW_VOL_RANGE":  "grid",              # Range-bound → grid bot
    "HIGH_VOL_CHOP":  "grid",              # Choppy → grid bot
    "TRANSITIONING":  "tiered_signal",     # Unclear → conservative tiered
}

# ── Session configuration ─────────────────────────────────────────────
CFG = {
    "watchlist_size":     20,       # v15: 30→20 — focus on top pairs only
    "signal_tf_min":      60,       # 1-hour candles — matches seeded historical data
    "warm_up_candles":    500,
    "max_portfolio_risk": 0.85,     # v15: 80%→85% — deploy more capital per trade
    "stop_loss_pct":      float(os.getenv("STOP_LOSS_PERCENT", "0.030")),   # 3% SL
    "take_profit_pct":    float(os.getenv("TAKE_PROFIT_PERCENT", "0.090")),  # 9% TP — 1:3 R:R
    "daily_loss_limit":   15.0,     # v12: tighter daily loss limit
    "max_drawdown_pct":   0.08,     # v12: 10%→8% drawdown circuit breaker
    "max_open_positions": 5,        # v15: 8→5 — concentrate capital in best setups
    "rescore_interval_h": 4,
    "sl_timeout_s":       10,       # 10s wick protection before SL closes
    "min_position_gbp":   15.0,     # v15: 10→15 — larger trades, less fee drag
    "multi_tp_min_gbp":   20.0,     # v15: 25→20 — more trades get multi-TP
    "entry_cutoff_min":   120,      # v12: no new entries within last 2h (avoid SESSION_END closes)
    "min_signal_strength": 0.55,    # v15: 0.50→0.55 — only strong signals
    "min_score":          65,       # v15: 60→65 — higher quality pairs only
}


# ── Helpers ───────────────────────────────────────────────────────────
def _brain_avg_win(brain) -> float:
    """Compute global average win from per-pair stats. Returns positive value."""
    if not brain or brain.total_wins == 0:
        return 1.0
    total_win_pnl = sum(
        ps["avg_win"] * ps["wins"]
        for ps in brain._pair_stats.values()
        if ps["wins"] > 0
    )
    return max(0.01, total_win_pnl / brain.total_wins)


def _brain_avg_loss(brain) -> float:
    """Compute global average loss from per-pair stats. Returns positive value."""
    if not brain:
        return 1.0
    total_losses = brain.total_trades - brain.total_wins
    if total_losses == 0:
        return 1.0
    total_loss_pnl = sum(
        ps["avg_loss"] * ps["losses"]
        for ps in brain._pair_stats.values()
        if ps["losses"] > 0
    )
    return max(0.01, total_loss_pnl / total_losses)


def get_gbp_usd() -> float:
    try:
        r = requests.get(
            "https://api.coinbase.com/v2/exchange-rates?currency=GBP",
            timeout=5)
        return float(r.json()["data"]["rates"]["USD"])
    except Exception:
        return 1.27


def telegram(msg: str):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not (token and chat_id):
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": msg}, timeout=5)
    except Exception:
        pass


# ── Dashboard state exporter & signal logger ─────────────────────────
_signal_log_lock = threading.Lock()
_signal_log: list[dict] = []
MAX_SIGNAL_LOG = 500
_session_store: SessionStore | None = None
_session_end: datetime | None = None  # v12: set at session start, used by entry cutoff gate
_last_regime: dict[str, str] = {}  # pair → last known regime


def _log_signal(pair, price, regime, signal, strength, strategy,
                action, reason="", trigger="candle_close"):
    """Log a signal evaluation for the dashboard (taken or rejected)."""
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "pair": pair,
        "price": price,
        "regime": regime,
        "signal": signal,
        "strength": round(strength, 3) if strength else 0,
        "strategy": strategy,
        "trigger": trigger,
        "action": action,
        "reason": reason,
    }
    with _signal_log_lock:
        _signal_log.append(entry)
        if len(_signal_log) > MAX_SIGNAL_LOG:
            _signal_log[:] = _signal_log[-MAX_SIGNAL_LOG:]
    _flush_signal_log()
    # v10: persist to session store (no cap) + regime change tracking
    if _session_store:
        try:
            _session_store.record_signal(entry)
        except Exception:
            pass
        if regime and pair:
            old = _last_regime.get(pair)
            if old and old != regime:
                try:
                    _session_store.record_regime_change(pair, old, regime)
                except Exception:
                    pass
            _last_regime[pair] = regime


def _flush_signal_log():
    """Write signal log to disk atomically."""
    path = ROOT / "data" / "signal_log.json"
    tmp = path.with_suffix(".tmp")
    with _signal_log_lock:
        data = list(_signal_log)
    try:
        with open(tmp, "w") as f:
            json.dump(data, f, default=str)
        os.replace(tmp, path)
    except Exception:
        pass


def _start_dashboard_exporter(portfolio, feed, watchlist_mgr, session_start,
                               breakout, candle_mgr, brain, scanner,
                               kill_switch, protection, dca_manager,
                               grid_strategies, args,
                               iem=None, opp_ranker=None,
                               forecast_ensemble=None, hist_store=None,
                               strategy_pipeline=None):
    """Background daemon thread: writes data/dashboard_state.json every 5s."""

    def _export_loop():
        path = ROOT / "data" / "dashboard_state.json"
        tmp = path.with_suffix(".tmp")
        while True:
            try:
                snap = portfolio.snapshot()
                active = watchlist_mgr.get_active_pairs()
                elapsed = (datetime.now(timezone.utc) - session_start).total_seconds()
                session_end_t = session_start + timedelta(hours=args.hours)

                pairs_data = []
                for sym in active:
                    ps = watchlist_mgr.get_score(sym)
                    latest = feed.get_latest(sym)
                    perf = watchlist_mgr._pair_performance.get(sym, 0.0)
                    pairs_data.append({
                        "pair": sym,
                        "price": latest.get("price", 0),
                        "spread_bps": round(latest.get("spread_bps") or 0, 1),
                        "score": ps.total_score if ps else 0,
                        "regime": ps.market_regime if ps else "unknown",
                        "strategy": ps.recommended_strategy if ps else "",
                        "ticks": feed.tick_count(sym),
                        "pnl": round(perf, 4),
                        "healthy": feed.is_healthy(sym),
                    })

                positions = []
                for p in snap["positions"]:
                    positions.append({
                        "id": p.get("id", ""),
                        "pair": p.get("pair", ""),
                        "direction": p.get("direction", ""),
                        "size_gbp": round(p.get("size_gbp", 0), 2),
                        "entry_price": p.get("entry") or p.get("entry_price", 0),
                        "current_price": p.get("current") or p.get("current_price", 0),
                        "pnl_gbp": round(p.get("pnl_gbp", 0), 4),
                        "pnl_pct": round(p.get("pnl_pct", 0), 4),
                        "stop_loss": p.get("stop_loss", 0),
                        "take_profit": p.get("take_profit", 0),
                        "strategy": p.get("strategy", ""),
                        "regime": p.get("regime", ""),
                        "opened_at": str(p.get("opened_at", "")),
                        "breakeven_locked": p.get("breakeven_locked", False),
                        "trail_active": p.get("trail_active", False),
                        "remaining_pct": p.get("remaining_pct", 1.0),
                    })

                bk = breakout.stats()
                sc = scanner.stats()
                bs = brain.summary()
                ks = kill_switch.stats()
                rs = feed.resilience_stats()
                prot = protection.stats()
                ds = dca_manager.stats()
                tt = candle_mgr.get_trigger_totals()
                n_grids = sum(1 for g in grid_strategies.values() if g.is_active)
                grid_cycles = sum(
                    g.stats()["cycles"] for g in grid_strategies.values()
                )

                state = {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "session": {
                        "started": session_start.isoformat(),
                        "ends": session_end_t.isoformat(),
                        "elapsed_min": round(elapsed / 60, 1),
                        "target_hours": args.hours,
                        "capital": args.capital,
                    },
                    "portfolio": {
                        "cash": round(snap["cash"], 2),
                        "starting": round(snap["starting"], 2),
                        "day_pnl_gbp": round(snap["day_pnl_gbp"], 4),
                        "day_pnl_pct": round(snap["day_pnl_pct"], 4),
                        "unrealised_gbp": round(snap.get("unrealised", 0.0), 4),
                        "realised_gbp": round(snap["day_pnl_gbp"] - snap.get("unrealised", 0.0), 4),
                        "total_fees": round(snap.get("total_fees", 0.0), 4),
                        "drawdown_pct": round(snap["drawdown_pct"], 2),
                        "open_count": snap["open_count"],
                        "closed_count": snap["closed_count"],
                        "halted": snap.get("halted", False),
                    },
                    "positions": positions,
                    "pairs": pairs_data,
                    "stats": {
                        "breakouts_detected": bk["breakouts_detected"],
                        "breakout_entries": bk["entries_opened"],
                        "triggers": {
                            "breakout": tt.get("PRICE_BREAKOUT", 0),
                            "volume": tt.get("VOLUME_SPIKE", 0),
                            "momentum": tt.get("MOMENTUM_BURST", 0),
                            "candle_close": tt.get("CANDLE_CLOSE", 0),
                        },
                        "grids_active": n_grids,
                        "grid_cycles": grid_cycles,
                        "dca": ds,
                        "brain": bs,
                        "scanner": sc,
                        "feed_score": rs.get("connectivity_score", 0),
                        "feed": rs,
                        "protection": prot,
                        "kill_switch": ks,
                        "iem": iem.stats() if iem else {},
                        "opportunity_ranker": opp_ranker.stats() if opp_ranker else {},
                        "forecast": {
                            "model_weights": forecast_ensemble.get_weights() if forecast_ensemble else {},
                            "db_candles": {
                                p: hist_store.get_candle_count(p, "ONE_HOUR")
                                for p in list(active)[:10]
                            } if hist_store else {},
                        },
                        "strategy_engine": strategy_pipeline.stats() if strategy_pipeline else {},
                    },
                }

                with open(tmp, "w") as f:
                    json.dump(state, f, default=str)
                os.replace(tmp, path)

            except Exception as e:
                log.warning(f"Dashboard export error: {e}", exc_info=True)

            time.sleep(5)

    t = threading.Thread(target=_export_loop, daemon=True,
                         name="dashboard-exporter")
    t.start()
    log.info("Dashboard state exporter started -> data/dashboard_state.json")
    return t


# ── Signal callback factory ───────────────────────────────────────────
def make_signal_callback(feed, portfolio, watchlist_mgr,
                         strategies, preprocessor, cfg, brain=None,
                         grid_strategies=None, dca_manager=None,
                         candle_mgr=None,
                         corr_matrix=None, quant_sizer=None,
                         journal=None, router=None, atr_calc=None,
                         dd_scaler=None, gate_cal=None):
    """Returns on_candle_close callback. Dynamically selects strategy per pair.

    Regime routing (3Commas model):
      BULL_TREND / BEAR_TREND / TRANSITIONING → tiered_signal (with multi_strategy fallback)
      LOW_VOL_RANGE / HIGH_VOL_CHOP → grid (handled by tick callback, skip candle signal)
    """

    def on_candle_close(pair: str, candle: dict, history):
        if portfolio.halted:
            return
        # v12: No new entries within last N minutes of session
        cutoff_min = cfg.get("entry_cutoff_min", 120)
        if _session_end and cutoff_min > 0:
            remaining = (_session_end - datetime.now(timezone.utc)).total_seconds() / 60
            if remaining < cutoff_min:
                return
        if len(history) < 50:
            return

        pair_score = watchlist_mgr.get_score(pair)
        if not pair_score:
            return

        # Brain says skip this pair
        if brain and brain.should_skip_pair(pair):
            return

        # v14: Drawdown-adaptive risk scaling — evaluate tier + max positions
        dd_state = None
        max_positions = cfg["max_open_positions"]
        if dd_scaler:
            dd_state = dd_scaler.evaluate(portfolio.drawdown)
            max_positions = min(max_positions, dd_state.max_positions)

        if len(portfolio.open_positions) >= max_positions:
            return
        if portfolio.open_positions_for_pair(pair) >= 1:
            return

        deployed = sum(p.size_gbp for p in portfolio.open_positions)
        max_deployable = portfolio.starting * cfg["max_portfolio_risk"]
        if deployed >= max_deployable:
            return

        try:
            df = preprocessor.process(history)
            if df is None or df.empty or len(df) < 5:
                return

            last_row = df.iloc[-1]
            price_now = float(last_row["close"])

            # Detect regime (hourly pair_score for routing, live classifier for filtering)
            regime = pair_score.market_regime

            # ── Live regime filter (8-signal composite) ────────────────
            live_candles = []
            if candle_mgr and candle_mgr.candle_count(pair) > 30:
                live_candles = candle_mgr.get_history_df(pair).to_dict("records")

            if live_candles:
                if regime_mod.is_transitioning(live_candles):
                    log.info(f"Skipping {pair} — TRANSITIONING (live classifier, all entries blocked)")
                    _log_signal(pair, price_now, regime, "HOLD", 0, "", "REJECTED", "LIVE_TRANSITIONING")
                    return
                live_regime = regime_mod.classify_regime(live_candles, pair)
                if live_regime == "BEAR_TREND":
                    log.debug(f"Skipping {pair} — BEAR_TREND (live classifier)")
                    _log_signal(pair, price_now, regime, "HOLD", 0, "", "REJECTED", "LIVE_BEAR_TREND")
                    return
            elif regime == "BEAR_TREND":
                # Fallback to hourly regime if no candle data
                log.debug(f"Skipping {pair} — BEAR_TREND blocked (hourly regime)")
                _log_signal(pair, price_now, regime, "HOLD", 0, "", "REJECTED", "BEAR_TREND")
                return

            # ── Regime-based strategy routing ─────────────────────────
            route = REGIME_STRATEGY.get(regime, "tiered_signal")

            # Grid pairs: initialise grid on candle close, actual trading on ticks
            if route == "grid" and grid_strategies is not None:
                if pair not in grid_strategies:
                    candle_list = [
                        {"high": float(r["high"]), "low": float(r["low"]),
                         "close": float(r["close"])}
                        for _, r in df.tail(25).iterrows()
                    ]
                    grid = GridLive(pair, allocation_gbp=20.0, num_grids=10)
                    if grid.initialise_from_candles(candle_list):
                        grid_strategies[pair] = grid
                        log.info(
                            f"CANDLE CLOSE {pair} close=${price_now:,.4f} "
                            f"regime={regime} -> GRID activated "
                            f"[{grid.lower:.6f}-{grid.upper:.6f}] "
                            f"score={pair_score.total_score:.0f}"
                        )
                    else:
                        # Grid init failed, fall through to tiered signal
                        route = "tiered_signal"
                else:
                    log.info(
                        f"CANDLE CLOSE {pair} close=${price_now:,.4f} "
                        f"regime={regime} signal=GRID_ACTIVE "
                        f"strategy=grid score={pair_score.total_score:.0f}"
                    )
                    return  # Grid handles its own entries on ticks

            # ── Tiered signal evaluation ──────────────────────────────
            # Try tiered_signal first, fall back to multi_strategy
            strategy_name = "tiered_signal"
            strategy = strategies.get("tiered_signal")
            if not strategy:
                strategy_name = "multi_strategy"
                strategy = strategies["multi_strategy"]

            signals_df = strategy.generate_signals(df)
            latest = signals_df.iloc[-1]
            direction = int(latest.get("signal", 0))
            strength = float(latest.get("signal_strength", 0.5))

            # If tiered_signal returned HOLD, try multi_strategy as fallback
            if direction == 0 and strategy_name == "tiered_signal":
                ms = strategies.get("multi_strategy")
                if ms:
                    ms_df = ms.generate_signals(df)
                    ms_latest = ms_df.iloc[-1]
                    if int(ms_latest.get("signal", 0)) != 0:
                        direction = int(ms_latest["signal"])
                        strength = float(ms_latest.get("signal_strength", 0.5))
                        strategy_name = "multi_strategy"

            signal_label = "BUY" if direction == 1 else "SELL" if direction == -1 else "HOLD"

            # Extra debug info for tiered signals
            tier_info = ""
            if "bull_score" in latest.index and "bear_score" in latest.index:
                tier_info = f" bull={latest['bull_score']:.1f} bear={latest['bear_score']:.1f}"

            log.info(
                f"CANDLE CLOSE {pair} close=${price_now:,.4f} regime={regime} "
                f"signal={signal_label} "
                f"strategy={strategy_name} score={pair_score.total_score:.0f}"
                f"{tier_info}"
            )

            if direction == 0:
                _log_signal(pair, price_now, regime, "HOLD", strength, strategy_name, "REJECTED", "HOLD")
                return

            # ── SHORT entry validation (v7) ─────────────────────────
            if direction == -1 and live_candles:
                snap = tech_suite_mod.compute_all(live_candles)
                if snap:
                    allowed, reason, conf = validate_short_entry(snap, pair)
                    if not allowed:
                        log.info(f"SHORT blocked for {pair}: {reason}")
                        _log_signal(pair, price_now, regime, signal_label, strength, strategy_name, "REJECTED", f"SHORT_BLOCKED:{reason[:30]}")
                        return
                else:
                    # Can't validate SHORT without indicators — block
                    log.debug(f"SHORT blocked for {pair}: insufficient indicator data")
                    _log_signal(pair, price_now, regime, signal_label, strength, strategy_name, "REJECTED", "SHORT_NO_INDICATORS")
                    return

            # v12: Only accept STRONG signals (0.50+)
            if strength < cfg.get("min_signal_strength", 0.50):
                log.info(
                    f"CANDLE CLOSE {pair} signal={signal_label} "
                    f"strength={strength:.2f} < {cfg.get('min_signal_strength', 0.50):.2f} -> SKIP (WEAK)"
                )
                _log_signal(pair, price_now, regime, signal_label, strength, strategy_name, "REJECTED", "WEAK_SIGNAL")
                if journal:
                    try:
                        journal.record(JournalEntry(
                            pair=pair, price=price_now, action="REJECTED",
                            direction=direction, signal_strength=strength,
                            regime=regime, strategy=strategy_name,
                            trigger_type="candle_close",
                            rejection_reason="WEAK_SIGNAL",
                            pair_score=pair_score.total_score,
                            position_count=len(portfolio.open_positions),
                            portfolio_value=portfolio.total_value,
                            cash_available=portfolio.cash,
                            drawdown_pct=portfolio.drawdown,
                        ))
                    except Exception:
                        pass
                return

            # v12: Higher score threshold (60+)
            if pair_score.total_score < cfg.get("min_score", 60):
                log.debug(f"Skipping {pair} — score too low ({pair_score.total_score:.0f})")
                _log_signal(pair, price_now, regime, signal_label, strength, strategy_name, "REJECTED", "LOW_SCORE")
                if journal:
                    try:
                        journal.record(JournalEntry(
                            pair=pair, price=price_now, action="REJECTED",
                            direction=direction, signal_strength=strength,
                            regime=regime, strategy=strategy_name,
                            trigger_type="candle_close",
                            rejection_reason="LOW_SCORE",
                            pair_score=pair_score.total_score,
                            position_count=len(portfolio.open_positions),
                            portfolio_value=portfolio.total_value,
                            cash_available=portfolio.cash,
                            drawdown_pct=portfolio.drawdown,
                        ))
                    except Exception:
                        pass
                return

            live_price = feed.get_price(pair)
            if not live_price:
                return

            # ── v11: Correlation gate ──────────────────────────────
            if corr_matrix:
                open_pairs = [p.pair for p in portfolio.open_positions]
                corr_check = corr_matrix.check_entry(pair, open_pairs)
                if corr_check.blocked:
                    log.debug(f"CORR_BLOCK {pair}: {corr_check.reason}")
                    _log_signal(pair, price_now, regime, signal_label, strength,
                                strategy_name, "REJECTED",
                                f"CORR:{corr_check.reason[:30]}")
                    return

            # ── Position sizing (v12: larger, fewer trades) ───────
            brain_mult = brain.get_sizing_multiplier(pair) if brain else 1.0
            max_pct = pair_score.max_position_pct * brain_mult
            score_mult = min(1.0, pair_score.total_score / 65.0)  # v15: align with min_score threshold
            size_gbp = min(
                portfolio.starting * max_pct * score_mult,
                portfolio.cash * 0.40,
                40.0,     # v15: cap at 40 (was 25) — larger trades, less fee drag
            )
            min_size = cfg.get("min_position_gbp", 10.0)
            size_gbp = max(size_gbp, min_size)

            # v11: Quant sizing — Kelly + VaR + regime/drawdown/heat
            if quant_sizer:
                snap_q = portfolio.snapshot()
                open_pos_list = [
                    {"size_gbp": p.size_gbp, "entry_price": p.entry_price,
                     "stop_loss": p.stop_loss}
                    for p in portfolio.open_positions
                ]
                q_rec = quant_sizer.recommend(
                    portfolio_value=snap_q["total_value"],
                    base_size_gbp=size_gbp,
                    win_rate=(brain.total_wins / brain.total_trades if brain and brain.total_trades > 0 else 0.5),
                    avg_win=_brain_avg_win(brain),
                    avg_loss=_brain_avg_loss(brain),
                    regime=regime,
                    current_drawdown_pct=snap_q.get("drawdown_pct", 0),
                    open_positions=open_pos_list,
                    total_trades=brain.total_trades if brain else 0,
                )
                clamped_mult = max(0.50, q_rec.final_mult)  # v15: never reduce below 50%
                size_gbp *= clamped_mult
                size_gbp = max(size_gbp, min_size)
                if clamped_mult < 0.8:
                    log.info(f"QUANT_SCALE {pair}: {clamped_mult:.2f}x ({q_rec.reason})")

            # v14: Drawdown-adaptive sizing multiplier
            if dd_state and dd_state.size_mult < 1.0:
                size_gbp *= dd_state.size_mult
                size_gbp = max(size_gbp, min_size)
                log.info(f"DD_SCALE {pair}: {dd_state.size_mult:.2f}x "
                         f"(tier={dd_state.tier_name} DD={dd_state.drawdown_pct:.2%})")

            # v15: Re-apply hard cap after all multipliers (quant sizer can boost >1.0x)
            size_gbp = min(size_gbp, 40.0)

            # v14: ATR-based dynamic SL/TP — replace fixed 3%/9%
            atr_val = float(last_row.get("atr_14", 0)) if "atr_14" in last_row.index else None
            if atr_calc and atr_val and atr_val > 0:
                stop_levels = atr_calc.compute(
                    entry_price=live_price, direction=direction,
                    atr=atr_val, close=price_now,
                )
                sl_pct = stop_levels.sl_pct
                tp_pct = stop_levels.tp_pct
                log.debug(f"ATR_STOPS {pair}: ATR%={stop_levels.atr_pct:.3%} "
                          f"SL={sl_pct:.2%} TP={tp_pct:.2%} src={stop_levels.source}")
            else:
                sl_pct = cfg["stop_loss_pct"]
                tp_pct = cfg["take_profit_pct"]

            # v14: Smart Order Router — unified execution cost model
            spread_bps = feed.get_spread_bps(pair)
            if router:
                exec_plan = router.plan_execution(
                    pair=pair, direction=direction, base_size_gbp=size_gbp,
                    live_price=live_price, spread_bps=spread_bps,
                    signal_type="candle",
                    stop_loss_pct=sl_pct,
                    take_profit_pct=tp_pct,
                )
                if not exec_plan.approved:
                    log.info(f"ROUTER_REJECT {pair}: {exec_plan.rejection_reason}")
                    _log_signal(pair, price_now, regime, signal_label, strength,
                                strategy_name, "REJECTED", f"ROUTER:{exec_plan.rejection_reason[:40]}")
                    return
                size_gbp = exec_plan.adjusted_size_gbp
                fill_price = exec_plan.fill_price
            else:
                slippage_pct = (spread_bps / 10000) * 0.5
                fill_price = live_price * (1 + slippage_pct * direction)

            if direction == 1:
                sl_price = fill_price * (1 - sl_pct)
                tp_price = fill_price * (1 + tp_pct)
            else:
                sl_price = fill_price * (1 + sl_pct)
                tp_price = fill_price * (1 - tp_pct)

            quote_ccy = getattr(pair_score, "quote_currency", "USD")
            # v12: Only use multi-TP for positions large enough to justify the fees
            if size_gbp >= cfg.get("multi_tp_min_gbp", 25.0):
                tp_targets = make_tp_targets(tp_pct)
            else:
                tp_targets = None  # Single TP — one exit, one fee
            pos = portfolio.open_position(
                pair=pair,
                direction=direction,
                size_gbp=size_gbp,
                entry_price=fill_price,
                stop_loss=sl_price,
                take_profit=tp_price,
                strategy=strategy_name,
                regime=regime,
                signal_strength=strength,
                quote_currency=quote_ccy,
                tp_targets=tp_targets,
                sl_timeout_s=cfg["sl_timeout_s"],
            )

            if pos:
                # v14: Record fill in router for learning
                if router:
                    router.record_fill(pair, live_price, fill_price, direction,
                                       size_gbp, spread_bps)
                side = "BUY" if direction == 1 else "SELL"
                tier = "STRONG" if strength >= 0.5 else "MODERATE"
                log.info(
                    f"OPENED {pos.id} {side} {pair} "
                    f"GBP{size_gbp:.2f} @ ${fill_price:,.4f} "
                    f"SL=${sl_price:,.4f} TP=${tp_price:,.4f} "
                    f"score={pair_score.total_score:.0f} "
                    f"strategy={strategy_name} tier={tier}"
                )
                _log_signal(pair, price_now, regime, signal_label, strength, strategy_name, "TAKEN", f"GBP{size_gbp:.2f}")
                # v13: Journal TAKEN entry
                if journal:
                    try:
                        journal.record(JournalEntry(
                            pair=pair, price=fill_price, action="TAKEN",
                            direction=direction, signal_strength=strength,
                            regime=regime, strategy=strategy_name,
                            trigger_type="candle_close",
                            pair_score=pair_score.total_score,
                            spread_bps=spread_bps, size_gbp=size_gbp,
                            position_count=len(portfolio.open_positions),
                            portfolio_value=portfolio.total_value,
                            cash_available=portfolio.cash,
                            drawdown_pct=portfolio.drawdown,
                            brain_mult=brain_mult,
                            brain_win_rate=(brain.total_wins / brain.total_trades * 100 if brain and brain.total_trades > 0 else 0),
                            trade_id=pos.id,
                        ))
                    except Exception:
                        pass
                # Register with DCA manager for safety orders
                if dca_manager and not dca_manager.has_position(pair):
                    dca_manager.register_entry(pair, direction, fill_price, size_gbp)
                telegram(
                    f"PAPER TRADE (NOT REAL)\n"
                    f"{side} {pair} [{tier}]\n"
                    f"Score: {pair_score.total_score:.0f}/100 | {strategy_name}\n"
                    f"GBP{size_gbp:.2f} @ ${fill_price:,.4f}\n"
                    f"SL ${sl_price:,.4f} | TP ${tp_price:,.4f}"
                )

        except Exception as e:
            log.error(f"Signal error on {pair}: {e}", exc_info=True)

    return on_candle_close


# ── Dynamic signal callback (trigger-aware) ──────────────────────────
# Trigger-type tier gates: mid-candle triggers need higher conviction
TRIGGER_MIN_STRENGTH = {
    TriggerType.CANDLE_CLOSE:    0.50,  # v12: STRONG only — reduce fee-burning weak signals
    TriggerType.PRICE_BREAKOUT:  0.55,  # v12: STRONG — breakouts need high conviction
    TriggerType.VOLUME_SPIKE:    0.50,  # v12: STRONG — volume spikes need confirmation
    TriggerType.MOMENTUM_BURST:  0.55,  # v12: STRONG — momentum needs high conviction
}

INTRA_CANDLE_SIZE_MULT = 0.95  # v15: 85%→95% — breakout signals are high quality, minimal penalty


def make_dynamic_signal_callback(feed, portfolio, watchlist_mgr,
                                 strategies, preprocessor, cfg, brain=None,
                                 grid_strategies=None, dca_manager=None,
                                 candle_mgr=None,
                                 forecast_ensemble=None, hist_store=None,
                                 candle_writer=None,
                                 strategy_pipeline=None,
                                 corr_matrix=None, quant_sizer=None,
                                 journal=None, router=None, atr_calc=None,
                                 dd_scaler=None, gate_cal=None):
    """Returns on_evaluate callback for DynamicCandleManager.

    Same logic as make_signal_callback but with trigger-type awareness:
      CANDLE_CLOSE     → accept MODERATE or STRONG
      PRICE_BREAKOUT   → accept STRONG only
      VOLUME_SPIKE     → accept MODERATE or STRONG
      MOMENTUM_BURST   → accept STRONG only

    Intra-candle triggers use 75% of normal sizing.
    v8: Forecast ensemble gate (ENTRY_BOOST / ENTRY_BLOCK / SKIP).
    """

    def on_evaluate(pair: str, candle: dict, trigger_type: TriggerType,
                    history):
        if portfolio.halted:
            return
        # v12: No new entries within last N minutes of session (avoid SESSION_END force-closes)
        cutoff_min = cfg.get("entry_cutoff_min", 120)
        if _session_end and cutoff_min > 0:
            remaining = (_session_end - datetime.now(timezone.utc)).total_seconds() / 60
            if remaining < cutoff_min:
                return
        if len(history) < 50:
            return

        # v8: Persist completed candle to historical SQLite store
        if candle_writer and trigger_type == TriggerType.CANDLE_CLOSE:
            try:
                candle_writer.on_candle_closed(pair, candle, "ONE_HOUR")
            except Exception as e:
                log.debug(f"CandleWriter error for {pair}: {e}")

        pair_score = watchlist_mgr.get_score(pair)
        if not pair_score:
            return

        if brain and brain.should_skip_pair(pair):
            return

        # v14: Drawdown-adaptive risk scaling — evaluate tier + max positions
        dd_state = None
        max_positions = cfg["max_open_positions"]
        if dd_scaler:
            dd_state = dd_scaler.evaluate(portfolio.drawdown)
            max_positions = min(max_positions, dd_state.max_positions)

        if len(portfolio.open_positions) >= max_positions:
            return
        if portfolio.open_positions_for_pair(pair) >= 1:
            return

        deployed = sum(p.size_gbp for p in portfolio.open_positions)
        max_deployable = portfolio.starting * cfg["max_portfolio_risk"]
        if deployed >= max_deployable:
            return

        try:
            df = preprocessor.process(history)
            if df is None or df.empty or len(df) < 5:
                return

            last_row = df.iloc[-1]
            price_now = float(last_row["close"])

            regime = pair_score.market_regime

            # ── Live regime filter (8-signal composite) ────────────────
            dyn_live_candles = []
            if candle_mgr and candle_mgr.candle_count(pair) > 30:
                dyn_live_candles = candle_mgr.get_history_df(pair).to_dict("records")

            if dyn_live_candles:
                if regime_mod.is_transitioning(dyn_live_candles):
                    log.info(f"Skipping {pair} — TRANSITIONING (live classifier, all entries blocked)")
                    _log_signal(pair, price_now, regime, "HOLD", 0, "", "REJECTED", "LIVE_TRANSITIONING", trigger_type.value)
                    return
                dyn_live_regime = regime_mod.classify_regime(dyn_live_candles, pair)
                if dyn_live_regime == "BEAR_TREND":
                    log.debug(f"Skipping {pair} — BEAR_TREND (live classifier)")
                    _log_signal(pair, price_now, regime, "HOLD", 0, "", "REJECTED", "LIVE_BEAR_TREND", trigger_type.value)
                    return
            elif regime == "BEAR_TREND":
                log.debug(f"Skipping {pair} — BEAR_TREND blocked (hourly regime)")
                _log_signal(pair, price_now, regime, "HOLD", 0, "", "REJECTED", "BEAR_TREND", trigger_type.value)
                return

            # ── Regime-based grid routing (same as original) ──────────
            route = REGIME_STRATEGY.get(regime, "tiered_signal")
            if route == "grid" and grid_strategies is not None:
                if trigger_type == TriggerType.CANDLE_CLOSE:
                    if pair not in grid_strategies:
                        candle_list = [
                            {"high": float(r["high"]), "low": float(r["low"]),
                             "close": float(r["close"])}
                            for _, r in df.tail(25).iterrows()
                        ]
                        grid = GridLive(pair, allocation_gbp=20.0, num_grids=10)
                        if grid.initialise_from_candles(candle_list):
                            grid_strategies[pair] = grid
                            log.info(
                                f"EVAL {pair} close=${price_now:,.4f} "
                                f"regime={regime} trigger={trigger_type.value} "
                                f"-> GRID activated [{grid.lower:.6f}-{grid.upper:.6f}] "
                                f"score={pair_score.total_score:.0f}"
                            )
                        else:
                            route = "tiered_signal"
                    else:
                        log.info(
                            f"EVAL {pair} close=${price_now:,.4f} "
                            f"regime={regime} trigger={trigger_type.value} "
                            f"signal=GRID_ACTIVE strategy=grid "
                            f"score={pair_score.total_score:.0f}"
                        )
                        return
                # For intra-candle triggers on grid pairs, fall through to tiered

            # ── Strategy evaluation ────────────────────────────────────
            strategy_name = "tiered_signal"
            strategy = strategies.get("tiered_signal")
            if not strategy:
                strategy_name = "multi_strategy"
                strategy = strategies["multi_strategy"]

            signals_df = strategy.generate_signals(df)
            latest = signals_df.iloc[-1]
            direction = int(latest.get("signal", 0))
            strength = float(latest.get("signal_strength", 0.5))

            # Fallback to multi_strategy if tiered returned HOLD
            if direction == 0 and strategy_name == "tiered_signal":
                ms = strategies.get("multi_strategy")
                if ms:
                    ms_df = ms.generate_signals(df)
                    ms_latest = ms_df.iloc[-1]
                    if int(ms_latest.get("signal", 0)) != 0:
                        direction = int(ms_latest["signal"])
                        strength = float(ms_latest.get("signal_strength", 0.5))
                        strategy_name = "multi_strategy"

            signal_label = "BUY" if direction == 1 else "SELL" if direction == -1 else "HOLD"

            tier_info = ""
            if "bull_score" in latest.index and "bear_score" in latest.index:
                tier_info = f" bull={latest['bull_score']:.1f} bear={latest['bear_score']:.1f}"

            log.info(
                f"EVAL {pair} close=${price_now:,.4f} regime={regime} "
                f"trigger={trigger_type.value} signal={signal_label} "
                f"strategy={strategy_name} score={pair_score.total_score:.0f}"
                f"{tier_info}"
            )

            if direction == 0:
                _log_signal(pair, price_now, regime, "HOLD", strength, strategy_name, "REJECTED", "HOLD", trigger_type.value)
                return

            # ── SHORT entry validation (v7) ─────────────────────────
            if direction == -1 and dyn_live_candles:
                snap = tech_suite_mod.compute_all(dyn_live_candles)
                if snap:
                    allowed, reason, conf = validate_short_entry(snap, pair)
                    if not allowed:
                        log.info(f"SHORT blocked for {pair}: {reason}")
                        _log_signal(pair, price_now, regime, signal_label, strength, strategy_name, "REJECTED", f"SHORT_BLOCKED:{reason[:30]}", trigger_type.value)
                        return
                else:
                    log.debug(f"SHORT blocked for {pair}: insufficient indicator data")
                    _log_signal(pair, price_now, regime, signal_label, strength, strategy_name, "REJECTED", "SHORT_NO_INDICATORS", trigger_type.value)
                    return

            # ── Trigger-type tier gate ─────────────────────────────────
            min_strength = TRIGGER_MIN_STRENGTH.get(trigger_type, 0.5)
            if strength < min_strength:
                if gate_cal:
                    gate_cal.record("min_signal_strength", strength, min_strength,
                                    passed=False, pair=pair)
                log.info(
                    f"EVAL {pair} trigger={trigger_type.value} "
                    f"strength={strength:.2f} < {min_strength:.2f} "
                    f"(needs STRONG) -> SKIP"
                )
                _log_signal(pair, price_now, regime, signal_label, strength, strategy_name, "REJECTED", "WEAK_SIGNAL", trigger_type.value)
                if journal:
                    try:
                        journal.record(JournalEntry(
                            pair=pair, price=price_now, action="REJECTED",
                            direction=direction, signal_strength=strength,
                            regime=regime, strategy=strategy_name,
                            trigger_type=trigger_type.value,
                            rejection_reason="WEAK_SIGNAL",
                            pair_score=pair_score.total_score,
                            position_count=len(portfolio.open_positions),
                            portfolio_value=portfolio.total_value,
                            cash_available=portfolio.cash,
                            drawdown_pct=portfolio.drawdown,
                        ))
                    except Exception:
                        pass
                return

            min_score_val = cfg.get("min_score", 60)
            if pair_score.total_score < min_score_val:
                if gate_cal:
                    gate_cal.record("min_score", pair_score.total_score, min_score_val,
                                    passed=False, pair=pair)
                log.debug(f"Skipping {pair} — score too low ({pair_score.total_score:.0f})")
                _log_signal(pair, price_now, regime, signal_label, strength, strategy_name, "REJECTED", "LOW_SCORE", trigger_type.value)
                if journal:
                    try:
                        journal.record(JournalEntry(
                            pair=pair, price=price_now, action="REJECTED",
                            direction=direction, signal_strength=strength,
                            regime=regime, strategy=strategy_name,
                            trigger_type=trigger_type.value,
                            rejection_reason="LOW_SCORE",
                            pair_score=pair_score.total_score,
                            position_count=len(portfolio.open_positions),
                            portfolio_value=portfolio.total_value,
                            cash_available=portfolio.cash,
                            drawdown_pct=portfolio.drawdown,
                        ))
                    except Exception:
                        pass
                return

            live_price = feed.get_price(pair)
            if not live_price:
                return

            # ── v8: FORECAST GATE ────────────────────────────────────────
            forecast_size_mult = 1.0
            forecast_stop_mult = 1.5
            if forecast_ensemble:
                try:
                    candles_for_forecast = (
                        hist_store.get_candles(pair, "ONE_HOUR", limit=150)
                        if hist_store else []
                    )
                    if not candles_for_forecast and dyn_live_candles:
                        candles_for_forecast = dyn_live_candles

                    if candles_for_forecast and len(candles_for_forecast) >= 30:
                        fc_signal = forecast_ensemble.forecast(
                            pair=pair,
                            candles=candles_for_forecast,
                            ta_direction=direction,
                        )
                        log.info(
                            f"FORECAST {pair}: {fc_signal.signal} "
                            f"dir={fc_signal.direction} conf={fc_signal.confidence:.2f} "
                            f"garch={fc_signal.garch_regime} | {fc_signal.reason[:60]}"
                        )
                        # v10: persist forecast to session store
                        if _session_store:
                            try:
                                _session_store.record_forecast(
                                    pair=pair, signal=fc_signal.signal,
                                    direction=fc_signal.direction,
                                    confidence=fc_signal.confidence,
                                    size_factor=fc_signal.size_factor,
                                    garch_regime=fc_signal.garch_regime,
                                    model_votes=getattr(fc_signal, "model_votes", None),
                                    ta_direction=direction,
                                    reason=fc_signal.reason[:200],
                                )
                            except Exception:
                                pass

                        if fc_signal.signal == "SKIP":
                            _log_signal(pair, price_now, regime, signal_label, strength, strategy_name, "REJECTED", f"FORECAST_SKIP: {fc_signal.reason[:40]}", trigger_type.value)
                            if journal:
                                try:
                                    journal.record(JournalEntry(
                                        pair=pair, price=price_now, action="REJECTED",
                                        direction=direction, signal_strength=strength,
                                        regime=regime, strategy=strategy_name,
                                        trigger_type=trigger_type.value,
                                        rejection_reason="FORECAST_SKIP",
                                        pair_score=pair_score.total_score,
                                        forecast_signal=fc_signal.signal,
                                        forecast_confidence=fc_signal.confidence,
                                        forecast_direction=fc_signal.direction,
                                        position_count=len(portfolio.open_positions),
                                        portfolio_value=portfolio.total_value,
                                        cash_available=portfolio.cash,
                                        drawdown_pct=portfolio.drawdown,
                                    ))
                                except Exception:
                                    pass
                            return

                        if fc_signal.signal == "ENTRY_BLOCK":
                            _log_signal(pair, price_now, regime, signal_label, strength, strategy_name, "REJECTED", f"FORECAST_BLOCK: {fc_signal.reason[:40]}", trigger_type.value)
                            if journal:
                                try:
                                    journal.record(JournalEntry(
                                        pair=pair, price=price_now, action="REJECTED",
                                        direction=direction, signal_strength=strength,
                                        regime=regime, strategy=strategy_name,
                                        trigger_type=trigger_type.value,
                                        rejection_reason="FORECAST_BLOCK",
                                        pair_score=pair_score.total_score,
                                        forecast_signal=fc_signal.signal,
                                        forecast_confidence=fc_signal.confidence,
                                        forecast_direction=fc_signal.direction,
                                        position_count=len(portfolio.open_positions),
                                        portfolio_value=portfolio.total_value,
                                        cash_available=portfolio.cash,
                                        drawdown_pct=portfolio.drawdown,
                                    ))
                                except Exception:
                                    pass
                            return

                        if fc_signal.signal == "ENTRY_BOOST":
                            forecast_size_mult = fc_signal.size_factor
                        forecast_stop_mult = fc_signal.stop_multiplier
                except Exception as e:
                    log.debug(f"Forecast gate error {pair}: {e}")

            # ── v9: STRATEGY ENGINE (optional secondary confirmation) ──────
            v9_strategy_name = ""
            if strategy_pipeline and dyn_live_candles:
                try:
                    snap_v9 = tech_suite_mod.compute_all(dyn_live_candles)
                    if snap_v9:
                        v9_dec, v9_name = strategy_pipeline.get_decision(
                            pair, regime, snap_v9, direction=direction,
                        )
                        if v9_dec and v9_dec.should_enter:
                            v9_strategy_name = v9_name
                            log.info(
                                f"v9 STRATEGY {pair}: {v9_name} ENTER "
                                f"conf={v9_dec.confidence:.2f} "
                                f"dir={'+' if v9_dec.direction == 1 else '-'}"
                            )
                        # v10: persist strategy decision
                        if _session_store and v9_dec:
                            try:
                                _session_store.record_strategy_decision(
                                    pair=pair, regime=regime, strategy=v9_name,
                                    source="v9_pipeline",
                                    confidence=v9_dec.confidence,
                                    reason="enter" if v9_dec.should_enter else "skip",
                                )
                            except Exception:
                                pass
                except Exception as e:
                    log.debug(f"v9 strategy engine error {pair}: {e}")

            # ── v11: Correlation gate ──────────────────────────────────
            if corr_matrix:
                open_pairs = [p.pair for p in portfolio.open_positions]
                corr_check = corr_matrix.check_entry(pair, open_pairs)
                if corr_check.blocked:
                    log.debug(f"CORR_BLOCK {pair}: {corr_check.reason}")
                    _log_signal(pair, price_now, regime, signal_label, strength,
                                strategy_name, "REJECTED",
                                f"CORR:{corr_check.reason[:30]}",
                                trigger_type.value)
                    return

            # ── Position sizing (v12: larger, fewer trades) ────────
            brain_mult = brain.get_sizing_multiplier(pair) if brain else 1.0
            max_pct = pair_score.max_position_pct * brain_mult
            score_mult = min(1.0, pair_score.total_score / 65.0)  # v15: align with min_score threshold
            intra_mult = (1.0 if trigger_type == TriggerType.CANDLE_CLOSE
                          else INTRA_CANDLE_SIZE_MULT)
            size_gbp = min(
                portfolio.starting * max_pct * score_mult * intra_mult * forecast_size_mult,
                portfolio.cash * 0.40,
                40.0,     # v15: cap at 40 (was 25) — larger trades, less fee drag
            )
            min_size = cfg.get("min_position_gbp", 10.0)
            size_gbp = max(size_gbp, min_size)

            # v11: Quant sizing — Kelly + VaR + regime/drawdown/heat
            if quant_sizer:
                snap_q = portfolio.snapshot()
                open_pos_list = [
                    {"size_gbp": p.size_gbp, "entry_price": p.entry_price,
                     "stop_loss": p.stop_loss}
                    for p in portfolio.open_positions
                ]
                q_rec = quant_sizer.recommend(
                    portfolio_value=snap_q["total_value"],
                    base_size_gbp=size_gbp,
                    win_rate=(brain.total_wins / brain.total_trades if brain and brain.total_trades > 0 else 0.5),
                    avg_win=_brain_avg_win(brain),
                    avg_loss=_brain_avg_loss(brain),
                    regime=regime,
                    current_drawdown_pct=snap_q.get("drawdown_pct", 0),
                    open_positions=open_pos_list,
                    total_trades=brain.total_trades if brain else 0,
                )
                clamped_mult = max(0.50, q_rec.final_mult)  # v15: never reduce below 50%
                size_gbp *= clamped_mult
                size_gbp = max(size_gbp, min_size)
                if clamped_mult < 0.8:
                    log.info(f"QUANT_SCALE {pair}: {clamped_mult:.2f}x ({q_rec.reason})")

            # v14: Drawdown-adaptive sizing multiplier
            if dd_state and dd_state.size_mult < 1.0:
                size_gbp *= dd_state.size_mult
                size_gbp = max(size_gbp, min_size)
                log.info(f"DD_SCALE {pair}: {dd_state.size_mult:.2f}x "
                         f"(tier={dd_state.tier_name} DD={dd_state.drawdown_pct:.2%})")

            # v15: Re-apply hard cap after all multipliers (quant sizer can boost >1.0x)
            size_gbp = min(size_gbp, 40.0)

            # v14: ATR-based dynamic SL/TP — replace fixed 3%/9%
            atr_val = float(last_row.get("atr_14", 0)) if "atr_14" in last_row.index else None
            if atr_calc and atr_val and atr_val > 0:
                stop_levels = atr_calc.compute(
                    entry_price=live_price, direction=direction,
                    atr=atr_val, close=price_now,
                )
                sl_pct = stop_levels.sl_pct
                tp_pct = stop_levels.tp_pct
                log.debug(f"ATR_STOPS {pair}: ATR%={stop_levels.atr_pct:.3%} "
                          f"SL={sl_pct:.2%} TP={tp_pct:.2%} src={stop_levels.source}")
            else:
                sl_pct = CFG["stop_loss_pct"]
                tp_pct = CFG["take_profit_pct"]

            # v14: Smart Order Router — unified execution cost model
            spread_bps = feed.get_spread_bps(pair)
            sig_type = "candle" if trigger_type == TriggerType.CANDLE_CLOSE else "breakout"
            if router:
                exec_plan = router.plan_execution(
                    pair=pair, direction=direction, base_size_gbp=size_gbp,
                    live_price=live_price, spread_bps=spread_bps,
                    signal_type=sig_type,
                    stop_loss_pct=sl_pct,
                    take_profit_pct=tp_pct,
                )
                if not exec_plan.approved:
                    log.info(f"ROUTER_REJECT {pair}: {exec_plan.rejection_reason}")
                    _log_signal(pair, price_now, regime, signal_label, strength,
                                v9_strategy_name or strategy_name, "REJECTED",
                                f"ROUTER:{exec_plan.rejection_reason[:40]}",
                                trigger_type.value)
                    return
                size_gbp = exec_plan.adjusted_size_gbp
                fill_price = exec_plan.fill_price
            else:
                slippage_pct = (spread_bps / 10000) * 0.5
                fill_price = live_price * (1 + slippage_pct * direction)

            if direction == 1:
                sl_price = fill_price * (1 - sl_pct)
                tp_price = fill_price * (1 + tp_pct)
            else:
                sl_price = fill_price * (1 + sl_pct)
                tp_price = fill_price * (1 - tp_pct)

            quote_ccy = getattr(pair_score, "quote_currency", "USD")
            # v12: Only use multi-TP for positions large enough to justify the fees
            if size_gbp >= cfg.get("multi_tp_min_gbp", 25.0):
                tp_targets = make_tp_targets(tp_pct)
            else:
                tp_targets = None  # Single TP — one exit, one fee
            pos = portfolio.open_position(
                pair=pair,
                direction=direction,
                size_gbp=size_gbp,
                entry_price=fill_price,
                stop_loss=sl_price,
                take_profit=tp_price,
                strategy=v9_strategy_name or strategy_name,
                regime=regime,
                signal_strength=strength,
                quote_currency=quote_ccy,
                tp_targets=tp_targets,
                sl_timeout_s=cfg["sl_timeout_s"],
            )

            if pos:
                # v14: Record gate pass decisions (signal strength + score)
                if gate_cal:
                    gate_cal.record("min_signal_strength", strength,
                                    TRIGGER_MIN_STRENGTH.get(trigger_type, 0.5),
                                    passed=True, pair=pair, trade_id=pos.id)
                    gate_cal.record("min_score", pair_score.total_score,
                                    cfg.get("min_score", 60),
                                    passed=True, pair=pair, trade_id=pos.id)
                # v14: Record fill in router for learning
                if router:
                    router.record_fill(pair, live_price, fill_price, direction,
                                       size_gbp, spread_bps)
                side = "BUY" if direction == 1 else "SELL"
                tier = "STRONG" if strength >= 0.5 else "MODERATE"
                effective_strat = v9_strategy_name or strategy_name
                log.info(
                    f"OPENED {pos.id} {side} {pair} "
                    f"GBP{size_gbp:.2f} @ ${fill_price:,.4f} "
                    f"SL=${sl_price:,.4f} TP=${tp_price:,.4f} "
                    f"score={pair_score.total_score:.0f} "
                    f"strategy={effective_strat} tier={tier} "
                    f"trigger={trigger_type.value}"
                )
                _log_signal(pair, price_now, regime, signal_label, strength, effective_strat, "TAKEN", f"GBP{size_gbp:.2f}", trigger_type.value)
                # v13: Journal TAKEN entry
                if journal:
                    try:
                        fc_sig = ""
                        fc_conf = 0.0
                        fc_dir = ""
                        try:
                            fc_sig = fc_signal.signal
                            fc_conf = fc_signal.confidence
                            fc_dir = fc_signal.direction
                        except NameError:
                            pass
                        journal.record(JournalEntry(
                            pair=pair, price=fill_price, action="TAKEN",
                            direction=direction, signal_strength=strength,
                            regime=regime, strategy=effective_strat,
                            trigger_type=trigger_type.value,
                            pair_score=pair_score.total_score,
                            spread_bps=spread_bps, size_gbp=size_gbp,
                            position_count=len(portfolio.open_positions),
                            portfolio_value=portfolio.total_value,
                            cash_available=portfolio.cash,
                            drawdown_pct=portfolio.drawdown,
                            forecast_signal=fc_sig,
                            forecast_confidence=fc_conf,
                            forecast_direction=fc_dir,
                            brain_mult=brain_mult,
                            brain_win_rate=(brain.total_wins / brain.total_trades * 100 if brain and brain.total_trades > 0 else 0),
                            trade_id=pos.id,
                        ))
                    except Exception:
                        pass
                if dca_manager and not dca_manager.has_position(pair):
                    dca_manager.register_entry(pair, direction, fill_price, size_gbp)
                telegram(
                    f"PAPER TRADE (NOT REAL)\n"
                    f"{side} {pair} [{tier}] [{trigger_type.value}]\n"
                    f"Score: {pair_score.total_score:.0f}/100 | {strategy_name}\n"
                    f"GBP{size_gbp:.2f} @ ${fill_price:,.4f}\n"
                    f"SL ${sl_price:,.4f} | TP ${tp_price:,.4f}"
                )

        except Exception as e:
            log.error(f"Signal error on {pair}: {e}", exc_info=True)

    return on_evaluate


# ── Trade closed callback ─────────────────────────────────────────────
def make_trade_closed_cb(watchlist_mgr, brain, protection=None,
                         ledger=None, learner=None, opp_ranker=None,
                         session_store=None, quant_sizer=None,
                         journal=None, scorecard=None, dd_scaler=None,
                         gate_cal=None):
    def on_closed(t: dict):
        icon = "TP" if t["reason"] == "TAKE_PROFIT" else "SL"
        log.info(
            f"{icon} CLOSED {t['pair']} {t['direction']} "
            f"P&L=GBP{t['pnl_gbp']:+.2f} ({t['pnl_pct']*100:+.2f}%) "
            f"after {t['duration_min']:.0f}min [{t.get('strategy','')}]"
        )
        watchlist_mgr.record_trade_pnl(t["pair"], t["pnl_gbp"])
        # Feed the brain — it learns from every trade
        brain.record_trade(t)
        # Protection engine: record close for cooldown + SL rate tracking
        if protection:
            protection.record_trade_close(t)
        # Statistical learner: record outcome for Wilson score CI
        if learner:
            learner.record_outcome(t)
        # Event ledger: persist trade close
        if ledger:
            ledger.record("trade_close", pair=t["pair"], data=t)
        # v7: Notify opportunity ranker (30-min cooldown on this pair)
        if opp_ranker:
            opp_ranker.on_trade_closed(t["pair"])
        # v10: Persist to session store
        if session_store:
            try:
                session_store.record_trade(t)
            except Exception:
                pass
        # v11: Feed P&L into VaR history for quant sizing
        if quant_sizer and t.get("pnl_pct"):
            quant_sizer.record_pnl(t["pnl_pct"])
        # v13: Record trade outcome in journal
        if journal and t.get("id"):
            try:
                journal.record_trade_outcome(
                    trade_id=t["id"],
                    pnl_gbp=t.get("pnl_gbp", 0),
                    pnl_pct=t.get("pnl_pct", 0),
                    exit_reason=t.get("reason", ""),
                    duration_min=t.get("duration_min", 0),
                )
            except Exception:
                pass
        # v14: Record trade in strategy scorecard
        if scorecard:
            try:
                scorecard.record_trade(t)
            except Exception:
                pass
        # v14: Feed trade outcome into drawdown scaler for recovery tracking
        if dd_scaler:
            dd_scaler.on_trade_closed(won=t.get("pnl_gbp", 0) > 0)
        # v14: Feed trade outcome into gate calibrator
        if gate_cal and t.get("id"):
            gate_cal.record_outcome(t["id"], profitable=t.get("pnl_gbp", 0) > 0)
        telegram(
            f"{icon} (PAPER)\n"
            f"{t['pair']} {t['direction']}\n"
            f"P&L: GBP{t['pnl_gbp']:+.2f} ({t['pnl_pct']*100:+.2f}%)\n"
            f"${t['entry_price']:,.4f} -> ${t['exit_price']:,.4f} "
            f"{t['duration_min']:.0f}min"
        )
    return on_closed


# ── Dashboard ─────────────────────────────────────────────────────────
def build_dashboard(portfolio, feed, watchlist_mgr, session_start,
                    breakout_det=None, dynamic_mgr=None) -> Panel:
    snap = portfolio.snapshot()
    elapsed = datetime.now(timezone.utc) - session_start
    h, rem = divmod(int(elapsed.total_seconds()), 3600)
    m, secs = divmod(rem, 60)

    pnl_col = "green" if snap["day_pnl_gbp"] >= 0 else "red"

    # Watchlist table
    wl_table = Table(box=box.MINIMAL, show_header=True, header_style="bold cyan", padding=(0, 1))
    wl_table.add_column("Pair", width=12)
    wl_table.add_column("Score", width=6, justify="right")
    wl_table.add_column("Regime", width=16)
    wl_table.add_column("Strategy", width=20)
    wl_table.add_column("Price", width=14, justify="right")
    wl_table.add_column("Ticks", width=7, justify="right")
    wl_table.add_column("P&L", width=9, justify="right")
    wl_table.add_column("Feed", width=6, justify="center")

    active_pairs = watchlist_mgr.get_active_pairs()
    for sym in active_pairs[:20]:
        pair_score = watchlist_mgr.get_score(sym)
        p = feed.get_latest(sym)
        perf = watchlist_mgr._pair_performance.get(sym, 0.0)
        ok = feed.is_healthy(sym)
        pc = "green" if perf >= 0 else "red"
        wl_table.add_row(
            sym,
            f"{pair_score.total_score:.0f}" if pair_score else "-",
            pair_score.market_regime if pair_score else "-",
            pair_score.recommended_strategy if pair_score else "-",
            f"${p['price']:,.4f}" if p.get("price") else "-",
            str(feed.tick_count(sym)),
            f"[{pc}]{perf:+.2f}[/{pc}]",
            "[green]OK[/green]" if ok else "[red]X[/red]",
        )

    # Open positions
    pos_table = Table(box=box.MINIMAL, show_header=True, header_style="bold yellow", padding=(0, 1))
    pos_table.add_column("ID", width=5)
    pos_table.add_column("Pair", width=12)
    pos_table.add_column("Side", width=5)
    pos_table.add_column("Size", width=7, justify="right")
    pos_table.add_column("Entry", width=12, justify="right")
    pos_table.add_column("Live", width=12, justify="right")
    pos_table.add_column("P&L", width=12, justify="right")
    pos_table.add_column("SL", width=12)
    pos_table.add_column("TP", width=12)

    for p in snap["positions"]:
        col = "green" if p["pnl_gbp"] >= 0 else "red"
        pos_table.add_row(
            p["id"], p["pair"], p["direction"],
            f"GBP{p['size_gbp']:.2f}",
            f"${p['entry']:,.4f}", f"${p['current']:,.4f}",
            f"[{col}]{p['pnl_gbp']:+.2f} ({p['pnl_pct']:+.1f}%)[/{col}]",
            f"${p['stop_loss']:,.4f}", f"${p['take_profit']:,.4f}",
        )
    if not snap["positions"]:
        pos_table.add_row("-", "No open positions", "", "", "", "", "", "", "")

    trades = snap["trades"]
    wins = [t for t in trades if t["pnl_gbp"] > 0]
    losses = [t for t in trades if t["pnl_gbp"] <= 0]
    wr = f"{len(wins)/len(trades)*100:.0f}%" if trades else "-"
    ev = f"GBP{sum(t['pnl_gbp'] for t in trades)/len(trades):+.2f}" if trades else "-"

    body = (
        f"\n[bold yellow]PAPER TRADING -- AUTONOMOUS MODE -- "
        f"{len(active_pairs)} PAIRS -- DUMMY GBP -- ZERO REAL MONEY[/bold yellow]\n\n"
        f"[bold]PORTFOLIO[/bold]\n"
        f"  Starting: [bold]GBP{snap['starting']:.2f}[/bold]  "
        f"Current: [bold]GBP{snap['total_value']:.2f}[/bold]  "
        f"[{pnl_col}][bold]GBP{snap['day_pnl_gbp']:+.2f} ({snap['day_pnl_pct']:+.2f}%)[/bold][/{pnl_col}]\n"
        f"  Cash: GBP{snap['cash']:.2f}  "
        f"Deployed: GBP{snap['starting']-snap['cash']:.2f}  "
        f"DD: {snap['drawdown_pct']:.1f}%  "
        f"Fees: GBP{snap['total_fees']:.3f}\n"
        f"  Trades: {len(trades)} | Wins: {len(wins)} | "
        f"Losses: {len(losses)} | WR: {wr} | EV/trade: {ev}\n"
    )
    if breakout_det:
        bk = breakout_det.stats()
        body += (
            f"  [bold magenta]Breakout Detector:[/bold magenta] "
            f"Detected={bk['breakouts_detected']} Entered={bk['entries_opened']} "
            f"Cooldowns={bk['cooldowns_active']}\n"
        )
    body += (
        f"\n[bold]ACTIVE WATCHLIST ({len(active_pairs)} pairs -- auto-selected)[/bold]\n"
    )
    body += str(wl_table)
    body += "\n\n[bold]OPEN POSITIONS[/bold]\n"
    body += str(pos_table)

    # Dynamic candle trigger stats
    if dynamic_mgr:
        all_stats = dynamic_mgr.get_all_stats()
        if all_stats:
            trig_table = Table(
                box=box.MINIMAL, show_header=True,
                header_style="bold magenta", padding=(0, 1),
            )
            trig_table.add_column("Pair", width=12)
            trig_table.add_column("Candle%", width=8, justify="right")
            trig_table.add_column("Body%", width=8, justify="right")
            trig_table.add_column("Threshold", width=10, justify="right")
            trig_table.add_column("Evals", width=6, justify="right")
            trig_table.add_column("Last Trigger", width=18)
            for pair_name in sorted(all_stats.keys()):
                s = all_stats[pair_name]
                last = s.get("last_trigger_type") or "-"
                t_time = s.get("last_trigger_time") or ""
                if last != "-" and t_time:
                    last = f"{last} {t_time}"
                trig_table.add_row(
                    pair_name,
                    f"{s['candle_progress_pct']:.0f}%",
                    f"{s['body_pct']:+.1f}%",
                    f"{s['current_threshold']*100:.2f}%",
                    str(s["eval_count"]),
                    last,
                )
            body += "\n\n[bold]DYNAMIC CANDLE TRIGGERS (per-coin, independent)[/bold]\n"
            body += str(trig_table)

    if snap["halted"]:
        body += f"\n\n[bold red]HALTED: {snap['halt_reason']}[/bold red]"

    return Panel(
        body,
        title=(
            f"[bold cyan]AUTONOMOUS BOT  "
            f"{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}  "
            f"Elapsed {h:02d}:{m:02d}:{secs:02d}[/bold cyan]"
        ),
        border_style="cyan",
    )


# ── EOD report ────────────────────────────────────────────────────────
def generate_eod_report(portfolio, feed, watchlist_mgr, session_start, gbp_usd):
    snap = portfolio.snapshot()
    trades = snap["trades"]
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    session_dir = f"logs/auto_{date}"
    os.makedirs(session_dir, exist_ok=True)

    wins = [t for t in trades if t["pnl_gbp"] > 0]
    losses = [t for t in trades if t["pnl_gbp"] <= 0]
    wr = len(wins) / len(trades) * 100 if trades else 0
    ev = sum(t["pnl_gbp"] for t in trades) / len(trades) if trades else 0
    duration_h = (datetime.now(timezone.utc) - session_start).total_seconds() / 3600

    pair_pnl = {}
    for t in trades:
        pair_pnl[t["pair"]] = pair_pnl.get(t["pair"], 0.0) + t["pnl_gbp"]

    best_pair = max(pair_pnl, key=pair_pnl.get) if pair_pnl else "N/A"
    worst_pair = min(pair_pnl, key=pair_pnl.get) if pair_pnl else "N/A"

    active = watchlist_mgr.get_active_pairs()

    # Feed stats
    feed_stats = ""
    for sym in active:
        ticks = feed.tick_count(sym)
        healthy = feed.is_healthy(sym)
        feed_stats += f"  {sym}: {ticks} ticks, {'healthy' if healthy else 'STALE'}\n"

    report = f"""# AUTONOMOUS TRADING BOT -- SESSION REPORT
Date: {date}  |  Duration: {duration_h:.1f}h  |  Generated: {datetime.now(timezone.utc).strftime('%H:%M UTC')}

> ALL FIGURES ARE PAPER TRADES ON DUMMY CURRENCY. ZERO REAL MONEY.

---

## PORTFOLIO SUMMARY

| Metric | Value |
|--------|-------|
| Starting Capital | GBP{snap['starting']:.2f} (dummy) |
| **Final Value** | **GBP{snap['total_value']:.2f}** (dummy) |
| **Net P&L** | **GBP{snap['day_pnl_gbp']:+.2f} ({snap['day_pnl_pct']:+.2f}%)** |
| Total Trades | {len(trades)} |
| Win Rate | {wr:.1f}% |
| EV per Trade | GBP{ev:+.2f} |
| Max Drawdown | {snap['drawdown_pct']:.2f}% |
| Total Fees | GBP{snap['total_fees']:.3f} |

---

## AUTONOMOUS PAIR SELECTION

The bot independently selected {len(active)} pairs from all Coinbase.

## FEED STATISTICS

{feed_stats}

---

## ALL TRADES

| # | Pair | Side | Strategy | Size | Entry | Exit | P&L | Reason | Duration |
|---|------|------|----------|------|-------|------|-----|--------|----------|
"""
    for i, t in enumerate(trades, 1):
        report += (
            f"| {i} | {t['pair']} | {t['direction']} | {t.get('strategy','')} | "
            f"GBP{t['size_gbp']:.2f} | ${t['entry_price']:,.4f} | ${t['exit_price']:,.4f} | "
            f"GBP{t['pnl_gbp']:+.2f} | {t['reason']} | {t['duration_min']:.0f}min |\n"
        )
    if not trades:
        report += "| --- | No trades executed | | | | | | | | |\n"

    report += f"""
---

## PAIR PERFORMANCE

"""
    if pair_pnl:
        for pair, pnl in sorted(pair_pnl.items(), key=lambda x: x[1], reverse=True):
            score = watchlist_mgr.get_score(pair)
            pair_trades = [t for t in trades if t["pair"] == pair]
            pair_wr = len([t for t in pair_trades if t["pnl_gbp"] > 0]) / len(pair_trades) * 100 if pair_trades else 0
            regime = score.market_regime if score else "?"
            report += f"- **{pair}**: GBP{pnl:+.2f} ({len(pair_trades)} trades, {pair_wr:.0f}% WR, {regime})\n"

    report += f"""
---

## WATCHLIST SCORES

{watchlist_mgr.get_watchlist_report()}

---

## VERDICT

"""
    if trades and snap["day_pnl_gbp"] > 0 and wr > 45:
        report += "**STRONG SESSION** -- System generating positive returns.\n"
    elif trades and snap["day_pnl_gbp"] > -5:
        report += "**MIXED SESSION** -- Review scoring and strategy alignment.\n"
    elif trades:
        report += "**NEGATIVE SESSION** -- Investigate scoring accuracy.\n"
    else:
        report += "**NO TRADES** -- Strategy filters rejected all signals. May need looser params or different market conditions.\n"

    if pair_pnl:
        report += f"\nBest pair: **{best_pair}** (GBP{pair_pnl.get(best_pair, 0):+.2f})\n"
        report += f"Worst pair: **{worst_pair}** (GBP{pair_pnl.get(worst_pair, 0):+.2f})\n"

    report += """
---

> ALL RESULTS ARE SIMULATED PAPER TRADES. ZERO REAL MONEY.
"""

    path = f"{session_dir}/EOD_REPORT.md"
    with open(path, "w") as f:
        f.write(report)
    with open(f"{session_dir}/snapshot.json", "w") as f:
        json.dump(snap, f, indent=2, default=str)

    log.info(f"Report saved -> {path}")
    col = "green" if snap["day_pnl_gbp"] >= 0 else "red"
    console.print(f"\n[bold green]Report: {path}[/bold green]")
    console.print(f"[{col}]P&L: GBP{snap['day_pnl_gbp']:+.2f} | "
                  f"Trades: {len(trades)} | WR: {wr:.0f}% | EV: GBP{ev:+.2f}[/{col}]")

    telegram(
        f"AUTO BOT SESSION COMPLETE ({date})\n"
        f"P&L: GBP{snap['day_pnl_gbp']:+.2f} ({snap['day_pnl_pct']:+.2f}%)\n"
        f"Trades: {len(trades)} | WR: {wr:.0f}% | EV: GBP{ev:+.2f}\n"
        f"Active pairs: {len(active)}"
    )


# ── Main ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Autonomous crypto trading bot")
    ap.add_argument("--capital", type=float, default=200.0)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--watchlist-size", type=int, default=20)
    ap.add_argument("--min-volume", type=float, default=100_000,
                    help="Min 24h volume USD-equivalent for pair inclusion")
    ap.add_argument("--include-meme", action="store_true",
                    help="Include high-risk meme coins")
    args = ap.parse_args()

    # ── SAFETY GATE ───────────────────────────────────────────────────
    if not settings.paper_trading:
        sys.exit("PAPER_TRADING must be True. Aborting.")
    if settings.live_trading_enabled:
        sys.exit("LIVE_TRADING_ENABLED must be False. Aborting.")

    CFG["watchlist_size"] = args.watchlist_size

    console.print("\n[bold green]SAFETY GATES PASSED -- PAPER MODE[/bold green]")
    console.print("[bold yellow]AUTONOMOUS BOT -- DUMMY GBP -- ZERO REAL MONEY[/bold yellow]\n")
    console.print(f"Capital: GBP{args.capital:.0f}  |  Duration: {args.hours:.0f}h  "
                  f"|  Watchlist: {args.watchlist_size} pairs\n")

    gbp_usd = get_gbp_usd()
    console.print(f"GBP/USD: {gbp_usd:.4f}\n")

    # Warm up FX rate cache for multi-currency volume normalization
    from market.fx_rates import fx_cache
    fx_cache.get_usd_rate("EUR")  # Triggers first fetch of all rates
    console.print("[cyan]FX rate cache warmed up (multi-currency scanning)[/cyan]")

    # ── PHASE 1: MARKET SCANNING ──────────────────────────────────────
    console.print("[bold cyan]PHASE 1: SCANNING ENTIRE COINBASE MARKET...[/bold cyan]")
    console.print("[dim]Discovers all coins + all quote currencies, scores on 12 dimensions, selects best.[/dim]\n")

    watchlist_mgr = WatchlistManager(watchlist_size=args.watchlist_size)
    active_pairs = watchlist_mgr.initialise(
        min_volume_usd=args.min_volume,
        include_high_risk=args.include_meme,
    )

    console.print(f"\n[bold green]WATCHLIST SELECTED: {len(active_pairs)} pairs[/bold green]")
    console.print(watchlist_mgr.get_watchlist_report())
    console.print()

    # ── PHASE 2: INIT TRADING COMPONENTS ────────────────────────────

    # v10: Session store — central database for cross-session analytics
    global _session_store
    session_store = SessionStore(db_path="data/session_store.db")
    session_store.start_session(
        capital_gbp=args.capital,
        config=CFG,
        watchlist=[p for p in active_pairs],
    )
    _session_store = session_store
    console.print(f"[cyan]Session store: {session_store.session_id} "
                  f"(db={session_store._db_path})[/cyan]")

    # v13: Trade Outcome Journal — structured decision log
    journal = TradeJournal(
        db_path="data/trade_journal.db",
        session_id=session_store.session_id,
    )
    console.print(f"[cyan]Trade journal: {journal._db_path} "
                  f"(session={journal.session_id})[/cyan]")

    # v14: Strategy Scorecard — per-strategy performance tracking + dynamic weighting
    scorecard = StrategyScorecard(
        db_path="data/strategy_scorecard.db",
        session_id=session_store.session_id,
    )
    sc_count = scorecard.trade_count()
    console.print(f"[cyan]Strategy scorecard: {sc_count} historical trades loaded[/cyan]")

    # v14: Smart Order Router — unified execution cost model + pre-execution quality gate
    order_router = SmartOrderRouter()
    console.print("[cyan]Smart order router: ready (spread gate + cost gate + fill model)[/cyan]")

    # v14: ATR-based dynamic SL/TP — replaces fixed 3%/9% with volatility-adaptive levels
    atr_calc = ATRStopCalculator()
    console.print("[cyan]ATR stop calculator: ready (SL=1.5×ATR, TP=2.0×R:R, bounds 0.5-5%/1-10%)[/cyan]")

    # v14: Drawdown-adaptive risk scaling — multi-tier (NORMAL→CAUTION→DEFENSE→SURVIVAL)
    dd_scaler = DrawdownScaler(default_max_positions=CFG["max_open_positions"])
    console.print("[cyan]Drawdown scaler: ready (4 tiers, velocity detection, recovery tracking)[/cyan]")

    # v14: Gate auto-calibration — tracks gate decisions and suggests threshold adjustments
    gate_cal = GateCalibrator(db_path="data/gate_calibrator.db")
    gc_stats = gate_cal.stats()
    console.print(f"[cyan]Gate calibrator: {gc_stats['total_decisions']} historical decisions, "
                  f"{gc_stats['gates_tracked']} gates tracked[/cyan]")

    # v10: Load cross-session insights at startup
    cross_learner = CrossSessionLearner(session_store)
    cross_insights = cross_learner.load_insights()
    console.print(
        f"[cyan]Cross-session: {cross_insights.total_historical_trades} trades, "
        f"{cross_insights.sessions_analyzed} sessions, "
        f"trend={cross_insights.session_trend}[/cyan]"
    )
    if cross_insights.pair_blacklist:
        console.print(f"[yellow]Blacklisted pairs: {', '.join(cross_insights.pair_blacklist)}[/yellow]")
    if cross_insights.combo_blacklist:
        console.print(f"[yellow]Blacklisted combos: {len(cross_insights.combo_blacklist)}[/yellow]")
    if cross_insights.hour_skips:
        console.print(f"[yellow]Hour skips: {cross_insights.hour_skips}[/yellow]")

    # U8: Event ledger (SQLite) — records everything for post-session analysis
    ledger = EventLedger()
    ledger.save_config_snapshot(CFG)
    console.print(f"[cyan]Event ledger: session {ledger.session_id}[/cyan]")

    # U7: Statistical learner — Wilson score CI, time-decayed, regime-partitioned
    learner = StatisticalLearner(ledger=ledger)
    learner.load_from_ledger()
    console.print("[cyan]Statistical learner loaded[/cyan]")

    # Trade brain — learns from every trade, adapts parameters
    brain = TradeBrain(ledger=ledger)
    brain.load()  # Load learning from previous sessions
    brain._learner = learner  # Wire learner for Wilson score sizing
    console.print(f"[cyan]Trade brain loaded: {brain.total_trades} previous trades, "
                  f"GBP{brain.total_pnl:+.2f}[/cyan]")

    # U3: Volatility estimator — dynamic thresholds replace hardcoded %
    vol_estimator = VolatilityEstimator()
    console.print("[cyan]Volatility estimator: ready (dynamic thresholds)[/cyan]")

    portfolio = PaperPortfolio(args.capital, gbp_usd, vol_estimator=vol_estimator)
    portfolio.daily_loss_limit = CFG["daily_loss_limit"]
    portfolio.max_drawdown_pct = CFG["max_drawdown_pct"]

    # U2: Microstructure monitor — spread/OFI gates
    microstructure = MicrostructureMonitor()
    console.print("[cyan]Microstructure monitor: 3-gate confirmation[/cyan]")

    # U4: Protection engine — 5 layers gate every entry
    protection = ProtectionEngine(brain=brain, vol_estimator=vol_estimator)
    console.print("[cyan]Protection engine: 5 layers armed[/cyan]")

    # U5: Kill switch — last line of defence (feed wired later)
    # Paper mode: log + pause (30min auto-reset), don't close positions or halt
    kill_switch = KillSwitch(
        portfolio, feed=None, vol_estimator=vol_estimator, ledger=ledger,
        paper_mode=settings.paper_trading,
    )
    mode_label = "PAPER (log+pause)" if settings.paper_trading else "LIVE (halt+flatten)"
    console.print(f"[cyan]Kill switch: 5 triggers armed ({mode_label})[/cyan]")

    # U9: Execution quality monitor — spread-aware sizing, slippage tracking
    exec_quality = ExecutionQualityMonitor(
        vol_estimator=vol_estimator, kill_switch=kill_switch
    )
    console.print("[cyan]Execution quality monitor: spread-aware sizing[/cyan]")

    # Grid + DCA modules
    grid_strategies: dict[str, GridLive] = {}
    dca_manager = DCAManager(
        max_safety_orders=0,        # DISABLED — net -3.07 GBP over 29 trades
        safety_order_pct=0.02,
        safety_order_scale=1.5,
        take_profit_pct=0.015,
    )
    console.print("[cyan]DCA manager: safety orders DISABLED (negative EV)[/cyan]")
    console.print("[cyan]Grid strategy: auto-init for range-bound pairs[/cyan]")

    # v11: Quantitative skills
    quant_sizer = QuantSizer(
        max_portfolio_heat=0.25, var_confidence=0.95, max_var_pct=0.05,
    )
    corr_matrix = CorrelationMatrix(
        window=48, block_threshold=0.85, min_observations=20,
    )
    # Seed VaR history from session store
    hist_trades = session_store.get_all_trades(limit=500)
    for ht in hist_trades:
        if ht.get("pnl_pct"):
            quant_sizer.record_pnl(ht["pnl_pct"])
    console.print(f"[cyan]Quant sizer: Kelly + VaR({len(hist_trades)} trades seeded) + "
                  f"regime/drawdown/heat scaling[/cyan]")
    console.print(f"[cyan]Correlation matrix: dynamic {corr_matrix._block_threshold:.0%} "
                  f"block threshold[/cyan]")

    strategies = {name: cls() for name, cls in STRATEGY_MAP.items()}
    # Dynamic per-coin candle manager replaces fixed-interval CandleBuilder
    dynamic_config = DynamicCandleConfig(
        candle_duration_s=CFG["signal_tf_min"] * 60,
        adaptive_thresholds=True,
    )
    candle_mgr = DynamicCandleManager(
        config=dynamic_config, vol_estimator=vol_estimator,
    )
    fetcher = CoinbaseDataFetcher(granularity="1h")

    # v7: Opportunity ranker — cross-pair scorer (doesn't need feed)
    opp_ranker = OpportunityRanker(
        watchlist_mgr, candle_mgr,
        tech_suite_mod, regime_mod, CFG,
    )
    console.print("[cyan]Opportunity ranker: cross-pair scoring (rerank every 2min)[/cyan]")

    # Wire trade closed callback with all modules (including opp_ranker)
    portfolio.on_trade_closed = make_trade_closed_cb(
        watchlist_mgr, brain, protection=protection,
        ledger=ledger, learner=learner, opp_ranker=opp_ranker,
        session_store=session_store, quant_sizer=quant_sizer,
        journal=journal, scorecard=scorecard, dd_scaler=dd_scaler,
        gate_cal=gate_cal,
    )
    preprocessor = DataPreprocessor()

    # ── PHASE 3: WARM UP HISTORICAL DATA ─────────────────────────────
    console.print(f"[cyan]Warming up {CFG['warm_up_candles']} candles for {len(active_pairs)} pairs...[/cyan]")
    for pair in active_pairs:
        try:
            hist = fetcher.fetch(pair, days=30)
            if not hist.empty:
                seed = hist.tail(CFG["warm_up_candles"])
                candle_mgr.seed_history(pair, seed)
                console.print(f"   {pair}: {len(seed)} candles seeded")
            else:
                console.print(f"   [yellow]{pair}: no data returned[/yellow]")
        except Exception as e:
            console.print(f"   [yellow]{pair} warm-up failed: {e}[/yellow]")
    console.print()

    # ── PHASE 3b: HISTORICAL STORE + FORECASTING ────────────────────
    hist_store = HistoricalStore()
    console.print(f"[cyan]Historical candle store: {hist_store._db_path}[/cyan]")

    # Resume gaps from last shutdown
    console.print("[cyan]Resuming historical candles from Coinbase...[/cyan]")
    try:
        resume = HistoricalResume(store=hist_store, coinbase_client=fetcher)
        resume_summary = resume.resume_all(
            pairs=active_pairs,
            granularities=["ONE_HOUR", "FIFTEEN_MINUTE"],
        )
        for pair, grans in resume_summary.items():
            for gran, n in grans.items():
                if isinstance(n, int) and n > 0:
                    console.print(f"   {pair} {gran}: +{n} candles downloaded")
    except Exception as e:
        log.warning(f"Historical resume failed (non-fatal): {e}")

    # Forecast ensemble — load saved models or queue training
    forecast_ensemble = ForecastEnsemble(hist_store)
    console.print("[cyan]Loading forecast models...[/cyan]")

    for pair in active_pairs:
        candles = hist_store.get_candles(pair, "ONE_HOUR", limit=2000)
        if candles:
            forecast_ensemble.ensure_trained(pair, candles)

    # Candle writer — saves live candles to DB
    candle_writer = CandleWriter(store=hist_store, ensemble=forecast_ensemble)
    console.print("[green]Historical store and forecasting ready[/green]")

    # ── PHASE 3c: STRATEGY ENGINE ──────────────────────────────────
    strategy_pipeline = StrategyPipeline(
        db_path=str(ROOT / "data" / "strategy_library.db"),
        use_harvester=True,
        use_llm=False,
    )
    # Provide candle data for backtesting built-in strategies
    candles_by_pair = {}
    for pair in active_pairs[:5]:  # top 5 pairs only (speed)
        c = hist_store.get_candles(pair, "ONE_HOUR", limit=500)
        if c and len(c) >= 100:
            candles_by_pair[pair] = c
    strategy_pipeline.startup(active_pairs, candles_by_pair or None)
    # v12: Retire "Regime Transition Catcher" — 9.1% WR across all sessions
    try:
        all_strats = strategy_pipeline._library.get_all(status="active")
        for s in all_strats:
            if s.name == "Regime Transition Catcher":
                strategy_pipeline._library.set_status(s.id, "retired")
                console.print(f"[yellow]RETIRED strategy '{s.name}' — 9.1% WR (destructive)[/yellow]")
    except Exception as e:
        log.debug(f"Strategy retirement error: {e}")
    console.print(f"[green]Strategy engine: {strategy_pipeline._library.count()} strategies loaded[/green]")

    # ── PHASE 4: WIRE EVENT CHAIN ────────────────────────────────────
    # U1: ResilientFeed — drop-in LiveFeed replacement with gap/heartbeat/trade channels
    feed = ResilientFeed(active_pairs)

    # Wire kill switch to feed (was None during construction)
    kill_switch._feed = feed

    # v7: Intelligent exit manager — monitors positions every 60s (needs feed)
    iem = IntelligentExitManager(
        portfolio, feed, candle_mgr,
        tech_suite_mod, regime_mod, CFG,
        forecast_ensemble=forecast_ensemble,
    )
    console.print("[cyan]Intelligent exit manager: position health monitoring (60s checks)[/cyan]")

    # Tick callback order matters — freshness first:
    # 1. Vol estimator: updates vol before anything uses thresholds
    feed.add_tick_callback(vol_estimator.on_tick)

    # 2. Microstructure: ingest bid/ask for spread gate
    feed.add_tick_callback(
        lambda pair, price, bid, ask, vol, ts: microstructure.ingest_ticker_tick(pair, bid, ask)
    )

    # 3. Market trades → microstructure OFI (via ResilientFeed trade callback)
    feed.add_trade_callback(microstructure.ingest_market_trade)

    # 3b. Correlation matrix: feed prices for rolling cross-pair correlation
    feed.add_tick_callback(
        lambda pair, price, bid, ask, vol, ts: corr_matrix.update(pair, price)
    )

    # 4. Dynamic per-coin candle evaluation — 4 triggers per coin
    candle_mgr.on_evaluate = make_dynamic_signal_callback(
        feed, portfolio, watchlist_mgr, strategies, preprocessor, CFG, brain,
        grid_strategies=grid_strategies, dca_manager=dca_manager,
        candle_mgr=candle_mgr,
        forecast_ensemble=forecast_ensemble, hist_store=hist_store,
        candle_writer=candle_writer,
        strategy_pipeline=strategy_pipeline,
        corr_matrix=corr_matrix, quant_sizer=quant_sizer,
        journal=journal, router=order_router, atr_calc=atr_calc,
        dd_scaler=dd_scaler, gate_cal=gate_cal,
    )
    feed.add_tick_callback(candle_mgr.on_tick)
    console.print(
        "[cyan]Dynamic candle manager: ARMED "
        "(4 triggers: CANDLE_CLOSE, PRICE_BREAKOUT, VOLUME_SPIKE, MOMENTUM_BURST)[/cyan]"
    )

    # 5. Tick-level exit intelligence (trailing stops, momentum exits)
    feed.add_tick_callback(portfolio.on_tick)

    # 6. Tick-level breakout entry detector — now with all 9 upgrade gates
    breakout = BreakoutDetector(
        portfolio, feed, watchlist_mgr, CFG, brain,
        vol_estimator=vol_estimator,
        microstructure=microstructure,
        protection=protection,
        exec_quality=exec_quality,
    )
    feed.add_tick_callback(breakout.on_tick)
    console.print("[cyan]Breakout detector: ARMED (9 upgrades wired)[/cyan]")

    # 7. Grid strategy tick handler — processes grid crossings
    def grid_tick_handler(pair, price, bid, ask, vol, ts):
        if portfolio.halted:
            return
        grid = grid_strategies.get(pair)
        if not grid or not grid.is_active:
            return
        grid.on_tick(price)
        while grid.has_signal():
            sig = grid.consume_signal()
            # Check portfolio limits
            if len(portfolio.open_positions) >= CFG["max_open_positions"]:
                break
            if portfolio.open_positions_for_pair(pair) >= 1:
                break
            direction = 1 if sig.action == "BUY" else -1
            spread_bps = feed.get_spread_bps(pair)
            slippage = (spread_bps / 10000) * 0.5
            fill = sig.price * (1 + slippage * direction)
            sl = fill * (1 - 0.015 * direction) if direction == 1 else fill * (1 + 0.015)
            tp = fill * (1 + 0.012 * direction) if direction == 1 else fill * (1 - 0.012)
            if direction == -1:
                sl = fill * (1 + 0.015)
                tp = fill * (1 - 0.012)
            pos = portfolio.open_position(
                pair=pair, direction=direction, size_gbp=sig.size_gbp,
                entry_price=fill, stop_loss=sl, take_profit=tp,
                strategy="grid", regime="RANGE",
                signal_strength=0.5,
            )
            if pos:
                log.info(
                    f"GRID ENTRY {pos.id} {sig.action} {pair} "
                    f"GBP{sig.size_gbp:.2f} @ ${fill:,.6f} "
                    f"level={sig.level_idx} {sig.reason}"
                )

    feed.add_tick_callback(grid_tick_handler)
    console.print("[cyan]Grid tick handler: ARMED[/cyan]")

    # 8. DCA safety order tick handler
    def dca_tick_handler(pair, price, bid, ask, vol, ts):
        if portfolio.halted:
            return
        action = dca_manager.on_tick(pair, price, base_size=10.0)
        if not action:
            return
        if action.type == "safety_order":
            # Check limits before opening safety order
            if portfolio.cash < action.size_gbp:
                return
            spread_bps = feed.get_spread_bps(pair)
            slippage = (spread_bps / 10000) * 0.5
            fill = action.price * (1 + slippage * action.direction)
            sl = fill * (1 - 0.015) if action.direction == 1 else fill * (1 + 0.015)
            tp_price = dca_manager.get_position(pair).take_profit_price() if dca_manager.get_position(pair) else fill * (1 + 0.015)
            pos = portfolio.open_position(
                pair=pair, direction=action.direction,
                size_gbp=action.size_gbp, entry_price=fill,
                stop_loss=sl, take_profit=tp_price,
                strategy="dca_safety", regime="DCA",
                signal_strength=0.4,
            )
            if pos:
                dca_manager.add_safety_order(pair, fill, action.size_gbp)
                log.info(f"DCA SAFETY {action.reason} size=GBP{action.size_gbp:.2f}")
        elif action.type in ("take_profit", "stop_loss"):
            # DCA TP/SL — close all positions for this pair
            log.info(f"DCA {action.type.upper()} {pair}: {action.reason}")
            dca_manager.remove_position(pair)

    feed.add_tick_callback(dca_tick_handler)
    console.print("[cyan]DCA safety order handler: ARMED (3 orders, 2% steps)[/cyan]")

    # Wire watchlist rotation callbacks
    def on_pair_added(symbol: str, score):
        log.info(f"ROTATION IN: {symbol} (score={score.total_score:.0f})")
        feed.subscribe_pair(symbol)
        candle_mgr.add_pair(symbol)
        try:
            hist = fetcher.fetch(symbol, days=30)
            if not hist.empty:
                candle_mgr.seed_history(symbol, hist.tail(CFG["warm_up_candles"]))
        except Exception as e:
            log.error(f"Warm-up failed for {symbol}: {e}")

    def on_pair_removed(symbol: str, reason: str):
        log.info(f"ROTATION OUT: {symbol} ({reason})")
        for pos in portfolio.open_positions:
            if pos.pair == symbol:
                exit_price = feed.get_price(symbol) or pos.current_price
                portfolio._close(pos.id, exit_price, "PAIR_ROTATED_OUT")
        candle_mgr.remove_pair(symbol)
        feed.unsubscribe_pair(symbol)

    watchlist_mgr.on_pair_added = on_pair_added
    watchlist_mgr.on_pair_removed = on_pair_removed

    # Continuous opportunity scanner (finds new pairs every 15 min)
    scanner = OpportunityScanner(
        pair_universe=PairUniverse(),
        pair_scorer=PairScorer(),
        watchlist_mgr=watchlist_mgr,
        trade_brain=brain,
        scan_interval_min=15,
    )

    # ── PHASE 5: CONNECT WEBSOCKET ───────────────────────────────────
    console.print(f"[cyan]Connecting WebSocket for {len(active_pairs)} pairs...[/cyan]")
    feed.start()
    console.print(f"[bold green]LIVE -- streaming {len(active_pairs)} pairs[/bold green]\n")

    # Confirm first prices
    for pair in active_pairs[:10]:
        p = feed.get_latest(pair)
        if p.get("price"):
            console.print(f"   {pair}: ${p['price']:,.4f}  spread={p['spread_bps']:.1f}bps")

    # Start background rescoring + opportunity scanning + kill switch monitor
    watchlist_mgr.start_background_rescoring()
    scanner.start()
    kill_switch.start()
    # v7: Start IEM and opportunity ranker background threads
    iem.start()
    opp_ranker.start()
    # v13: Start outcome filler — fills future-price outcomes in journal
    outcome_filler = OutcomeFiller(journal, get_price_fn=feed.get_price)
    outcome_filler.start()
    console.print(f"\n[cyan]Background: rescoring 1h | scanner 15min | kill switch 10s | IEM 60s | ranker 2min | journal filler 60s[/cyan]\n")

    # ── PHASE 6: RUN SESSION ─────────────────────────────────────────
    global _session_end
    session_start = datetime.now(timezone.utc)
    session_end = session_start + timedelta(hours=args.hours)
    _session_end = session_end  # v12: accessible by signal callbacks for entry cutoff

    console.print(
        f"[bold green]SESSION STARTED[/bold green]  "
        f"{session_start.strftime('%H:%M UTC')} -> "
        f"{session_end.strftime('%H:%M UTC')}  ({args.hours:.0f}h)\n"
    )

    telegram(
        f"AUTONOMOUS BOT STARTED\n"
        f"Capital: GBP{args.capital:.0f} dummy\n"
        f"Watchlist: {len(active_pairs)} pairs (auto-selected)\n"
        f"Top: {', '.join(active_pairs[:5])}\n"
        f"Duration: {args.hours:.0f}h until {session_end.strftime('%H:%M UTC')}"
    )

    # ── Start dashboard state exporter (writes data/dashboard_state.json) ──
    _start_dashboard_exporter(
        portfolio, feed, watchlist_mgr, session_start,
        breakout, candle_mgr, brain, scanner,
        kill_switch, protection, dca_manager,
        grid_strategies, args,
        iem=iem, opp_ranker=opp_ranker,
        forecast_ensemble=forecast_ensemble, hist_store=hist_store,
        strategy_pipeline=strategy_pipeline,
    )

    is_interactive = sys.stdout.isatty()

    try:
        if is_interactive:
            with Live(
                build_dashboard(portfolio, feed, watchlist_mgr, session_start, breakout, candle_mgr),
                refresh_per_second=0.5,
                console=console,
                screen=True,
            ) as live:
                while datetime.now(timezone.utc) < session_end:
                    live.update(build_dashboard(portfolio, feed, watchlist_mgr, session_start, breakout, candle_mgr))
                    time.sleep(2)
                    if portfolio.halted or kill_switch.is_fired:
                        time.sleep(5)
                        break
        else:
            # Non-interactive: periodic log output
            last_status = time.time()
            while datetime.now(timezone.utc) < session_end:
                time.sleep(5)
                now = time.time()
                if now - last_status >= 60:
                    last_status = now
                    snap = portfolio.snapshot()
                    elapsed = datetime.now(timezone.utc) - session_start
                    mins = int(elapsed.total_seconds() / 60)
                    tick_total = sum(feed.tick_count(p) for p in watchlist_mgr.get_active_pairs())
                    prices = " | ".join(
                        f"{p}=${feed.get_price(p):,.2f}"
                        for p in watchlist_mgr.get_active_pairs()[:5]
                        if feed.get_price(p)
                    )
                    bk = breakout.stats()
                    sc = scanner.stats()
                    bs = brain.summary()
                    ks = kill_switch.stats()
                    rs = feed.resilience_stats()
                    ps = protection.stats()
                    ds = dca_manager.stats()
                    n_grids = sum(1 for g in grid_strategies.values() if g.is_active)
                    grid_cycles = sum(g.stats()["cycles"] for g in grid_strategies.values())
                    ks_label = "FIRED" if ks["fired"] else "OK"
                    if ks.get("paper_mode") and ks.get("paper_events", 0) > 0:
                        ks_label = f"PAUSED({ks['paper_events']})"
                    tt = candle_mgr.get_trigger_totals()
                    log.info(
                        f"STATUS [{mins}min] {prices} | "
                        f"P&L=GBP{snap['day_pnl_gbp']:+.2f} | "
                        f"Open={snap['open_count']} Closed={snap['closed_count']} | "
                        f"Ticks={tick_total} | DD={snap['drawdown_pct']:.1f}% | "
                        f"Triggers={tt['PRICE_BREAKOUT']}bo/"
                        f"{tt['VOLUME_SPIKE']}vol/"
                        f"{tt['MOMENTUM_BURST']}mom/"
                        f"{tt['CANDLE_CLOSE']}close | "
                        f"Breakouts={bk['breakouts_detected']}/{bk['entries_opened']} | "
                        f"Grids={n_grids}active/{grid_cycles}cycles | "
                        f"DCA={ds['safety_orders_triggered']}safety,{ds['tp_closes']}tp | "
                        f"Brain={bs['total_trades']}trades,{bs['win_rate']:.0f}%WR | "
                        f"Scanner={sc['scans_completed']}scans,{sc['pairs_added']}added | "
                        f"Feed={rs['connectivity_score']:.2f} | "
                        f"Protection={ps['total_blocks']}/{ps['total_checks']}blocked | "
                        f"KillSwitch={ks_label}"
                    )
                if portfolio.halted or kill_switch.is_fired:
                    reason = portfolio.halt_reason or (kill_switch.trigger.reason if kill_switch.trigger else "")
                    log.warning(f"HALTED: {reason}")
                    break

    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped by user[/yellow]")

    finally:
        console.print("\n[bold]Closing all positions and generating report...[/bold]")
        portfolio.close_all(feed.get_price, reason="SESSION_END")
        # Stop all background threads
        outcome_filler.stop()
        iem.stop()
        opp_ranker.stop()
        kill_switch.stop()
        scanner.stop()
        watchlist_mgr.stop()
        feed.stop()
        # Save all learning state
        brain.save()
        learner.save_state()
        hist_store.close()
        strategy_pipeline.shutdown()
        console.print("[cyan]Historical store + strategy engine closed[/cyan]")
        ledger.record("session_end", data={
            "total_trades": brain.total_trades,
            "total_pnl": brain.total_pnl,
            "kill_switch_fired": kill_switch.is_fired,
        })
        ledger.close()
        console.print(f"[cyan]Brain saved: {brain.total_trades} trades learned[/cyan]")
        console.print(f"[cyan]Learner state saved | Ledger closed[/cyan]")
        # v10: End session in session store
        try:
            snap = portfolio.snapshot()
            closed = snap.get("closed_trades", [])
            wins = sum(1 for t in closed if t.get("pnl_gbp", 0) > 0)
            wr = (wins / len(closed) * 100) if closed else 0
            session_store.end_session(
                final_value=snap["total_value"],
                total_pnl=snap["day_pnl_gbp"],
                total_trades=len(closed),
                win_rate=wr,
                max_drawdown=snap.get("drawdown_pct", 0),
                verdict="completed",
            )
            # v10: Post-session analysis
            analyzer = SessionAnalyzer(session_store)
            report = analyzer.analyze()
            report_text = analyzer.generate_report_text(report)
            insights_saved = analyzer.save_insights(report)
            console.print(f"[cyan]Analysis: WR={report.win_rate*100:.0f}% "
                          f"trend={report.session_trend} "
                          f"losing_combos={len(report.losing_combos)} "
                          f"insights_saved={insights_saved}[/cyan]")
            # Save analysis report alongside EOD report
            report_path = Path(f"logs/analysis_{datetime.now().strftime('%Y-%m-%d')}.md")
            report_path.write_text(report_text)
            console.print(f"[cyan]Analysis report: {report_path}[/cyan]")
            # v11: Quantitative analytics report
            try:
                qa = QuantAnalytics()
                all_trades = session_store.get_all_trades(limit=2000)
                if all_trades:
                    q_report = qa.full_report(all_trades)
                    q_text = qa.generate_report_text(q_report)
                    q_path = Path(f"logs/quant_report_{datetime.now().strftime('%Y-%m-%d')}.md")
                    q_path.write_text(q_text)
                    console.print(f"[cyan]Quant report: sharpe={q_report.risk_metrics.get('sharpe_ratio', 0):.2f} "
                                  f"sortino={q_report.risk_metrics.get('sortino_ratio', 0):.2f} "
                                  f"max_win_streak={q_report.streak_analysis.max_win_streak} "
                                  f"path={q_path}[/cyan]")
            except Exception as qe:
                log.debug(f"Quant analytics error: {qe}")
            # v13: Journal analysis report
            try:
                j_report = journal.generate_report()
                filler_stats = outcome_filler.stats()
                console.print(
                    f"[cyan]Journal: {j_report['total_entries']} entries "
                    f"(taken={j_report['taken']}, rejected={j_report['rejected']}, "
                    f"take_rate={j_report['take_rate']*100:.0f}%) | "
                    f"outcomes filled={filler_stats['filled']}[/cyan]"
                )
                # Log over-filtering gates
                for gate in j_report.get("gate_effectiveness", []):
                    if gate["verdict"] == "OVER_FILTERING":
                        console.print(
                            f"[yellow]OVER-FILTERING: {gate['gate']} "
                            f"({gate['rejected_count']} blocked, "
                            f"avg_1h={gate['rejected_avg_1h']:.4f} vs "
                            f"taken_avg={gate['taken_avg_1h']:.4f})[/yellow]"
                        )
            except Exception as je:
                log.debug(f"Journal report error: {je}")
            # v14: Strategy scorecard report
            try:
                sc_report = scorecard.generate_report()
                sc_weights = scorecard.get_weights()
                sc_path = Path(f"logs/strategy_scorecard_{datetime.now().strftime('%Y-%m-%d')}.md")
                sc_path.write_text(sc_report)
                console.print(f"[cyan]Scorecard: {scorecard.trade_count()} trades tracked, "
                              f"{len(sc_weights)} strategies scored[/cyan]")
                # Log top/bottom strategies
                all_m = scorecard.get_all_metrics()
                for m in all_m[:3]:
                    w = sc_weights.get(m.strategy, 1.0)
                    console.print(
                        f"[cyan]  {m.strategy}: score={m.composite_score:.1f} "
                        f"weight={w:.2f}x WR={m.win_rate*100:.0f}% "
                        f"PnL=GBP{m.total_pnl:+.2f}[/cyan]"
                    )
                scorecard.close()
            except Exception as se:
                log.debug(f"Scorecard report error: {se}")
            # v14: Smart order router report
            try:
                r_stats = order_router.stats()
                r_report = order_router.generate_report()
                r_path = Path(f"logs/order_router_{datetime.now().strftime('%Y-%m-%d')}.md")
                r_path.write_text(r_report)
                console.print(
                    f"[cyan]Router: {r_stats['plans_total']} plans, "
                    f"{r_stats['plans_approved']} approved ({r_stats['approval_rate']*100:.0f}%), "
                    f"{r_stats['plans_rejected_spread']} spread-rejected, "
                    f"{r_stats['plans_rejected_cost']} cost-rejected, "
                    f"fee savings=GBP{r_stats['total_fee_savings_gbp']:.2f}[/cyan]"
                )
            except Exception as re:
                log.debug(f"Router report error: {re}")
            # v14: Drawdown scaler summary
            try:
                dd_summary = dd_scaler.summary()
                console.print(
                    f"[cyan]Drawdown scaler: tier={dd_summary['tier']} "
                    f"peak={dd_summary['peak_tier']} "
                    f"recovery={'YES' if dd_summary['in_recovery'] else 'NO'} "
                    f"({dd_summary['recovery_wins']}/{dd_summary['recovery_target']} wins)[/cyan]"
                )
            except Exception as de:
                log.debug(f"Drawdown scaler report error: {de}")
            # v14: Gate calibration report
            try:
                cal_results = gate_cal.calibrate()
                if cal_results:
                    for cr in cal_results:
                        console.print(
                            f"[cyan]  Gate {cr.gate_name}: {cr.adjustment_direction} "
                            f"({cr.current_threshold}→{cr.suggested_threshold}) "
                            f"pass_WR={cr.pass_win_rate:.0%} "
                            f"reject_WW={cr.reject_would_win_rate:.0%} "
                            f"[{cr.confidence}][/cyan]"
                        )
                cal_report = gate_cal.generate_report()
                cal_path = Path(f"logs/gate_calibration_{datetime.now().strftime('%Y-%m-%d')}.md")
                cal_path.write_text(cal_report)
                gate_cal.close()
            except Exception as ge:
                log.debug(f"Gate calibrator report error: {ge}")
            # Mark insights as applied
            cross_learner.mark_insights_applied()
            session_store.close()
            journal.close()
            console.print(f"[cyan]Session store + journal closed: {len(closed)} trades recorded[/cyan]")
        except Exception as e:
            log.warning(f"Session store close error: {e}")
        generate_eod_report(portfolio, feed, watchlist_mgr, session_start, gbp_usd)


if __name__ == "__main__":
    date_str = datetime.now().strftime("%Y-%m-%d")
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s %(message)s",
        handlers=[
            logging.FileHandler(f"logs/auto_{date_str}.log"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    main()
