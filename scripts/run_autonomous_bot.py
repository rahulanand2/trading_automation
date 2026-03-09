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
    "watchlist_size":     20,
    "signal_tf_min":      60,       # 1-hour candles — matches seeded historical data
    "warm_up_candles":    500,
    "max_portfolio_risk": 0.80,     # Max 80% deployed
    "stop_loss_pct":      float(os.getenv("STOP_LOSS_PERCENT", "0.030")),   # 3% SL — matches backtested settings
    "take_profit_pct":    float(os.getenv("TAKE_PROFIT_PERCENT", "0.090")),  # 9% TP — 1:3 R:R
    "daily_loss_limit":   20.0,
    "max_drawdown_pct":   0.10,
    "max_open_positions": 8,
    "rescore_interval_h": 4,
    "sl_timeout_s":       10,        # 10s wick protection before SL closes
}


# ── Helpers ───────────────────────────────────────────────────────────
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


# ── Signal callback factory ───────────────────────────────────────────
def make_signal_callback(feed, portfolio, watchlist_mgr,
                         strategies, preprocessor, cfg, brain=None,
                         grid_strategies=None, dca_manager=None):
    """Returns on_candle_close callback. Dynamically selects strategy per pair.

    Regime routing (3Commas model):
      BULL_TREND / BEAR_TREND / TRANSITIONING → tiered_signal (with multi_strategy fallback)
      LOW_VOL_RANGE / HIGH_VOL_CHOP → grid (handled by tick callback, skip candle signal)
    """

    def on_candle_close(pair: str, candle: dict, history):
        if portfolio.halted:
            return
        if len(history) < 50:
            return

        pair_score = watchlist_mgr.get_score(pair)
        if not pair_score:
            return

        # Brain says skip this pair
        if brain and brain.should_skip_pair(pair):
            return

        if len(portfolio.open_positions) >= cfg["max_open_positions"]:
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

            # Detect regime
            regime = pair_score.market_regime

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
                return

            # Skip if pair score too low (lowered from 40 to 30)
            if pair_score.total_score < 30.0:
                log.debug(f"Skipping {pair} — score too low ({pair_score.total_score:.0f})")
                return

            live_price = feed.get_price(pair)
            if not live_price:
                return

            # ── Position sizing (tiered) ──────────────────────────────
            # STRONG signals (strength > 0.5): full size
            # MODERATE signals (strength 0.3-0.5): half size
            brain_mult = brain.get_sizing_multiplier(pair) if brain else 1.0
            max_pct = pair_score.max_position_pct * brain_mult
            score_mult = min(1.0, pair_score.total_score / 70.0)
            tier_mult = 1.0 if strength >= 0.5 else 0.5  # Half size for moderate
            size_gbp = min(
                portfolio.starting * max_pct * score_mult * tier_mult,
                portfolio.cash * 0.35,
                60.0,
            )
            size_gbp = max(size_gbp, 5.0)

            spread_bps = feed.get_spread_bps(pair)
            slippage_pct = (spread_bps / 10000) * 0.5
            fill_price = live_price * (1 + slippage_pct * direction)

            if direction == 1:
                sl_price = fill_price * (1 - cfg["stop_loss_pct"])
                tp_price = fill_price * (1 + cfg["take_profit_pct"])
            else:
                sl_price = fill_price * (1 + cfg["stop_loss_pct"])
                tp_price = fill_price * (1 - cfg["take_profit_pct"])

            quote_ccy = getattr(pair_score, "quote_currency", "USD")
            tp_targets = make_tp_targets(cfg["take_profit_pct"])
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
                side = "BUY" if direction == 1 else "SELL"
                tier = "STRONG" if strength >= 0.5 else "MODERATE"
                log.info(
                    f"OPENED {pos.id} {side} {pair} "
                    f"GBP{size_gbp:.2f} @ ${fill_price:,.4f} "
                    f"SL=${sl_price:,.4f} TP=${tp_price:,.4f} "
                    f"score={pair_score.total_score:.0f} "
                    f"strategy={strategy_name} tier={tier}"
                )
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
    TriggerType.CANDLE_CLOSE:    0.5,   # STRONG only — MODERATE had 10% WR
    TriggerType.PRICE_BREAKOUT:  0.5,   # STRONG only
    TriggerType.VOLUME_SPIKE:    0.5,   # STRONG only
    TriggerType.MOMENTUM_BURST:  0.5,   # STRONG only
}

INTRA_CANDLE_SIZE_MULT = 0.75  # 75% of normal size for mid-candle triggers


def make_dynamic_signal_callback(feed, portfolio, watchlist_mgr,
                                 strategies, preprocessor, cfg, brain=None,
                                 grid_strategies=None, dca_manager=None):
    """Returns on_evaluate callback for DynamicCandleManager.

    Same logic as make_signal_callback but with trigger-type awareness:
      CANDLE_CLOSE     → accept MODERATE or STRONG
      PRICE_BREAKOUT   → accept STRONG only
      VOLUME_SPIKE     → accept MODERATE or STRONG
      MOMENTUM_BURST   → accept STRONG only

    Intra-candle triggers use 75% of normal sizing.
    """

    def on_evaluate(pair: str, candle: dict, trigger_type: TriggerType,
                    history):
        if portfolio.halted:
            return
        if len(history) < 50:
            return

        pair_score = watchlist_mgr.get_score(pair)
        if not pair_score:
            return

        if brain and brain.should_skip_pair(pair):
            return

        if len(portfolio.open_positions) >= cfg["max_open_positions"]:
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
                return

            # ── Trigger-type tier gate ─────────────────────────────────
            min_strength = TRIGGER_MIN_STRENGTH.get(trigger_type, 0.3)
            if strength < min_strength:
                tier_label = "STRONG" if min_strength >= 0.5 else "MODERATE"
                log.info(
                    f"EVAL {pair} trigger={trigger_type.value} "
                    f"strength={strength:.2f} < {min_strength:.2f} "
                    f"(needs {tier_label}) -> SKIP"
                )
                return

            if pair_score.total_score < 30.0:
                log.debug(f"Skipping {pair} — score too low ({pair_score.total_score:.0f})")
                return

            live_price = feed.get_price(pair)
            if not live_price:
                return

            # ── Position sizing (trigger-aware) ────────────────────────
            brain_mult = brain.get_sizing_multiplier(pair) if brain else 1.0
            max_pct = pair_score.max_position_pct * brain_mult
            score_mult = min(1.0, pair_score.total_score / 70.0)
            tier_mult = 1.0 if strength >= 0.5 else 0.5
            intra_mult = (1.0 if trigger_type == TriggerType.CANDLE_CLOSE
                          else INTRA_CANDLE_SIZE_MULT)
            size_gbp = min(
                portfolio.starting * max_pct * score_mult * tier_mult * intra_mult,
                portfolio.cash * 0.35,
                60.0,
            )
            size_gbp = max(size_gbp, 5.0)

            spread_bps = feed.get_spread_bps(pair)
            slippage_pct = (spread_bps / 10000) * 0.5
            fill_price = live_price * (1 + slippage_pct * direction)

            if direction == 1:
                sl_price = fill_price * (1 - cfg["stop_loss_pct"])
                tp_price = fill_price * (1 + cfg["take_profit_pct"])
            else:
                sl_price = fill_price * (1 + cfg["stop_loss_pct"])
                tp_price = fill_price * (1 - cfg["take_profit_pct"])

            quote_ccy = getattr(pair_score, "quote_currency", "USD")
            tp_targets = make_tp_targets(cfg["take_profit_pct"])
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
                side = "BUY" if direction == 1 else "SELL"
                tier = "STRONG" if strength >= 0.5 else "MODERATE"
                log.info(
                    f"OPENED {pos.id} {side} {pair} "
                    f"GBP{size_gbp:.2f} @ ${fill_price:,.4f} "
                    f"SL=${sl_price:,.4f} TP=${tp_price:,.4f} "
                    f"score={pair_score.total_score:.0f} "
                    f"strategy={strategy_name} tier={tier} "
                    f"trigger={trigger_type.value}"
                )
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
                         ledger=None, learner=None):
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
        max_safety_orders=3,
        safety_order_pct=0.02,      # 2% adverse move → safety order
        safety_order_scale=1.5,     # Each safety 1.5× bigger
        take_profit_pct=0.015,      # 1.5% above avg entry to close
    )
    console.print("[cyan]DCA manager: 3 safety orders, 2% steps, 1.5x scaling[/cyan]")
    console.print("[cyan]Grid strategy: auto-init for range-bound pairs[/cyan]")

    # Wire trade closed callback with all new modules
    portfolio.on_trade_closed = make_trade_closed_cb(
        watchlist_mgr, brain, protection=protection,
        ledger=ledger, learner=learner
    )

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

    # ── PHASE 4: WIRE EVENT CHAIN ────────────────────────────────────
    # U1: ResilientFeed — drop-in LiveFeed replacement with gap/heartbeat/trade channels
    feed = ResilientFeed(active_pairs)

    # Wire kill switch to feed (was None during construction)
    kill_switch._feed = feed

    # Tick callback order matters — freshness first:
    # 1. Vol estimator: updates vol before anything uses thresholds
    feed.add_tick_callback(vol_estimator.on_tick)

    # 2. Microstructure: ingest bid/ask for spread gate
    feed.add_tick_callback(
        lambda pair, price, bid, ask, vol, ts: microstructure.ingest_ticker_tick(pair, bid, ask)
    )

    # 3. Market trades → microstructure OFI (via ResilientFeed trade callback)
    feed.add_trade_callback(microstructure.ingest_market_trade)

    # 4. Dynamic per-coin candle evaluation — 4 triggers per coin
    candle_mgr.on_evaluate = make_dynamic_signal_callback(
        feed, portfolio, watchlist_mgr, strategies, preprocessor, CFG, brain,
        grid_strategies=grid_strategies, dca_manager=dca_manager,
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
            if len(portfolio.open_positions) >= cfg["max_open_positions"]:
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
    console.print(f"\n[cyan]Background rescoring: every 1h | Opportunity scanner: every 15min | Kill switch: every 10s[/cyan]\n")

    # ── PHASE 6: RUN SESSION ─────────────────────────────────────────
    session_start = datetime.now(timezone.utc)
    session_end = session_start + timedelta(hours=args.hours)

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
        kill_switch.stop()
        scanner.stop()
        watchlist_mgr.stop()
        feed.stop()
        # Save all learning state
        brain.save()
        learner.save_state()
        ledger.record("session_end", data={
            "total_trades": brain.total_trades,
            "total_pnl": brain.total_pnl,
            "kill_switch_fired": kill_switch.is_fired,
        })
        ledger.close()
        console.print(f"[cyan]Brain saved: {brain.total_trades} trades learned[/cyan]")
        console.print(f"[cyan]Learner state saved | Ledger closed[/cyan]")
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
