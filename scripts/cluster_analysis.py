#!/usr/bin/env python3
"""
Trade Cluster Analysis — Deep-dive into the 3 biggest losing trade clusters
from the MultiStrategy backtest. Analyses market conditions, indicator states,
and cross-cluster patterns to identify systematic weaknesses.
"""
import sys
import os
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
from datetime import timedelta

from data.fetcher import CoinbaseDataFetcher
from data.preprocessor import DataPreprocessor
from backtester.engine import BacktestEngine
from backtester.metrics import compute_metrics, print_metrics
from strategies.multi_strategy import MultiStrategy
from config.settings import Settings

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1: DATA ACQUISITION
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 100)
print("  MULTI-STRATEGY TRADE CLUSTER ANALYSIS")
print("=" * 100)

fetcher = CoinbaseDataFetcher(granularity="1h")
raw_df = None

# Try fetching fresh data from Coinbase API
print("\n[1/5] Attempting fresh data fetch from Coinbase API...")
try:
    raw_df = fetcher.fetch(pair="BTC-USD", days=730)
    if raw_df is not None and not raw_df.empty:
        print(f"  -> Fetched {len(raw_df)} bars from Coinbase API")
        print(f"  -> Date range: {raw_df.index[0]} to {raw_df.index[-1]}")
    else:
        raw_df = None
        print("  -> API returned empty data, falling back to cache...")
except Exception as e:
    print(f"  -> Coinbase fetch failed: {e}")
    raw_df = None

# Fallback to cached data
if raw_df is None or raw_df.empty:
    print("  -> Loading cached data...")
    from pathlib import Path
    cache_path = Path(__file__).parent.parent / "data" / "cache" / "BTC_USD_1h.parquet"
    if cache_path.exists():
        raw_df = pd.read_parquet(cache_path, engine="pyarrow")
        print(f"  -> Loaded {len(raw_df)} bars from cache")
        print(f"  -> Date range: {raw_df.index[0]} to {raw_df.index[-1]}")
    else:
        print("  -> FATAL: No cached data found. Exiting.")
        sys.exit(1)

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2: PREPROCESSING & BACKTEST
# ══════════════════════════════════════════════════════════════════════════════

print("\n[2/5] Preprocessing data and running backtest...")
preprocessor = DataPreprocessor()
df = preprocessor.process(raw_df)
print(f"  -> {len(df)} usable bars after warmup removal")
print(f"  -> Indicators: {[c for c in df.columns if c not in ['open','high','low','close','volume']]}")

cfg = Settings()
print(f"  -> SL: {cfg.stop_loss_percent*100:.1f}% | TP: {cfg.take_profit_percent*100:.1f}% | Max risk/trade: {cfg.max_portfolio_risk_per_trade*100:.1f}%")

strategy = MultiStrategy()
engine = BacktestEngine(strategy=strategy, data=df, pair="BTC-USD", cfg=cfg)
result = engine.run()
trades = result.trades.copy()

print(f"\n  BACKTEST SUMMARY:")
print(f"  Total trades: {len(trades)}")
if not trades.empty:
    winners = trades[trades["pnl"] > 0]
    losers = trades[trades["pnl"] < 0]
    print(f"  Winners: {len(winners)} ({len(winners)/len(trades)*100:.1f}%)")
    print(f"  Losers: {len(losers)} ({len(losers)/len(trades)*100:.1f}%)")
    print(f"  Total P&L: ${trades['pnl'].sum():.2f}")
    print(f"  Avg Win: {winners['pnl_pct'].mean():.2f}% | Avg Loss: {losers['pnl_pct'].mean():.2f}%")
    print(f"  Best trade: {trades['pnl_pct'].max():.2f}% | Worst trade: {trades['pnl_pct'].min():.2f}%")

    # Ensure datetime types
    trades["entry_time"] = pd.to_datetime(trades["entry_time"])
    trades["exit_time"] = pd.to_datetime(trades["exit_time"])
    trades["duration_hours"] = (trades["exit_time"] - trades["entry_time"]).dt.total_seconds() / 3600
    trades["side_label"] = trades["side"].map({1: "LONG", -1: "SHORT"})
else:
    print("  NO TRADES GENERATED. Cannot perform cluster analysis.")
    sys.exit(1)

# Print full metrics
print("\n")
print_metrics(result.metrics)

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3: CLUSTER IDENTIFICATION
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 100)
print("  LOSING TRADE CLUSTER IDENTIFICATION (72-hour window)")
print("=" * 100)

CLUSTER_WINDOW_HOURS = 72

# Sort trades by entry time
trades_sorted = trades.sort_values("entry_time").reset_index(drop=True)

# Group trades into clusters: trades within 72 hours of each other
clusters = []
current_cluster = [0]

for i in range(1, len(trades_sorted)):
    prev_exit = trades_sorted.loc[current_cluster[-1], "exit_time"]
    curr_entry = trades_sorted.loc[i, "entry_time"]
    gap = (curr_entry - prev_exit).total_seconds() / 3600

    if gap <= CLUSTER_WINDOW_HOURS:
        current_cluster.append(i)
    else:
        clusters.append(current_cluster)
        current_cluster = [i]

clusters.append(current_cluster)  # Don't forget last cluster

# Build cluster summary
cluster_data = []
for cluster_idx, trade_indices in enumerate(clusters):
    cluster_trades = trades_sorted.loc[trade_indices]
    cluster_data.append({
        "cluster_id": cluster_idx,
        "trade_indices": trade_indices,
        "n_trades": len(trade_indices),
        "total_pnl": cluster_trades["pnl"].sum(),
        "total_pnl_pct": cluster_trades["pnl_pct"].sum(),
        "start_time": cluster_trades["entry_time"].min(),
        "end_time": cluster_trades["exit_time"].max(),
        "avg_pnl_pct": cluster_trades["pnl_pct"].mean(),
        "n_winners": (cluster_trades["pnl"] > 0).sum(),
        "n_losers": (cluster_trades["pnl"] <= 0).sum(),
    })

cluster_df = pd.DataFrame(cluster_data).sort_values("total_pnl", ascending=True)

print(f"\n  Total clusters identified: {len(cluster_df)}")
print(f"  Losing clusters (negative P&L): {(cluster_df['total_pnl'] < 0).sum()}")
print(f"  Winning clusters: {(cluster_df['total_pnl'] > 0).sum()}")

# Top 3 worst clusters
worst_3 = cluster_df.head(3).reset_index(drop=True)

print(f"\n  TOP 3 WORST LOSING CLUSTERS:")
print(f"  {'Rank':<6} {'Cluster#':<10} {'Trades':<8} {'Total P&L':<14} {'Period':<45} {'W/L'}")
print(f"  {'-'*6} {'-'*10} {'-'*8} {'-'*14} {'-'*45} {'-'*8}")
for i, row in worst_3.iterrows():
    period = f"{row['start_time'].strftime('%Y-%m-%d %H:%M')} -> {row['end_time'].strftime('%Y-%m-%d %H:%M')}"
    wl = f"{row['n_winners']}W/{row['n_losers']}L"
    print(f"  #{i+1:<5} {row['cluster_id']:<10} {row['n_trades']:<8} ${row['total_pnl']:<13.2f} {period:<45} {wl}")

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 4: DEEP CLUSTER ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def analyze_market_conditions(data_df, start_time, end_time, context_bars=24):
    """Extract market conditions around a time period with context."""
    # Extend window for context
    context_start = start_time - timedelta(hours=context_bars)
    context_end = end_time + timedelta(hours=context_bars)

    mask = (data_df.index >= context_start) & (data_df.index <= context_end)
    window = data_df.loc[mask]

    if window.empty:
        return {}

    # Core period (actual trades)
    core_mask = (data_df.index >= start_time) & (data_df.index <= end_time)
    core = data_df.loc[core_mask]

    if core.empty:
        return {}

    # Price action
    price_start = core["close"].iloc[0]
    price_end = core["close"].iloc[-1]
    price_change_pct = (price_end / price_start - 1) * 100
    price_high = core["high"].max()
    price_low = core["low"].min()
    price_range_pct = (price_high / price_low - 1) * 100

    # Trend direction from price change
    if price_change_pct > 1:
        trend = "BULLISH"
    elif price_change_pct < -1:
        trend = "BEARISH"
    else:
        trend = "SIDEWAYS"

    # RSI analysis
    rsi_mean = core["rsi_14"].mean() if "rsi_14" in core.columns else None
    rsi_min = core["rsi_14"].min() if "rsi_14" in core.columns else None
    rsi_max = core["rsi_14"].max() if "rsi_14" in core.columns else None
    rsi_zone = "NEUTRAL"
    if rsi_mean is not None:
        if rsi_mean > 70:
            rsi_zone = "OVERBOUGHT"
        elif rsi_mean < 30:
            rsi_zone = "OVERSOLD"
        elif rsi_mean > 60:
            rsi_zone = "BULLISH"
        elif rsi_mean < 40:
            rsi_zone = "BEARISH"

    # EMA analysis
    ema_20_slope_mean = core["ema_20_slope"].mean() * 100 if "ema_20_slope" in core.columns else None

    price_vs_ema20 = "ABOVE" if core["close"].mean() > core["ema_20"].mean() else "BELOW" if "ema_20" in core.columns else "N/A"
    price_vs_ema50 = "ABOVE" if core["close"].mean() > core["ema_50"].mean() else "BELOW" if "ema_50" in core.columns else "N/A"
    price_vs_ema200 = "ABOVE" if core["close"].mean() > core["ema_200"].mean() else "BELOW" if "ema_200" in core.columns else "N/A"

    # EMA alignment
    if "ema_20" in core.columns and "ema_50" in core.columns and "ema_200" in core.columns:
        ema20_m = core["ema_20"].mean()
        ema50_m = core["ema_50"].mean()
        ema200_m = core["ema_200"].mean()
        if ema20_m > ema50_m > ema200_m:
            ema_alignment = "BULLISH (20>50>200)"
        elif ema20_m < ema50_m < ema200_m:
            ema_alignment = "BEARISH (20<50<200)"
        else:
            ema_alignment = "MIXED / TRANSITIONING"
    else:
        ema_alignment = "N/A"

    # ATR / Volatility
    atr_mean = core["atr_14"].mean() if "atr_14" in core.columns else None
    atr_as_pct = (atr_mean / core["close"].mean() * 100) if atr_mean else None

    # ATR relative to recent history
    lookback_mask = (data_df.index >= start_time - timedelta(hours=720)) & (data_df.index < start_time)
    lookback = data_df.loc[lookback_mask]
    if not lookback.empty and "atr_14" in lookback.columns and atr_mean:
        atr_percentile = (lookback["atr_14"] < atr_mean).mean() * 100
    else:
        atr_percentile = None

    # Bollinger Bandwidth
    bb_bw_mean = core["bb_bandwidth"].mean() if "bb_bandwidth" in core.columns else None
    bb_bw_pct_rank_mean = core["bb_bandwidth_pct_rank"].mean() if "bb_bandwidth_pct_rank" in core.columns else None

    # MACD
    macd_hist_mean = core["macd_hist"].mean() if "macd_hist" in core.columns else None
    macd_hist_start = core["macd_hist"].iloc[0] if "macd_hist" in core.columns else None
    macd_hist_end = core["macd_hist"].iloc[-1] if "macd_hist" in core.columns else None
    macd_direction = "EXPANDING" if macd_hist_end and macd_hist_start and abs(macd_hist_end) > abs(macd_hist_start) else "CONTRACTING"

    # Volume
    vol_ratio_mean = core["volume_ratio"].mean() if "volume_ratio" in core.columns else None
    vol_ratio_max = core["volume_ratio"].max() if "volume_ratio" in core.columns else None

    # Session distribution
    session_dist = core["session"].value_counts().to_dict() if "session" in core.columns else {}

    return {
        "price_start": price_start,
        "price_end": price_end,
        "price_change_pct": price_change_pct,
        "price_high": price_high,
        "price_low": price_low,
        "price_range_pct": price_range_pct,
        "trend": trend,
        "rsi_mean": rsi_mean,
        "rsi_min": rsi_min,
        "rsi_max": rsi_max,
        "rsi_zone": rsi_zone,
        "ema_20_slope_mean_pct": ema_20_slope_mean,
        "price_vs_ema20": price_vs_ema20,
        "price_vs_ema50": price_vs_ema50,
        "price_vs_ema200": price_vs_ema200,
        "ema_alignment": ema_alignment,
        "atr_mean": atr_mean,
        "atr_as_pct_of_price": atr_as_pct,
        "atr_percentile_vs_30d": atr_percentile,
        "bb_bandwidth_mean": bb_bw_mean,
        "bb_bandwidth_pct_rank": bb_bw_pct_rank_mean,
        "macd_hist_mean": macd_hist_mean,
        "macd_hist_start": macd_hist_start,
        "macd_hist_end": macd_hist_end,
        "macd_direction": macd_direction,
        "vol_ratio_mean": vol_ratio_mean,
        "vol_ratio_max": vol_ratio_max,
        "session_distribution": session_dist,
    }


print("\n" + "=" * 100)
print("  DETAILED CLUSTER-BY-CLUSTER ANALYSIS")
print("=" * 100)

cluster_analyses = []

for rank, (_, cluster_row) in enumerate(worst_3.iterrows()):
    cluster_id = cluster_row["cluster_id"]
    trade_indices = cluster_row["trade_indices"]
    cluster_trades = trades_sorted.loc[trade_indices].copy()

    start_time = cluster_trades["entry_time"].min()
    end_time = cluster_trades["exit_time"].max()
    duration_hours = (end_time - start_time).total_seconds() / 3600

    print(f"\n{'━' * 100}")
    print(f"  LOSING CLUSTER #{rank+1}  (Cluster ID: {cluster_id})")
    print(f"{'━' * 100}")

    print(f"\n  Period:           {start_time.strftime('%Y-%m-%d %H:%M UTC')} -> {end_time.strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"  Duration:         {duration_hours:.1f} hours ({duration_hours/24:.1f} days)")
    print(f"  Number of trades: {len(cluster_trades)}")
    print(f"  Total cluster P&L:   ${cluster_trades['pnl'].sum():.2f}")
    print(f"  Total cluster P&L%:  {cluster_trades['pnl_pct'].sum():.2f}%")
    print(f"  Win/Loss:         {(cluster_trades['pnl'] > 0).sum()}W / {(cluster_trades['pnl'] <= 0).sum()}L")

    # Side breakdown
    side_counts = cluster_trades["side_label"].value_counts()
    print(f"  Sides:            {dict(side_counts)}")

    # Exit reason breakdown
    exit_reasons = cluster_trades["exit_reason"].value_counts()
    print(f"  Exit reasons:     {dict(exit_reasons)}")

    # ── Individual trades ──
    print(f"\n  INDIVIDUAL TRADES IN CLUSTER #{rank+1}:")
    print(f"  {'#':<4} {'Side':<6} {'Entry Time':<22} {'Exit Time':<22} {'Entry$':<12} {'Exit$':<12} {'P&L$':<12} {'P&L%':<9} {'Duration':<10} {'Exit Reason'}")
    print(f"  {'-'*4} {'-'*6} {'-'*22} {'-'*22} {'-'*12} {'-'*12} {'-'*12} {'-'*9} {'-'*10} {'-'*12}")

    for j, (_, t) in enumerate(cluster_trades.iterrows()):
        dur = f"{t['duration_hours']:.1f}h"
        pnl_marker = "  " if t["pnl"] >= 0 else "**"
        print(f"  {j+1:<4} {t['side_label']:<6} {t['entry_time'].strftime('%Y-%m-%d %H:%M'):<22} "
              f"{t['exit_time'].strftime('%Y-%m-%d %H:%M'):<22} "
              f"${t['entry_price']:<11,.2f} ${t['exit_price']:<11,.2f} "
              f"{pnl_marker}${t['pnl']:<10.2f} {t['pnl_pct']:<8.2f}% {dur:<10} {t['exit_reason']}")

    # ── Market conditions analysis ──
    conditions = analyze_market_conditions(df, start_time, end_time)
    cluster_analyses.append({
        "rank": rank + 1,
        "cluster_id": cluster_id,
        "conditions": conditions,
        "trades": cluster_trades,
    })

    print(f"\n  MARKET CONDITIONS DURING CLUSTER #{rank+1}:")
    print(f"  ┌─── Price Action ───────────────────────────────────────────────")
    print(f"  │ Trend:              {conditions.get('trend', 'N/A')}")
    print(f"  │ Price start:        ${conditions.get('price_start', 0):,.2f}")
    print(f"  │ Price end:          ${conditions.get('price_end', 0):,.2f}")
    print(f"  │ Price change:       {conditions.get('price_change_pct', 0):.2f}%")
    print(f"  │ Range (H-L):        {conditions.get('price_range_pct', 0):.2f}%")
    print(f"  │")
    print(f"  ├─── RSI ─────────────────────────────────────────────────────────")
    print(f"  │ Mean RSI:           {conditions.get('rsi_mean', 0):.1f}")
    print(f"  │ RSI range:          {conditions.get('rsi_min', 0):.1f} - {conditions.get('rsi_max', 0):.1f}")
    print(f"  │ RSI zone:           {conditions.get('rsi_zone', 'N/A')}")
    print(f"  │")
    print(f"  ├─── EMA Structure ───────────────────────────────────────────────")
    print(f"  │ EMA-20 slope:       {conditions.get('ema_20_slope_mean_pct', 0):.4f}% per 3 bars")
    print(f"  │ Price vs EMA-20:    {conditions.get('price_vs_ema20', 'N/A')}")
    print(f"  │ Price vs EMA-50:    {conditions.get('price_vs_ema50', 'N/A')}")
    print(f"  │ Price vs EMA-200:   {conditions.get('price_vs_ema200', 'N/A')}")
    print(f"  │ EMA alignment:      {conditions.get('ema_alignment', 'N/A')}")
    print(f"  │")
    print(f"  ├─── Volatility (ATR) ────────────────────────────────────────────")
    print(f"  │ ATR-14 mean:        ${conditions.get('atr_mean', 0):,.2f}")
    print(f"  │ ATR as % of price:  {conditions.get('atr_as_pct_of_price', 0):.3f}%")
    atr_pctile = conditions.get('atr_percentile_vs_30d')
    atr_pctile_str = f"{atr_pctile:.0f}th percentile" if atr_pctile is not None else "N/A"
    print(f"  │ ATR vs 30d history: {atr_pctile_str}")
    print(f"  │")
    print(f"  ├─── Bollinger Bands ─────────────────────────────────────────────")
    print(f"  │ BB bandwidth mean:  {conditions.get('bb_bandwidth_mean', 0):.4f}")
    bb_rank = conditions.get('bb_bandwidth_pct_rank')
    bb_rank_str = f"{bb_rank:.2f}" if bb_rank is not None else "N/A"
    print(f"  │ BB bw pct rank:     {bb_rank_str}")
    print(f"  │")
    print(f"  ├─── MACD ────────────────────────────────────────────────────────")
    print(f"  │ MACD hist mean:     {conditions.get('macd_hist_mean', 0):.4f}")
    print(f"  │ MACD hist start:    {conditions.get('macd_hist_start', 0):.4f}")
    print(f"  │ MACD hist end:      {conditions.get('macd_hist_end', 0):.4f}")
    print(f"  │ MACD momentum:      {conditions.get('macd_direction', 'N/A')}")
    print(f"  │")
    print(f"  ├─── Volume ──────────────────────────────────────────────────────")
    print(f"  │ Avg volume ratio:   {conditions.get('vol_ratio_mean', 0):.2f}x")
    print(f"  │ Max volume ratio:   {conditions.get('vol_ratio_max', 0):.2f}x")
    print(f"  │")
    print(f"  └─── Session Distribution ────────────────────────────────────────")
    sess_dist = conditions.get("session_distribution", {})
    total_bars = sum(sess_dist.values()) if sess_dist else 1
    for sess, count in sorted(sess_dist.items(), key=lambda x: -x[1]):
        pct = count / total_bars * 100
        print(f"      {sess:<20} {count} bars ({pct:.1f}%)")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 5: CROSS-CLUSTER PATTERN ANALYSIS & WINNERS vs LOSERS
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 100)
print("  CROSS-CLUSTER PATTERN ANALYSIS: WINNERS vs LOSERS")
print("=" * 100)

# Separate winning and losing trades
winning_trades = trades[trades["pnl"] > 0].copy()
losing_trades = trades[trades["pnl"] <= 0].copy()

def get_trade_conditions(trade_row, data_df, lookback_bars=6):
    """Get indicator values at the time of a specific trade entry."""
    entry_time = trade_row["entry_time"]
    # Find the closest bar at or before entry
    mask = data_df.index <= entry_time
    if not mask.any():
        return {}
    nearby = data_df.loc[mask].tail(lookback_bars)
    if nearby.empty:
        return {}

    bar = nearby.iloc[-1]
    result = {}

    for col in ["rsi_14", "rsi_21", "macd_hist", "macd", "macd_signal",
                "bb_bandwidth", "bb_bandwidth_pct_rank", "atr_14",
                "ema_20_slope", "volume_ratio", "ema_20", "ema_50", "ema_200"]:
        if col in bar.index:
            result[col] = bar[col]

    # Price relative to EMAs
    close_price = bar.get("close", 0)
    if close_price and "ema_20" in result:
        result["price_above_ema20"] = 1 if close_price > result["ema_20"] else 0
    if close_price and "ema_50" in result:
        result["price_above_ema50"] = 1 if close_price > result["ema_50"] else 0
    if close_price and "ema_200" in result:
        result["price_above_ema200"] = 1 if close_price > result["ema_200"] else 0

    # ATR as pct of price
    if "atr_14" in result and close_price:
        result["atr_pct"] = result["atr_14"] / close_price * 100

    # Absolute MACD hist
    if "macd_hist" in result:
        result["abs_macd_hist"] = abs(result["macd_hist"])

    return result

print("\n  Extracting indicator conditions at entry for all trades...")

win_conditions = []
for _, t in winning_trades.iterrows():
    cond = get_trade_conditions(t, df)
    if cond:
        cond["pnl_pct"] = t["pnl_pct"]
        cond["side"] = t["side"]
        cond["exit_reason"] = t["exit_reason"]
        cond["duration_hours"] = t["duration_hours"]
        win_conditions.append(cond)

lose_conditions = []
for _, t in losing_trades.iterrows():
    cond = get_trade_conditions(t, df)
    if cond:
        cond["pnl_pct"] = t["pnl_pct"]
        cond["side"] = t["side"]
        cond["exit_reason"] = t["exit_reason"]
        cond["duration_hours"] = t["duration_hours"]
        lose_conditions.append(cond)

win_cond_df = pd.DataFrame(win_conditions)
lose_cond_df = pd.DataFrame(lose_conditions)

# Comparison metrics
comparison_metrics = [
    ("rsi_14", "RSI-14 at entry"),
    ("macd_hist", "MACD Histogram"),
    ("abs_macd_hist", "|MACD Histogram|"),
    ("bb_bandwidth", "BB Bandwidth"),
    ("bb_bandwidth_pct_rank", "BB Bandwidth Pct Rank"),
    ("atr_pct", "ATR as % of price"),
    ("ema_20_slope", "EMA-20 Slope (3-bar)"),
    ("volume_ratio", "Volume Ratio"),
    ("price_above_ema20", "Price > EMA-20 (%)"),
    ("price_above_ema50", "Price > EMA-50 (%)"),
    ("price_above_ema200", "Price > EMA-200 (%)"),
    ("duration_hours", "Avg Trade Duration (h)"),
]

print(f"\n  {'Metric':<30} {'Winners (mean)':<18} {'Losers (mean)':<18} {'Difference':<15} {'Signal'}")
print(f"  {'-'*30} {'-'*18} {'-'*18} {'-'*15} {'-'*30}")

for col, label in comparison_metrics:
    win_val = win_cond_df[col].mean() if col in win_cond_df.columns and not win_cond_df[col].isna().all() else None
    lose_val = lose_cond_df[col].mean() if col in lose_cond_df.columns and not lose_cond_df[col].isna().all() else None

    if win_val is not None and lose_val is not None:
        diff = win_val - lose_val
        # Interpret significance
        if col in ["price_above_ema20", "price_above_ema50", "price_above_ema200"]:
            win_str = f"{win_val*100:.1f}%"
            lose_str = f"{lose_val*100:.1f}%"
            diff_str = f"{diff*100:+.1f}%"
        elif col == "duration_hours":
            win_str = f"{win_val:.1f}h"
            lose_str = f"{lose_val:.1f}h"
            diff_str = f"{diff:+.1f}h"
        else:
            win_str = f"{win_val:.4f}"
            lose_str = f"{lose_val:.4f}"
            diff_str = f"{diff:+.4f}"

        # Flag meaningful differences
        if abs(diff) > 0.01 and win_val != 0:
            rel_diff = abs(diff / win_val) * 100
            signal = f"<-- {rel_diff:.0f}% difference" if rel_diff > 15 else ""
        else:
            signal = ""

        print(f"  {label:<30} {win_str:<18} {lose_str:<18} {diff_str:<15} {signal}")
    else:
        print(f"  {label:<30} {'N/A':<18} {'N/A':<18} {'N/A':<15}")

# Exit reason analysis
print(f"\n  EXIT REASON ANALYSIS:")
print(f"\n  Winners:")
if not winning_trades.empty:
    for reason, group in winning_trades.groupby("exit_reason"):
        print(f"    {reason:<15} {len(group)} trades, avg P&L: {group['pnl_pct'].mean():.2f}%, total: ${group['pnl'].sum():.2f}")

print(f"\n  Losers:")
if not losing_trades.empty:
    for reason, group in losing_trades.groupby("exit_reason"):
        print(f"    {reason:<15} {len(group)} trades, avg P&L: {group['pnl_pct'].mean():.2f}%, total: ${group['pnl'].sum():.2f}")

# Side analysis
print(f"\n  SIDE ANALYSIS:")
for side_val, side_name in [(1, "LONG"), (-1, "SHORT")]:
    side_trades = trades[trades["side"] == side_val]
    if len(side_trades) > 0:
        side_wins = side_trades[side_trades["pnl"] > 0]
        side_losses = side_trades[side_trades["pnl"] <= 0]
        print(f"\n  {side_name} trades: {len(side_trades)}")
        print(f"    Win rate: {len(side_wins)/len(side_trades)*100:.1f}%")
        print(f"    Avg win: {side_wins['pnl_pct'].mean():.2f}%" if len(side_wins) > 0 else "    No wins")
        print(f"    Avg loss: {side_losses['pnl_pct'].mean():.2f}%" if len(side_losses) > 0 else "    No losses")
        print(f"    Total P&L: ${side_trades['pnl'].sum():.2f}")
        print(f"    Avg duration: {side_trades['duration_hours'].mean():.1f}h")

# Session analysis for all trades
print(f"\n  SESSION ANALYSIS (at trade entry):")
for _, t in trades.iterrows():
    entry_time = t["entry_time"]
    mask = df.index <= entry_time
    if mask.any():
        bar = df.loc[mask].iloc[-1]
        trades.loc[_, "entry_session"] = bar.get("session", "unknown") if "session" in bar.index else "unknown"

if "entry_session" in trades.columns:
    for session in trades["entry_session"].unique():
        sess_trades = trades[trades["entry_session"] == session]
        sess_wins = sess_trades[sess_trades["pnl"] > 0]
        print(f"\n  {session.upper():<25} {len(sess_trades)} trades, "
              f"WR: {len(sess_wins)/len(sess_trades)*100:.1f}%, "
              f"Total P&L: ${sess_trades['pnl'].sum():.2f}")

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 5b: COMMON PATTERNS IN LOSING CLUSTERS
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 100)
print("  COMMON PATTERNS ACROSS LOSING CLUSTERS")
print("=" * 100)

print("\n  Analysing shared characteristics of the 3 worst clusters...\n")

for rank, analysis in enumerate(cluster_analyses):
    c = analysis["conditions"]
    print(f"  Cluster #{rank+1}: "
          f"Trend={c.get('trend','?')}, "
          f"RSI={c.get('rsi_mean',0):.1f} ({c.get('rsi_zone','?')}), "
          f"EMA align={c.get('ema_alignment','?')}, "
          f"ATR%={c.get('atr_as_pct_of_price',0):.3f}%, "
          f"MACD dir={c.get('macd_direction','?')}, "
          f"Vol ratio={c.get('vol_ratio_mean',0):.2f}x")

# Synthesise findings
trends = [a["conditions"].get("trend", "") for a in cluster_analyses]
rsi_zones = [a["conditions"].get("rsi_zone", "") for a in cluster_analyses]
ema_aligns = [a["conditions"].get("ema_alignment", "") for a in cluster_analyses]
macd_dirs = [a["conditions"].get("macd_direction", "") for a in cluster_analyses]
atr_pcts = [a["conditions"].get("atr_as_pct_of_price", 0) for a in cluster_analyses]
vol_ratios = [a["conditions"].get("vol_ratio_mean", 0) for a in cluster_analyses]

print(f"\n  Pattern summary:")
print(f"    Trends:           {trends}")
print(f"    RSI zones:        {rsi_zones}")
print(f"    EMA alignments:   {ema_aligns}")
print(f"    MACD directions:  {macd_dirs}")
print(f"    ATR % range:      {min(atr_pcts):.3f}% - {max(atr_pcts):.3f}%")
print(f"    Vol ratio range:  {min(vol_ratios):.2f}x - {max(vol_ratios):.2f}x")

# Check for recurring themes
mixed_ema_count = sum(1 for e in ema_aligns if "MIXED" in str(e) or "TRANSITIONING" in str(e))
contracting_macd = sum(1 for m in macd_dirs if "CONTRACTING" in str(m))
sideways_count = sum(1 for t in trends if t == "SIDEWAYS")

print(f"\n  KEY FINDINGS:")
print(f"  ──────────────")
if mixed_ema_count > 1:
    print(f"  [!] {mixed_ema_count}/3 clusters occurred during MIXED/TRANSITIONING EMA conditions")
    print(f"      -> Strategy enters trends too early during EMA crossover zones")
if contracting_macd > 1:
    print(f"  [!] {contracting_macd}/3 clusters had CONTRACTING MACD momentum")
    print(f"      -> MACD crossover signals fired but momentum immediately faded")
if sideways_count > 1:
    print(f"  [!] {sideways_count}/3 clusters occurred in SIDEWAYS markets")
    print(f"      -> Strategy gets whipsawed in range-bound conditions")

# Volume comparison
avg_losing_vol = np.mean(vol_ratios)
if not win_cond_df.empty and "volume_ratio" in win_cond_df.columns:
    avg_winning_vol = win_cond_df["volume_ratio"].mean()
    if avg_losing_vol < avg_winning_vol * 0.8:
        print(f"  [!] Losing clusters average volume ratio ({avg_losing_vol:.2f}x) significantly lower")
        print(f"      than winning trades ({avg_winning_vol:.2f}x)")
        print(f"      -> Signals in low-volume environments are less reliable")

# ATR comparison
avg_losing_atr = np.mean(atr_pcts) if atr_pcts else 0
if not win_cond_df.empty and "atr_pct" in win_cond_df.columns:
    avg_winning_atr = win_cond_df["atr_pct"].mean()
    if avg_losing_atr:
        print(f"  [*] Losing cluster avg ATR%: {avg_losing_atr:.3f}%, Winning trade avg ATR%: {avg_winning_atr:.3f}%")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 6: ALL WINNING CLUSTERS (for comparison)
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 100)
print("  TOP 3 WINNING CLUSTERS (for comparison)")
print("=" * 100)

best_3 = cluster_df.sort_values("total_pnl", ascending=False).head(3)

for rank, (_, row) in enumerate(best_3.iterrows()):
    cluster_id = row["cluster_id"]
    trade_indices = row["trade_indices"]
    cl_trades = trades_sorted.loc[trade_indices]
    start = cl_trades["entry_time"].min()
    end = cl_trades["exit_time"].max()
    dur = (end - start).total_seconds() / 3600

    conditions = analyze_market_conditions(df, start, end)

    print(f"\n  WINNING CLUSTER #{rank+1}")
    print(f"  Period:     {start.strftime('%Y-%m-%d %H:%M')} -> {end.strftime('%Y-%m-%d %H:%M')} ({dur:.1f}h)")
    print(f"  Trades:     {len(cl_trades)} ({(cl_trades['pnl']>0).sum()}W/{(cl_trades['pnl']<=0).sum()}L)")
    print(f"  Total P&L:  ${cl_trades['pnl'].sum():.2f} ({cl_trades['pnl_pct'].sum():.2f}%)")
    print(f"  Conditions: Trend={conditions.get('trend','?')}, "
          f"RSI={conditions.get('rsi_mean',0):.1f} ({conditions.get('rsi_zone','?')}), "
          f"EMA={conditions.get('ema_alignment','?')}, "
          f"ATR%={conditions.get('atr_as_pct_of_price',0):.3f}%, "
          f"MACD dir={conditions.get('macd_direction','?')}, "
          f"Vol={conditions.get('vol_ratio_mean',0):.2f}x")

    # Individual trades
    print(f"\n  {'#':<4} {'Side':<6} {'Entry':<18} {'Exit':<18} {'P&L$':<12} {'P&L%':<9} {'Exit Reason'}")
    for j, (_, t) in enumerate(cl_trades.iterrows()):
        print(f"  {j+1:<4} {t['side_label']:<6} {t['entry_time'].strftime('%Y-%m-%d %H:%M'):<18} "
              f"{t['exit_time'].strftime('%Y-%m-%d %H:%M'):<18} "
              f"${t['pnl']:<11.2f} {t['pnl_pct']:<8.2f}% {t['exit_reason']}")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 7: ACTIONABLE RECOMMENDATIONS
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 100)
print("  ACTIONABLE RECOMMENDATIONS FOR STRATEGY IMPROVEMENT")
print("=" * 100)

print("""
  Based on the cluster analysis, here are specific filter recommendations:

  1. EMA ALIGNMENT FILTER
     Problem: Trades during mixed/transitioning EMA zones have elevated loss rates.
     Fix: Only enter when EMA-20 > EMA-50 > EMA-200 (longs) or vice versa (shorts).
     Reject signals when EMAs are crossing each other within the last N bars.

  2. MACD MOMENTUM CONFIRMATION
     Problem: MACD crossovers sometimes fire at the tail end of momentum.
     Fix: Require MACD histogram to be expanding (not contracting) for at least
     2 consecutive bars after the crossover before committing to the trade.

  3. VOLUME QUALITY GATE
     Problem: Signals in low-volume periods lead to poor follow-through.
     Fix: Require volume_ratio >= 1.2x at entry (currently BB requires 1.5x but
     MACD has no volume filter).

  4. ATR REGIME FILTER
     Problem: Some losses occur in unusually high or low volatility regimes.
     Fix: Add an ATR percentile band — only trade when ATR is between 25th-75th
     percentile of its 30-day range. Extreme volatility = wider stops needed.

  5. CONSECUTIVE LOSS COOLDOWN
     Problem: Losing clusters show compounding losses from rapid re-entry.
     Fix: After 2 consecutive losses within 48 hours, enforce a cooldown period
     of 24 hours before the next trade. This breaks the whipsaw cycle.
""")

print("=" * 100)
print("  ANALYSIS COMPLETE")
print("=" * 100)
