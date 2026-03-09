"""
CLI entry point for backtesting + walk-forward optimisation.

Usage:
  python scripts/run_backtest.py --strategy rsi_mean_reversion --pair BTC-USD
  python scripts/run_backtest.py --strategy bollinger_breakout --pair ETH-USD --timeframe 1h --period 24months
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from monitor.logger import setup_logging
from config.settings import settings
from data.fetcher import CoinbaseDataFetcher
from data.preprocessor import DataPreprocessor
from backtester.engine import BacktestEngine
from backtester.metrics import print_metrics
from backtester.optimizer import WalkForwardOptimiser
from backtester.reporter import BacktestReporter

STRATEGY_REGISTRY = {
    "rsi_mean_reversion": "strategies.rsi_mean_reversion.RSIMeanReversion",
    "bollinger_breakout": "strategies.bollinger_breakout.BollingerBreakout",
    "macd_trend_follow": "strategies.macd_trend_follow.MACDTrendFollow",
    "grid_dca": "strategies.grid_dca.GridDCA",
    "multi_strategy": "strategies.multi_strategy.MultiStrategy",
}

PERIOD_TO_DAYS = {
    "6months": 180,
    "12months": 365,
    "24months": 730,
}


def _load_strategy(name: str):
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy '{name}'. Available: {list(STRATEGY_REGISTRY.keys())}")
    module_path, class_name = STRATEGY_REGISTRY[name].rsplit(".", 1)
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, class_name)()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run backtest with walk-forward optimisation")
    parser.add_argument("--strategy", required=True, choices=list(STRATEGY_REGISTRY.keys()))
    parser.add_argument("--pair", default="BTC-USD")
    parser.add_argument("--timeframe", default="1h", choices=["15m", "1h", "6h", "1d"])
    parser.add_argument("--period", default="24months", choices=list(PERIOD_TO_DAYS.keys()))
    parser.add_argument("--no-optimize", action="store_true", help="Skip walk-forward optimisation")
    args = parser.parse_args()

    logger = setup_logging("backtest")
    logger.info(f"Starting backtest: {args.strategy} | {args.pair} | {args.period}")

    # ── 1. Data ───────────────────────────────────────────────────────────────
    days = PERIOD_TO_DAYS[args.period]
    fetcher = CoinbaseDataFetcher(granularity=args.timeframe)
    raw_df = fetcher.fetch(pair=args.pair, days=days)

    if raw_df.empty:
        logger.error("No data available. Run download_data.py first or check API keys.")
        sys.exit(1)

    preprocessor = DataPreprocessor()
    df = preprocessor.process(raw_df)

    if len(df) < 500:
        logger.error(f"Only {len(df)} bars after preprocessing — not enough for a meaningful backtest.")
        sys.exit(1)

    # ── 2. Walk-forward optimisation ──────────────────────────────────────────
    strategy = _load_strategy(args.strategy)
    wf_result = None

    if not args.no_optimize:
        logger.info("Running walk-forward optimisation (this may take a few minutes)...")
        optimizer = WalkForwardOptimiser(strategy=strategy, data=df, pair=args.pair)
        wf_result = optimizer.run()

        if wf_result.best_params:
            logger.info(f"Optimal parameters found: {wf_result.best_params}")
            strategy.set_parameters(wf_result.best_params)
            # Save optimised params
            existing = {}
            if settings.optimised_params_path.exists():
                with open(settings.optimised_params_path) as f:
                    existing = json.load(f)
            existing[f"{args.strategy}_{args.pair}"] = wf_result.best_params
            with open(settings.optimised_params_path, "w") as f:
                json.dump(existing, f, indent=2)

        if wf_result.overfitting_detected:
            logger.warning("⚠️  Overfitting detected in walk-forward results. Review strategy carefully.")

        logger.info(
            f"Walk-forward: OOS Sharpe mean={wf_result.oos_sharpe_mean:.2f}, "
            f"Profitable windows={wf_result.oos_profitable_pct:.0f}%, "
            f"Monte Carlo 95th pct DD={wf_result.monte_carlo_95th_drawdown:.1f}%"
        )

    # ── 3. Full backtest with optimal params ──────────────────────────────────
    logger.info("Running final backtest on full dataset...")
    engine = BacktestEngine(strategy=strategy, data=df, pair=args.pair)
    bt_result = engine.run()

    print_metrics(bt_result.metrics)

    # ── 4. Save backtest results (live trading gate) ──────────────────────────
    results_payload = {
        "strategy": args.strategy,
        "pair": args.pair,
        "timeframe": args.timeframe,
        "period": args.period,
        "bars": len(df),
        **bt_result.metrics.to_dict(),
        "walk_forward": {
            "oos_sharpe_mean": wf_result.oos_sharpe_mean if wf_result else None,
            "oos_profitable_pct": wf_result.oos_profitable_pct if wf_result else None,
            "overfitting_detected": wf_result.overfitting_detected if wf_result else None,
            "monte_carlo_95th_drawdown": wf_result.monte_carlo_95th_drawdown if wf_result else None,
        } if wf_result else None,
    }

    with open(settings.backtest_results_path, "w") as f:
        json.dump(results_payload, f, indent=2, default=str)

    # ── 5. HTML report ────────────────────────────────────────────────────────
    reporter = BacktestReporter()
    report_path = reporter.generate(bt_result, wf_result)
    logger.info(f"HTML report: {report_path}")

    # ── 6. Final verdict ──────────────────────────────────────────────────────
    print()
    if bt_result.metrics.passed_thresholds:
        print("✅ Strategy PASSED all minimum thresholds. Ready for paper trading.")
        print("   Next step: python scripts/run_paper.py")
    else:
        print("⛔ Strategy does NOT meet minimum thresholds for live trading.")
        print("   Failed metrics:")
        for f in bt_result.metrics.failed_metrics:
            print(f"     ✗ {f}")
        print("   Improve the strategy and re-run before proceeding to paper trading.")
        sys.exit(1)


if __name__ == "__main__":
    main()
