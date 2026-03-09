"""
Paper trading loop — mirrors live_trader interface with simulated fills.

Supports multi-pair deployment: runs one trading loop per pair, each with
its own WFO-optimised parameters loaded from config/optimised_params.json.

Usage:
  python scripts/run_paper.py                          # ETH-USD + SOL-USD (default from config)
  python scripts/run_paper.py --pair ETH-USD           # single pair
  python scripts/run_paper.py --pair ETH-USD,SOL-USD   # explicit multi-pair
  python scripts/run_paper.py --strategy macd_trend_follow --pair BTC-USD
"""
from __future__ import annotations

import argparse
import importlib
import json
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import schedule

sys.path.insert(0, str(Path(__file__).parent.parent))

from monitor.logger import setup_logging
from config.settings import settings
from data.fetcher import CoinbaseDataFetcher
from data.preprocessor import DataPreprocessor
from execution.paper_trader import PaperTrader
from execution.order_types import OrderSide
from monitor.telegram_alerts import TelegramAlerter
from risk.manager import RiskManager

STRATEGY_REGISTRY = {
    "rsi_mean_reversion": ("strategies.rsi_mean_reversion", "RSIMeanReversion"),
    "bollinger_breakout": ("strategies.bollinger_breakout", "BollingerBreakout"),
    "macd_trend_follow": ("strategies.macd_trend_follow", "MACDTrendFollow"),
    "grid_dca": ("strategies.grid_dca", "GridDCA"),
    "multi_strategy": ("strategies.multi_strategy", "MultiStrategy"),
}


def _load_optimised_config(params_path: Path) -> dict:
    """Load the v2 optimised_params.json config if it exists."""
    if params_path.exists():
        with open(params_path) as f:
            return json.load(f)
    return {}


def _load_strategy(name: str, pair: str, params_path: Path):
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy: {name}")
    module_path, class_name = STRATEGY_REGISTRY[name]
    module = importlib.import_module(module_path)
    strategy = getattr(module, class_name)()

    # Apply WFO-optimised pair-specific params from config/optimised_params.json
    config = _load_optimised_config(params_path)
    pair_params = config.get("pair_params", {}).get(pair)
    if pair_params and config.get("strategy") == name:
        strategy.set_parameters(pair_params)
        return strategy

    # Legacy fallback: flat dict keyed by {strategy}_{pair}
    if config and not pair_params:
        key = f"{name}_{pair.replace('-', '_')}"
        if key in config:
            strategy.set_parameters(config[key])

    return strategy


class PaperTradingLoop:
    def __init__(self, strategy_name: str, pairs: list[str]) -> None:
        self.strategy_name = strategy_name
        self.pairs = pairs
        self.logger = setup_logging("paper_trader")
        self.risk_manager = RiskManager(starting_portfolio_value=10_000.0)
        self.trader = PaperTrader(self.risk_manager, strategy_name)
        self.alerter = TelegramAlerter()
        self.fetcher = CoinbaseDataFetcher(granularity=settings.primary_timeframe)
        self.preprocessor = DataPreprocessor()

        # Load a separate strategy instance per pair with pair-specific WFO params
        self.strategies: dict[str, object] = {}
        for pair in pairs:
            self.strategies[pair] = _load_strategy(
                strategy_name, pair, settings.optimised_params_path
            )

        self.running = True
        self._trade_count_today = 0

    def start(self) -> None:
        pairs_str = ", ".join(self.pairs)
        self.logger.info(f"Starting paper trading: {self.strategy_name} | {pairs_str}")

        # Log the params being used per pair
        for pair, strat in self.strategies.items():
            params = strat.get_parameters()
            self.logger.info(f"  {pair} params: macd_fast={params.get('macd_fast')}, "
                           f"macd_slow={params.get('macd_slow')}, ema_fast={params.get('ema_fast')}, "
                           f"confirmation_window={params.get('confirmation_window')}")

        self.alerter.send_message(
            f"Paper trading started\n"
            f"Strategy: {self.strategy_name}\n"
            f"Pairs: {pairs_str}\n"
            f"Portfolio: $10,000"
        )

        # Schedule recurring tasks
        schedule.every(1).hours.do(self._trading_cycle)
        schedule.every(24).hours.at("00:00").do(self._send_daily_summary)
        schedule.every(5).minutes.do(self._heartbeat)

        # Run one cycle immediately on startup
        self._trading_cycle()

        self.logger.info("Entering main loop. Press Ctrl+C to stop.")
        while self.running:
            schedule.run_pending()
            time.sleep(30)

    def _trading_cycle(self) -> None:
        try:
            self.logger.info("--- Trading cycle start ---")

            # 1. Check risk gates
            allowed, msg = self.risk_manager.is_trading_allowed()
            if not allowed:
                self.logger.warning(f"Trading not allowed: {msg}")
                return

            # Run signal generation for each pair
            for pair in self.pairs:
                self._process_pair(pair)

        except KeyboardInterrupt:
            self.shutdown()
        except Exception as e:
            self.logger.error(f"Trading cycle error: {e}", exc_info=True)
            self.alerter.send_error(str(e))

    def _process_pair(self, pair: str) -> None:
        """Fetch data, generate signals, and place orders for a single pair."""
        # 2. Fetch and preprocess latest data
        raw_df = self.fetcher.refresh_if_stale(pair, max_age_hours=1)
        if raw_df.empty:
            self.logger.warning(f"{pair}: No data available for this cycle.")
            return

        df = self.preprocessor.process(raw_df)
        if df.empty or len(df) < 10:
            return

        # 3. Fill any pending orders with latest bar
        current_bar = df.iloc[-1]
        self.trader.fill_pending_orders(current_bar)
        self.trader.check_stop_loss_take_profit(current_bar)

        # 4. Generate signal on latest bar using pair-specific strategy
        strategy = self.strategies[pair]
        signals_df = strategy.generate_signals(df)
        latest = signals_df.iloc[-1]
        signal_val = int(latest.get("signal", 0))
        strength = float(latest.get("signal_strength", 0.0))

        if signal_val == 0:
            self.logger.debug(f"{pair}: No signal this bar.")
            return

        # 5. Risk approval
        approved, reason, size_value = self.risk_manager.approve_trade(
            signal=signal_val,
            pair=pair,
            atr=float(latest.get("atr_14", 0)),
            open_positions=self.trader.open_positions,
        )
        if not approved:
            self.logger.info(f"{pair}: Trade not approved: {reason}")
            return

        # 6. Place paper order (limit order for maker fee rate)
        price = float(latest.get("close", 1))
        size_units = size_value / price
        side = OrderSide.BUY if signal_val > 0 else OrderSide.SELL
        self.trader.place_limit_order(pair=pair, side=side, size=size_units, price=price)
        self._trade_count_today += 1
        self.logger.info(f"{pair}: {side.value} (limit) | Strength: {strength:.2f} | Size: ${size_value:.2f}")

    def _send_daily_summary(self) -> None:
        report = self.risk_manager.get_risk_report()
        self.alerter.send_daily_summary(
            total_pnl=report["daily_pnl"],
            win_rate=0.0,  # Could compute from today's trades
            open_positions=len(self.trader.open_positions),
            portfolio_value=report["portfolio_value"],
        )
        self._trade_count_today = 0

    def _heartbeat(self) -> None:
        report = self.risk_manager.get_risk_report()
        self.logger.debug(
            f"Heartbeat | PV=${report['portfolio_value']:,.2f} | "
            f"DD={report['current_drawdown_pct']:.1f}% | "
            f"Halted={report['trading_halted']}"
        )

    def shutdown(self) -> None:
        self.running = False
        self.trader.cancel_all_orders()
        self.logger.info("Paper trading stopped cleanly.")
        self.alerter.send_message("📝 Paper trading session ended.")


def _default_pairs() -> list[str]:
    """Load deployment pairs from optimised config, falling back to ETH-USD + SOL-USD."""
    config = _load_optimised_config(settings.optimised_params_path)
    return config.get("deployment_pairs", ["ETH-USD", "SOL-USD"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paper trading loop")
    parser.add_argument("--strategy", default="multi_strategy", choices=list(STRATEGY_REGISTRY.keys()))
    parser.add_argument("--pair", default=None,
                        help="Comma-separated pairs (default: from config/optimised_params.json)")
    args = parser.parse_args()

    if args.pair:
        pairs = [p.strip() for p in args.pair.split(",")]
    else:
        pairs = _default_pairs()

    loop = PaperTradingLoop(strategy_name=args.strategy, pairs=pairs)

    def _handle_shutdown(sig, frame):
        loop.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    loop.start()


if __name__ == "__main__":
    main()
