"""
Live trading entry point — DOUBLE-GATED by:
  1. settings.validate_live_trading_prerequisites() (backtest gate)
  2. LiveTrader.__init__() (API key + flags gate)

Usage: LIVE_TRADING_ENABLED=True python scripts/run_live.py --strategy rsi_mean_reversion --pair BTC-USD

This script is intentionally nearly identical to run_paper.py.
The ONLY difference is PaperTrader → LiveTrader.
"""
from __future__ import annotations

import argparse
import importlib
import json
import signal
import sys
import time
from pathlib import Path

import schedule

sys.path.insert(0, str(Path(__file__).parent.parent))

from monitor.logger import setup_logging
from config.settings import settings, LiveTradingNotAuthorisedException
from data.fetcher import CoinbaseDataFetcher
from data.preprocessor import DataPreprocessor
from execution.live_trader import LiveTrader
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


class LiveTradingLoop:
    def __init__(self, strategy_name: str, pair: str) -> None:
        # Gate: raises immediately if prerequisites not met
        try:
            settings.validate_live_trading_prerequisites()
        except LiveTradingNotAuthorisedException as e:
            print(str(e))
            sys.exit(1)

        self.strategy_name = strategy_name
        self.pair = pair
        self.logger = setup_logging("live_trader")
        self.risk_manager = RiskManager(starting_portfolio_value=10_000.0)
        self.trader = LiveTrader(self.risk_manager, strategy_name)  # Gate 2
        self.alerter = TelegramAlerter()
        self.fetcher = CoinbaseDataFetcher(granularity=settings.primary_timeframe)
        self.preprocessor = DataPreprocessor()

        module_path, class_name = STRATEGY_REGISTRY[strategy_name]
        module = importlib.import_module(module_path)
        self.strategy = getattr(module, class_name)()
        if settings.optimised_params_path.exists():
            with open(settings.optimised_params_path) as f:
                all_params = json.load(f)
            key = f"{strategy_name}_{pair}"
            if key in all_params:
                self.strategy.set_parameters(all_params[key])
        self.running = True

    def start(self) -> None:
        self.logger.warning(f"🔴 LIVE TRADING ACTIVE: {self.strategy_name} | {self.pair}")
        schedule.every(1).hours.do(self._trading_cycle)
        schedule.every(24).hours.at("00:00").do(self._daily_summary)
        schedule.every(5).minutes.do(self._heartbeat)
        self._trading_cycle()
        while self.running:
            schedule.run_pending()
            time.sleep(30)

    def _trading_cycle(self) -> None:
        try:
            allowed, msg = self.risk_manager.is_trading_allowed()
            if not allowed:
                self.logger.warning(f"Trading not allowed: {msg}")
                return

            raw_df = self.fetcher.refresh_if_stale(self.pair, max_age_hours=1)
            if raw_df.empty:
                return
            df = self.preprocessor.process(raw_df)
            if df.empty:
                return

            current_bar = df.iloc[-1]
            signals_df = self.strategy.generate_signals(df)
            latest = signals_df.iloc[-1]
            signal = int(latest.get("signal", 0))
            if signal == 0:
                return

            approved, reason, size_value = self.risk_manager.approve_trade(
                signal=signal,
                pair=self.pair,
                atr=float(latest.get("atr_14", 0)),
                open_positions=self.trader.open_positions,
            )
            if not approved:
                self.logger.info(f"Trade not approved: {reason}")
                return

            # Use limit orders at current price to capture maker fee rate (0.4%
            # vs 0.6% taker). With 1h cycles the limit order fills on the next
            # bar — reducing fee drag is critical for strategy profitability.
            price = float(latest.get("close", 1))
            size_units = size_value / price
            side = OrderSide.BUY if signal > 0 else OrderSide.SELL
            self.trader.place_limit_order(pair=self.pair, side=side, size=size_units, price=price)

        except Exception as e:
            self.logger.critical(f"Live trading cycle error: {e}", exc_info=True)
            self.alerter.send_error(str(e))
            self.trader.cancel_all_orders()
            self.risk_manager.trading_halted = True
            self.risk_manager.halt_reason = f"Unhandled exception: {e}"

    def _daily_summary(self) -> None:
        report = self.risk_manager.get_risk_report()
        self.alerter.send_daily_summary(
            total_pnl=report["daily_pnl"],
            win_rate=0.0,
            open_positions=len(self.trader.open_positions),
            portfolio_value=report["portfolio_value"],
        )

    def _heartbeat(self) -> None:
        report = self.risk_manager.get_risk_report()
        self.logger.info(
            f"Heartbeat | PV=${report['portfolio_value']:,.2f} | "
            f"DD={report['current_drawdown_pct']:.1f}% | "
            f"Halted={report['trading_halted']}"
        )

    def shutdown(self) -> None:
        self.running = False
        self.trader.cancel_all_orders()
        self.logger.warning("Live trading stopped.")
        self.alerter.send_message("🔴 Live trading session ended.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live trading loop")
    parser.add_argument("--strategy", default="multi_strategy", choices=list(STRATEGY_REGISTRY.keys()))
    parser.add_argument("--pair", default="BTC-USD")
    args = parser.parse_args()

    loop = LiveTradingLoop(strategy_name=args.strategy, pair=args.pair)

    def _handle_shutdown(sig, frame):
        loop.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    loop.start()


if __name__ == "__main__":
    main()
