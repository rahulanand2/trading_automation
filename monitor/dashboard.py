"""
CLI dashboard — real-time P&L and position monitor using rich.
Refreshes every 30 seconds.

Usage: python monitor/dashboard.py
"""
from __future__ import annotations

import csv
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from config.settings import settings
from monitor.logger import setup_logging

REFRESH_SECONDS = 30

console = Console()


def _load_recent_trades(csv_path: Path, limit: int = 10) -> list[dict]:
    if not csv_path.exists():
        return []
    try:
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
        return rows[-limit:]
    except Exception:
        return []


def _sparkline(values: list[float], width: int = 30) -> str:
    """Generate ASCII sparkline from a list of values."""
    if not values or len(values) < 2:
        return "─" * width
    blocks = " ▁▂▃▄▅▆▇█"
    min_v, max_v = min(values), max(values)
    if min_v == max_v:
        return "─" * width
    step = (max_v - min_v) / (len(blocks) - 1)
    return "".join(blocks[min(int((v - min_v) / step), len(blocks) - 1)] for v in values[-width:])


def _build_dashboard(
    paper_trades_path: Path,
    live_trades_path: Path,
    risk_manager=None,
) -> Layout:
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body"),
        Layout(name="footer", size=2),
    )
    layout["body"].split_row(
        Layout(name="positions", ratio=2),
        Layout(name="trades", ratio=3),
    )

    # Header
    mode = "PAPER" if settings.paper_trading else "LIVE"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    header_text = Text(
        f"  Coinbase Trading Bot — {mode} MODE    {now}",
        style="bold white on dark_blue",
    )
    layout["header"].update(Panel(header_text, border_style="blue"))

    # Risk / portfolio panel
    if risk_manager:
        report = risk_manager.get_risk_report()
        pv = report["portfolio_value"]
        hwm = report["high_water_mark"]
        dd = report["current_drawdown_pct"]
        daily_pnl = report["daily_pnl"]
        halted = report["trading_halted"]
        sign = "+" if daily_pnl >= 0 else ""
        status = "[bold red]HALTED[/bold red]" if halted else "[bold green]ACTIVE[/bold green]"
        pos_text = (
            f"Status:          {status}\n"
            f"Portfolio Value: ${pv:,.2f}\n"
            f"High-Water Mark: ${hwm:,.2f}\n"
            f"Current DD:      {dd:.2f}%\n"
            f"Daily P&L:       {sign}${daily_pnl:,.2f}\n"
        )
    else:
        pos_text = "Risk manager not connected.\nRun with --live or --paper flag."

    layout["positions"].update(Panel(pos_text, title="Portfolio", border_style="cyan"))

    # Recent trades table
    is_paper = settings.paper_trading
    trades_path = paper_trades_path if is_paper else live_trades_path
    recent = _load_recent_trades(trades_path, limit=15)

    trades_table = Table(title="Recent Trades", expand=True, show_edge=False)
    trades_table.add_column("Time", width=17)
    trades_table.add_column("Pair", width=8)
    trades_table.add_column("Side", width=5)
    trades_table.add_column("P&L", width=10, justify="right")
    trades_table.add_column("P&L %", width=8, justify="right")

    for t in reversed(recent):
        pnl = float(t.get("pnl", 0))
        pnl_pct = float(t.get("pnl_pct", 0))
        color = "green" if pnl >= 0 else "red"
        sign = "+" if pnl >= 0 else ""
        trades_table.add_row(
            t.get("exit_time", "")[:16],
            t.get("pair", ""),
            t.get("side", ""),
            f"[{color}]{sign}${pnl:.2f}[/{color}]",
            f"[{color}]{sign}{pnl_pct:.2f}%[/{color}]",
        )

    layout["trades"].update(Panel(trades_table, border_style="green"))

    # Footer
    layout["footer"].update(
        Panel(
            f"Refresh: {REFRESH_SECONDS}s | Press Ctrl+C to exit | Pairs: {', '.join(settings.trading_pairs)}",
            border_style="dim",
        )
    )
    return layout


def run_dashboard(risk_manager=None) -> None:
    paper_path = settings.logs_dir / "paper_trades.csv"
    live_path = settings.logs_dir / "live_trades.csv"

    def _shutdown(sig, frame):
        console.print("\n[yellow]Dashboard stopped.[/yellow]")
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    console.print("[cyan]Starting dashboard... (Ctrl+C to exit)[/cyan]")
    with Live(console=console, refresh_per_second=0.1, screen=True) as live:
        while True:
            layout = _build_dashboard(paper_path, live_path, risk_manager)
            live.update(layout)
            time.sleep(REFRESH_SECONDS)


if __name__ == "__main__":
    setup_logging("dashboard")
    run_dashboard()
