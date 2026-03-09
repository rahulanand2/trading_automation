"""
BacktestReporter — generates interactive HTML reports with plotly charts.
Saves to reports/{strategy}_{pair}_{date}.html.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backtester.engine import BacktestResult
from backtester.optimizer import WalkForwardResult
from config.settings import settings

logger = logging.getLogger(__name__)


class BacktestReporter:
    def __init__(self, output_dir: Path = settings.reports_dir) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        bt_result: BacktestResult,
        wf_result: WalkForwardResult | None = None,
    ) -> Path:
        """Generate HTML report and return its path."""
        fig = self._build_figure(bt_result, wf_result)
        date_str = datetime.now().strftime("%Y%m%d_%H%M")
        filename = f"{bt_result.strategy_name}_{bt_result.pair}_{date_str}.html"
        output_path = self.output_dir / filename
        fig.write_html(str(output_path), include_plotlyjs="cdn")
        logger.info(f"Report saved to {output_path}")
        return output_path

    def _build_figure(
        self,
        bt: BacktestResult,
        wf: WalkForwardResult | None,
    ) -> go.Figure:
        rows = 4 if wf else 3
        subplot_titles = [
            "Equity Curve",
            "Drawdown (%)",
            "Trade P&L Distribution",
        ]
        if wf:
            subplot_titles.append("Walk-Forward OOS Sharpe by Window")

        fig = make_subplots(
            rows=rows,
            cols=1,
            subplot_titles=subplot_titles,
            row_heights=[0.4, 0.2, 0.2, 0.2] if wf else [0.5, 0.25, 0.25],
            shared_xaxes=False,
            vertical_spacing=0.08,
        )

        # ── 1. Equity curve ────────────────────────────────────────────────────
        eq = bt.equity_curve
        if not eq.empty:
            fig.add_trace(
                go.Scatter(
                    x=eq.index,
                    y=eq.values,
                    mode="lines",
                    name="Portfolio Value",
                    line=dict(color="#00b4d8", width=2),
                ),
                row=1,
                col=1,
            )
            # Add starting capital reference line
            fig.add_hline(y=bt.equity_curve.iloc[0], line_dash="dot",
                          line_color="gray", row=1, col=1)

        # ── 2. Drawdown ────────────────────────────────────────────────────────
        if not eq.empty:
            rolling_max = eq.cummax()
            drawdown = (eq - rolling_max) / rolling_max * 100
            fig.add_trace(
                go.Scatter(
                    x=drawdown.index,
                    y=drawdown.values,
                    fill="tozeroy",
                    mode="lines",
                    name="Drawdown %",
                    line=dict(color="#e63946", width=1),
                    fillcolor="rgba(230, 57, 70, 0.3)",
                ),
                row=2,
                col=1,
            )

        # ── 3. Trade P&L distribution ──────────────────────────────────────────
        if not bt.trades.empty and "pnl_pct" in bt.trades.columns:
            fig.add_trace(
                go.Histogram(
                    x=bt.trades["pnl_pct"],
                    nbinsx=40,
                    name="Trade P&L %",
                    marker_color="#06d6a0",
                    opacity=0.8,
                ),
                row=3,
                col=1,
            )
            fig.add_vline(x=0, line_dash="dash", line_color="white", row=3, col=1)

        # ── 4. Walk-forward OOS Sharpe ─────────────────────────────────────────
        if wf and wf.windows:
            window_nums = [w["window"] for w in wf.windows]
            oos_sharpes = [w["best_oos_sharpe"] for w in wf.windows]
            colors = ["#06d6a0" if s > 0 else "#e63946" for s in oos_sharpes]
            fig.add_trace(
                go.Bar(
                    x=window_nums,
                    y=oos_sharpes,
                    name="OOS Sharpe",
                    marker_color=colors,
                ),
                row=4,
                col=1,
            )
            fig.add_hline(y=settings.min_sharpe_ratio, line_dash="dot",
                          line_color="yellow", row=4, col=1,
                          annotation_text=f"Min threshold ({settings.min_sharpe_ratio})")

        # ── Layout ─────────────────────────────────────────────────────────────
        m = bt.metrics
        status = "✅ PASSED" if m.passed_thresholds else "⛔ FAILED"
        title = (
            f"Backtest Report — {bt.strategy_name} | {bt.pair} | {status}<br>"
            f"<sup>Sharpe: {m.sharpe_ratio:.2f} | "
            f"Win Rate: {m.win_rate_pct:.1f}% | "
            f"Max DD: {m.max_drawdown_pct:.1f}% | "
            f"Trades: {m.total_trades}</sup>"
        )
        fig.update_layout(
            title_text=title,
            template="plotly_dark",
            height=900 if wf else 700,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        return fig
