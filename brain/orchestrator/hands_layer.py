"""
brain/orchestrator/hands_layer.py — Hands-layer agent integration for AlphaMachine V2.

Pure Python module (no Claude API calls) that wires together all Hands-layer
agents: Risk Guardian, Execution Router, Whale Tracker, Data Pipeline.

This module validates that all integration points exist and provides a
unified interface for the Brain-layer orchestrator to call into.

V2 module — composes V1 and V2 modules without modifying either.
"""
from __future__ import annotations

import logging
from typing import Optional

# ── V2 Risk Guardian imports ──────────────────────────────────────────
from risk.prediction_market_risk import PredictionMarketRisk
from risk.cross_asset_risk import CrossAssetRisk
from risk.enhanced_circuit_breaker import EnhancedCircuitBreaker

# ── V2 Execution Router imports ───────────────────────────────────────
from execution.multi_platform_router import MultiPlatformRouter
from execution.fill_tracker import FillTracker

# ── V2 Whale Tracker imports ─────────────────────────────────────────
from hands.whale_tracker.copy_trade_engine import CopyTradeEngine

# ── V2 Data Pipeline imports ─────────────────────────────────────────
from data.stream_registry import StreamRegistry

# ── V2 Common infrastructure imports ─────────────────────────────────
from common.task_queue import TaskQueue, Task, Priority
from common.result_bus import ResultBus, Event
from common.state_store import StateStore
from common.schemas import (
    Opportunity, PositionRequest, ExecutionResult,
    MarketSnapshot, WhaleAlert, PredictionMarket,
    AssetClass, Direction,
)

log = logging.getLogger("hands_layer")


class HandsLayer:
    """Unified interface to all Hands-layer V2 agents.

    Wires together:
    - Risk Guardian: prediction risk, cross-asset risk, circuit breakers
    - Execution Router: multi-platform routing, fill tracking
    - Whale Tracker: copy trade signal generation
    - Data Pipeline: stream registry, alternative data

    The Brain-layer orchestrator (coordinator.py) calls into this module
    for all Hands-layer operations.

    Usage:
        hands = HandsLayer(portfolio_value=10_000.0)
        hands.start()
        # ... process events ...
        hands.stop()
    """

    def __init__(self, portfolio_value: float = 10_000.0, paper_mode: bool = True):
        self.portfolio_value = portfolio_value

        # Infrastructure
        self.state_store = StateStore()
        self.result_bus = ResultBus()

        # Risk Guardian
        self.prediction_risk = PredictionMarketRisk(portfolio_value=portfolio_value)
        self.cross_asset_risk = CrossAssetRisk(portfolio_value=portfolio_value)
        self.circuit_breaker = EnhancedCircuitBreaker(portfolio_value=portfolio_value)

        # Execution Router
        self.router = MultiPlatformRouter(paper_mode=paper_mode)
        self.fill_tracker = FillTracker()

        # Whale Tracker
        self.copy_trade_engine = CopyTradeEngine(portfolio_value=portfolio_value)

        # Data Pipeline
        self.stream_registry = StreamRegistry()

        log.info("HandsLayer initialised (portfolio=%.0f, paper=%s)",
                 portfolio_value, paper_mode)

    def start(self) -> None:
        """Start all background agents and monitoring."""
        self.stream_registry.start_monitoring()
        log.info("HandsLayer started")

    def stop(self) -> None:
        """Stop all background agents gracefully."""
        self.stream_registry.stop_monitoring()
        self.fill_tracker.close()
        self.state_store.close()
        log.info("HandsLayer stopped")

    def update_portfolio_value(self, value: float) -> None:
        """Propagate portfolio value update to all agents."""
        self.portfolio_value = value
        self.prediction_risk.update_portfolio_value(value)
        self.cross_asset_risk.update_portfolio_value(value)
        self.circuit_breaker.update_portfolio_value(value)
        self.copy_trade_engine.update_portfolio_value(value)
