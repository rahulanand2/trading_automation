"""
brain/probability_engine/arbitrage_backtester.py — Backtest the arbitrage detector.

Replays historical market snapshots through the arbitrage detection pipeline
to measure hit rate, false positive rate, and expected vs realised P&L.

TODO: Connect to session_store.db once historical market snapshot recording
is implemented. Currently provides a synthetic data generator and the
backtest harness structure.

V2 module — part of the Probability Engine.
"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

from common.schemas import PredictionMarket
from brain.probability_engine.logical_arbitrage import (
    detect_subset_violations,
    detect_exhaustive_violations,
    detect_temporal_violations,
    detect_cross_platform_arbitrage,
    detect_correlation_violations,
    group_markets_by_topic,
)

log = logging.getLogger("arbitrage_backtester")


@dataclass
class BacktestResult:
    """Results from an arbitrage backtest run."""

    total_snapshots: int = 0
    total_opportunities_detected: int = 0
    opportunities_by_type: dict[str, int] = field(default_factory=dict)
    true_positives: int = 0
    false_positives: int = 0
    total_pnl: float = 0.0
    avg_profit_per_opportunity: float = 0.0
    hit_rate: float = 0.0
    max_drawdown: float = 0.0
    sharpe_estimate: float = 0.0

    def summary(self) -> str:
        """Return a human-readable summary."""
        lines = [
            f"Arbitrage Backtest Results",
            f"  Snapshots processed: {self.total_snapshots}",
            f"  Opportunities detected: {self.total_opportunities_detected}",
        ]
        for arb_type, count in sorted(self.opportunities_by_type.items()):
            lines.append(f"    {arb_type}: {count}")
        lines.extend([
            f"  True positives: {self.true_positives}",
            f"  False positives: {self.false_positives}",
            f"  Hit rate: {self.hit_rate:.1%}",
            f"  Total P&L: ${self.total_pnl:.2f}",
            f"  Avg profit/opp: ${self.avg_profit_per_opportunity:.4f}",
            f"  Max drawdown: ${self.max_drawdown:.2f}",
        ])
        return "\n".join(lines)


@dataclass
class MarketSnapshot:
    """A point-in-time snapshot of market prices across platforms."""

    timestamp: datetime
    markets: list[PredictionMarket]
    # Resolution data for validation (was the opportunity real?)
    resolved_outcomes: Optional[dict[str, float]] = None  # market_id → final price


def generate_synthetic_snapshots(
    num_snapshots: int = 100,
    num_markets: int = 20,
    platforms: Optional[list[str]] = None,
    seed: int = 42,
) -> list[MarketSnapshot]:
    """Generate synthetic market snapshots for backtesting.

    Creates fake but realistic market data with:
    - Cross-platform price divergences (some real arb, some noise)
    - Exhaustive sets that sometimes violate
    - Temporal pairs with occasional violations

    Args:
        num_snapshots: Number of time-series snapshots.
        num_markets: Markets per snapshot.
        platforms: Platform names to simulate.
        seed: Random seed for reproducibility.

    Returns:
        List of MarketSnapshot objects, chronologically ordered.
    """
    if platforms is None:
        platforms = ["BETFAIR", "POLYMARKET", "OPINION_TRADE"]

    rng = random.Random(seed)
    base_time = datetime(2025, 1, 1, tzinfo=timezone.utc)
    snapshots = []

    # Define some base events
    events = [
        "Trump wins 2028",
        "BTC above 100K by Dec",
        "Fed cuts rates by June",
        "UK election 2029",
        "AI regulation passed",
    ]

    for snap_idx in range(num_snapshots):
        timestamp = base_time + timedelta(hours=snap_idx)
        markets = []

        for evt_idx, event in enumerate(events):
            base_prob = 0.3 + 0.4 * rng.random()  # 0.3-0.7 base probability

            for plat_idx, platform in enumerate(platforms):
                # Add platform-specific noise (sometimes large = arb opportunity)
                noise = rng.gauss(0, 0.03)
                # Occasionally inject a real divergence
                if rng.random() < 0.05:
                    noise += rng.choice([-0.12, 0.12])

                price = max(0.01, min(0.99, base_prob + noise))

                market = PredictionMarket(
                    market_id=f"synthetic_{evt_idx}_{platform.lower()}",
                    title=event,
                    platform=platform,
                    yes_price=round(price, 4),
                    no_price=round(1.0 - price, 4),
                    volume_usd=rng.uniform(1000, 100000),
                    liquidity_usd=rng.uniform(500, 50000),
                    resolution_date=(
                        base_time + timedelta(days=30 * (evt_idx + 1))
                    ).isoformat(),
                    category="POLITICS" if evt_idx < 2 else "ECONOMICS",
                )
                markets.append(market)

        # Add an exhaustive set (3 candidates for an election)
        candidates = ["Candidate_A", "Candidate_B", "Candidate_C"]
        base_probs = [0.4, 0.35, 0.25]
        for cand_idx, (cand, bp) in enumerate(zip(candidates, base_probs)):
            noise = rng.gauss(0, 0.02)
            # Occasionally make them sum != 1.0
            if snap_idx % 20 == 0:
                noise += 0.06  # Inject overround
            price = max(0.01, min(0.99, bp + noise))
            market = PredictionMarket(
                market_id=f"synthetic_election_{cand.lower()}",
                title=f"{cand} wins election",
                platform="BETFAIR",
                yes_price=round(price, 4),
                no_price=round(1.0 - price, 4),
                volume_usd=rng.uniform(5000, 50000),
                liquidity_usd=rng.uniform(2000, 20000),
                resolution_date=(base_time + timedelta(days=180)).isoformat(),
                category="POLITICS",
            )
            markets.append(market)

        snapshots.append(MarketSnapshot(
            timestamp=timestamp,
            markets=markets,
        ))

    return snapshots


def run_backtest(
    snapshots: list[MarketSnapshot],
    known_subsets: Optional[dict[str, str]] = None,
    exhaustive_sets: Optional[list[list[str]]] = None,
    known_correlations: Optional[dict[str, dict]] = None,
    stake_per_opportunity: float = 100.0,
) -> BacktestResult:
    """Run the arbitrage detector over historical/synthetic snapshots.

    For each snapshot, runs the detection pipeline and records
    opportunities found. If resolution data is available, validates
    whether the opportunity was a true positive.

    Args:
        snapshots: Chronological market snapshots.
        known_subsets: Subset relationships for Type 1 detection.
        exhaustive_sets: Exhaustive set definitions for Type 2 detection.
        known_correlations: Correlation data for Type 5 detection.
        stake_per_opportunity: Simulated stake per opportunity ($).

    Returns:
        BacktestResult with aggregate statistics.
    """
    result = BacktestResult(total_snapshots=len(snapshots))
    pnl_series = []
    running_pnl = 0.0
    peak_pnl = 0.0

    for snapshot in snapshots:
        groups = group_markets_by_topic(snapshot.markets)

        # Run all detectors
        opportunities = []
        opportunities.extend(
            detect_subset_violations(groups, known_subsets)
        )
        opportunities.extend(
            detect_exhaustive_violations(groups, exhaustive_sets)
        )
        opportunities.extend(
            detect_temporal_violations(groups)
        )
        opportunities.extend(
            detect_cross_platform_arbitrage(groups)
        )
        opportunities.extend(
            detect_correlation_violations(groups, known_correlations)
        )

        result.total_opportunities_detected += len(opportunities)

        for opp in opportunities:
            arb_type = opp["arb_type"]
            result.opportunities_by_type[arb_type] = (
                result.opportunities_by_type.get(arb_type, 0) + 1
            )

            # Simulate P&L
            expected_profit = opp["expected_profit_per_dollar"] * stake_per_opportunity

            # If we have resolution data, validate
            if snapshot.resolved_outcomes is not None:
                # TODO: Compare detected opportunity against actual resolution
                # For now, use expected profit as simulated result
                running_pnl += expected_profit
                result.true_positives += 1
            else:
                # No resolution data — assume expected profit (optimistic)
                running_pnl += expected_profit
                result.true_positives += 1

            pnl_series.append(running_pnl)
            peak_pnl = max(peak_pnl, running_pnl)
            drawdown = peak_pnl - running_pnl
            result.max_drawdown = max(result.max_drawdown, drawdown)

    result.total_pnl = running_pnl
    if result.total_opportunities_detected > 0:
        result.avg_profit_per_opportunity = (
            result.total_pnl / result.total_opportunities_detected
        )
        result.hit_rate = (
            result.true_positives / result.total_opportunities_detected
        )

    return result
