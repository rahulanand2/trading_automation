"""Dynamic correlation matrix — tracks rolling correlations between all active pairs.

Replaces the hardcoded BTC/ETH correlation check in risk/manager.py with a
generalised correlation filter that works across ALL trading pairs.

Usage:
    corr = CorrelationMatrix(window=48)  # 48-hour rolling window
    corr.update("BTC-USD", 65000.0)
    corr.update("ETH-USD", 3200.0)
    ...
    # Check if a new position would create correlated exposure
    blocked, reason = corr.check_entry("SOL-USD", open_pairs=["BTC-USD", "ETH-USD"])
"""
from __future__ import annotations

import logging
import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass

log = logging.getLogger("correlation_matrix")


@dataclass
class CorrelationResult:
    """Result of a correlation check."""
    blocked: bool = False
    correlated_with: str = ""
    correlation: float = 0.0
    reason: str = ""


class CorrelationMatrix:
    """Tracks rolling price correlations between all pairs."""

    def __init__(
        self,
        window: int = 48,            # Number of observations for rolling correlation
        block_threshold: float = 0.85, # Block entry if correlation > this
        warn_threshold: float = 0.70,  # Warn if correlation > this
        min_observations: int = 20,    # Minimum observations before calculating
        max_correlated_positions: int = 2,  # Max positions from correlated cluster
    ) -> None:
        self._window = window
        self._block_threshold = block_threshold
        self._warn_threshold = warn_threshold
        self._min_obs = min_observations
        self._max_corr_pos = max_correlated_positions
        # Price history per pair: deque of (timestamp_or_index, price)
        self._prices: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self._tick_count = 0
        # Cache: recalculated periodically
        self._corr_cache: dict[tuple[str, str], float] = {}
        self._cache_tick: int = 0

    def update(self, pair: str, price: float) -> None:
        """Record a new price observation for a pair."""
        if price <= 0:
            return
        self._prices[pair].append(price)
        self._tick_count += 1

    def _log_returns(self, pair: str) -> np.ndarray | None:
        """Calculate log returns for a pair."""
        prices = list(self._prices.get(pair, []))
        if len(prices) < self._min_obs:
            return None
        arr = np.array(prices)
        returns = np.diff(np.log(arr))
        return returns

    def correlation(self, pair_a: str, pair_b: str) -> float | None:
        """Calculate Pearson correlation between two pairs' log returns."""
        # Check cache first (refresh every 10 ticks)
        cache_key = (min(pair_a, pair_b), max(pair_a, pair_b))
        if self._tick_count - self._cache_tick < 10 and cache_key in self._corr_cache:
            return self._corr_cache[cache_key]

        ret_a = self._log_returns(pair_a)
        ret_b = self._log_returns(pair_b)
        if ret_a is None or ret_b is None:
            return None

        # Align lengths (use shortest)
        min_len = min(len(ret_a), len(ret_b))
        if min_len < self._min_obs - 1:
            return None
        a = ret_a[-min_len:]
        b = ret_b[-min_len:]

        # Pearson correlation
        if np.std(a) == 0 or np.std(b) == 0:
            return 0.0
        corr = float(np.corrcoef(a, b)[0, 1])
        self._corr_cache[cache_key] = corr
        return corr

    def check_entry(
        self, candidate_pair: str, open_pairs: list[str]
    ) -> CorrelationResult:
        """Check if entering candidate_pair would create dangerous correlated exposure.

        Args:
            candidate_pair: The pair we want to open a position on.
            open_pairs: List of pairs we already have open positions on.

        Returns:
            CorrelationResult with blocked flag and details.
        """
        if not open_pairs:
            return CorrelationResult()

        # Extract base currency for quick same-base check
        candidate_base = candidate_pair.split("-")[0] if "-" in candidate_pair else ""

        highly_correlated = []
        for open_pair in open_pairs:
            # Same base currency is automatically correlated
            open_base = open_pair.split("-")[0] if "-" in open_pair else ""
            if candidate_base and candidate_base == open_base:
                return CorrelationResult(
                    blocked=True,
                    correlated_with=open_pair,
                    correlation=1.0,
                    reason=f"Same base currency: {candidate_base}",
                )

            corr = self.correlation(candidate_pair, open_pair)
            if corr is not None and abs(corr) >= self._block_threshold:
                highly_correlated.append((open_pair, corr))

        if len(highly_correlated) >= self._max_corr_pos:
            worst = max(highly_correlated, key=lambda x: abs(x[1]))
            return CorrelationResult(
                blocked=True,
                correlated_with=worst[0],
                correlation=worst[1],
                reason=f"Correlated cluster: {len(highly_correlated)} pairs above {self._block_threshold:.0%}",
            )

        if highly_correlated:
            worst = max(highly_correlated, key=lambda x: abs(x[1]))
            if abs(worst[1]) >= self._block_threshold:
                return CorrelationResult(
                    blocked=True,
                    correlated_with=worst[0],
                    correlation=worst[1],
                    reason=f"High correlation {worst[1]:.2f} with {worst[0]}",
                )

        return CorrelationResult()

    def get_matrix(self, pairs: list[str] | None = None) -> dict[str, dict[str, float]]:
        """Get full correlation matrix for specified pairs (or all tracked pairs).

        Returns:
            Nested dict: matrix[pair_a][pair_b] = correlation
        """
        if pairs is None:
            pairs = [p for p in self._prices if len(self._prices[p]) >= self._min_obs]

        matrix = {}
        for a in pairs:
            matrix[a] = {}
            for b in pairs:
                if a == b:
                    matrix[a][b] = 1.0
                else:
                    corr = self.correlation(a, b)
                    matrix[a][b] = corr if corr is not None else 0.0
        self._cache_tick = self._tick_count
        return matrix

    def concentration_risk(self, open_pairs: list[str]) -> float:
        """Calculate portfolio concentration risk score (0-1).

        High score = many correlated positions = high concentration risk.
        """
        if len(open_pairs) < 2:
            return 0.0

        corrs = []
        for i, a in enumerate(open_pairs):
            for b in open_pairs[i + 1:]:
                corr = self.correlation(a, b)
                if corr is not None:
                    corrs.append(abs(corr))

        if not corrs:
            return 0.0
        return float(np.mean(corrs))

    def summary(self) -> dict:
        """Return current state summary."""
        tracked = [p for p in self._prices if len(self._prices[p]) >= self._min_obs]
        return {
            "tracked_pairs": len(tracked),
            "total_pairs": len(self._prices),
            "cached_correlations": len(self._corr_cache),
            "observations_per_pair": {
                p: len(self._prices[p]) for p in list(self._prices)[:10]
            },
        }
