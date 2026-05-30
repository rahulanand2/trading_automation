"""Master orchestrator tying together all strategy engine components.

Coordinates the strategy library, parser, backtester, selector, executor,
evolver, and harvester into a single coherent pipeline.  Provides a clean
top-level API for the autonomous bot: startup, get_decision, post_session,
shutdown.
"""

from __future__ import annotations

import logging

from strategies.strategy_library import StrategyLibrary, seed_builtin_strategies
from strategies.strategy_parser import StrategyParser
from strategies.strategy_backtester import StrategyBacktester
from strategies.strategy_selector import StrategySelector
from strategies.strategy_executor import StrategyExecutor, ExecutionDecision
from strategies.strategy_evolver import StrategyEvolver
from strategies.strategy_harvester import StrategyHarvester
from strategies.strategy_spec import StrategySpec

log = logging.getLogger("strategy_pipeline")


class StrategyPipeline:
    """Master orchestrator for the strategy engine.

    Wires together library, parser, backtester, selector, executor,
    evolver, and (optionally) harvester.  Provides high-level methods
    for bot integration: startup, get_decision, post_session, shutdown.
    """

    def __init__(
        self,
        db_path: str = "data/strategy_library.db",
        use_harvester: bool = True,
        use_llm: bool = False,
    ) -> None:
        # Core components
        self._library = StrategyLibrary(db_path)
        self._parser = StrategyParser(use_llm=use_llm)
        self._backtester = StrategyBacktester()
        self._selector = StrategySelector(self._library)
        self._executor = StrategyExecutor()
        self._evolver = StrategyEvolver(self._library, self._backtester)

        # Optional harvester
        self._harvester: StrategyHarvester | None = None
        if use_harvester:
            self._harvester = StrategyHarvester(self._library, self._parser)

        # Seed builtin strategies if the library is empty
        if self._library.count() == 0:
            self._seed_library()

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    def startup(
        self,
        pairs: list[str],
        candles_by_pair: dict[str, list[dict]] | None = None,
    ) -> None:
        """Initialise the pipeline for a trading session.

        Args:
            pairs: List of trading pairs to operate on (e.g. ["ETH-USD"]).
            candles_by_pair: Optional dict mapping pair -> list of OHLCV
                candle dicts.  When provided, all active strategies are
                backtested and their stats updated.
        """
        # Ensure library is seeded
        if self._library.count() == 0:
            self._seed_library()

        # Backtest all active strategies if candle data is available
        if candles_by_pair:
            active = self._library.get_all(status="active")
            log.info(
                "Backtesting %d active strategies across %d pairs",
                len(active),
                len(candles_by_pair),
            )
            for spec in active:
                for pair, candles in candles_by_pair.items():
                    if not candles:
                        continue
                    try:
                        result = self._backtester.backtest(spec, candles)
                        self._library.update_stats(
                            spec.id,
                            sharpe=result.get("sharpe", 0.0),
                            wr=result.get("win_rate", 0.0),
                        )
                    except Exception:
                        log.exception(
                            "Backtest failed for strategy %r on %s",
                            spec.name,
                            pair,
                        )

        # Start the harvester background thread (if enabled)
        if self._harvester is not None:
            self._harvester.start()

        # Log startup summary
        active_count = len(self._library.get_all(status="active"))
        log.info(
            "StrategyPipeline startup complete: %d active strategies, "
            "%d pairs, harvester=%s",
            active_count,
            len(pairs),
            "running" if self._harvester is not None else "disabled",
        )

    # ------------------------------------------------------------------
    # Decision
    # ------------------------------------------------------------------

    def get_decision(
        self,
        pair: str,
        regime: str,
        snap,
        direction: int = 0,
    ) -> tuple[ExecutionDecision | None, str]:
        """Get a trading decision for the current market context.

        Args:
            pair: Trading pair (e.g. "ETH-USD").
            regime: Current market regime (e.g. "BULL_TREND").
            snap: IndicatorSnapshot from market.technical_suite.
            direction: 1 for long-only, -1 for short-only, 0 for any.

        Returns:
            Tuple of (ExecutionDecision or None, strategy_name).
            If no strategy is found, returns (None, "no_strategy").
            The decision may have should_enter=False if the strategy
            evaluated but conditions were not met.
        """
        # Use selector to pick the best strategy for this context
        spec = self._selector.select(pair, regime, direction)

        if spec is None:
            return (None, "no_strategy")

        # Use executor to evaluate the selected strategy against the snapshot
        decision = self._executor.evaluate(spec, snap)

        return (decision, spec.name)

    # ------------------------------------------------------------------
    # Post-session
    # ------------------------------------------------------------------

    def post_session(
        self,
        session_results: list[dict],
        candles: list[dict] | None = None,
    ) -> None:
        """Run post-session updates: learning, evolution, and pruning.

        Args:
            session_results: List of trade result dicts from the session.
            candles: Optional candle data for evolving strategies via
                backtesting mutated variants.
        """
        self._evolver.post_session_update(session_results)
        self._evolver.evolve_top_strategies(candles)
        self._evolver.prune_stale()

        # Stop harvester if it was running
        if self._harvester is not None:
            self._harvester.stop()

        log.info("Post-session processing complete")

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Clean up all resources."""
        if self._harvester is not None:
            self._harvester.stop()
        self._library.close()
        log.info("StrategyPipeline shut down")

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        """Return combined statistics from all pipeline components.

        Returns:
            Dict with library_count, selector stats, evolver stats,
            and harvester stats.
        """
        result: dict = {
            "library_count": self._library.count(),
            "selector": self._selector.stats(),
            "evolver": self._evolver.stats(),
        }

        if self._harvester is not None:
            result["harvester"] = self._harvester.stats()
        else:
            result["harvester"] = None

        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _seed_library(self) -> None:
        """Seed the library with built-in strategies."""
        builtins = seed_builtin_strategies()
        for spec in builtins:
            self._library.save(spec, status="active")
        log.info("Seeded %d built-in strategies into the library", len(builtins))
