"""
CandleWriter -- called whenever DynamicCandleManager closes a candle.
Persists it to SQLite immediately. Also triggers model retraining check.
"""
import logging
from data.historical_store import HistoricalStore

log = logging.getLogger("candle_writer")


class CandleWriter:
    """
    Wires DynamicCandleManager candle completions into HistoricalStore.

    Usage:
        writer = CandleWriter(store=hist_store, ensemble=forecast_ensemble)
        # In DynamicCandleManager on_candle_close callback:
        writer.on_candle_closed(pair, candle_dict, granularity)
    """

    RETRAIN_EVERY_N = 500

    def __init__(self, store: HistoricalStore, ensemble=None):
        self._store = store
        self._ensemble = ensemble
        self._new_counts: dict[str, int] = {}

    def on_candle_closed(self, pair: str, candle: dict, granularity: str = "ONE_HOUR"):
        """
        Called by DynamicCandleManager when a candle closes.
        Persists to DB and checks if models need retraining.
        """
        inserted = self._store.insert_candles(pair, [candle], granularity)
        if inserted > 0:
            self._new_counts[pair] = self._new_counts.get(pair, 0) + 1

        if self._ensemble and self._new_counts.get(pair, 0) >= self.RETRAIN_EVERY_N:
            self._new_counts[pair] = 0
            candles = self._store.get_candles(pair, granularity, limit=2000)
            if candles:
                log.info(f"CandleWriter: triggering model retrain for {pair} ({len(candles)} candles in DB)")
                self._ensemble.ensure_trained(pair, candles)
