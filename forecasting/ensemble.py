"""
Multi-model ensemble -- combines LSTM + TFT + XGBoost + GARCH.

ForecastSignal output:
  ENTRY_BOOST:  3/4 models agree -> increase position size by 1.2-1.5x
  ENTRY_BLOCK:  Models predict opposite direction to TA entry -> REJECT TRADE
  EXIT_EARLY:   Models forecast significant move against open position
  HOLD:         Models split or low confidence -> proceed with standard sizing
  SKIP:         GARCH says EXTREME volatility -> don't enter

Weight update: Every 24h, compare model forecasts vs actual price.
  Models that were correct  -> weight += 0.01 (max 0.5 per model)
  Models that were wrong    -> weight -= 0.005 (min 0.1 per model)
  Weights normalised to sum to 0.9 (GARCH gets 0.1 fixed).
"""

import logging
import time
import threading
import json
from dataclasses import dataclass, field
from pathlib import Path

from forecasting.lstm_model import LSTMForecaster
from forecasting.tft_model import TFTForecaster
from forecasting.xgboost_model import XGBoostForecaster
from forecasting.garch_model import GARCHForecaster

log = logging.getLogger("forecast_ensemble")

WEIGHTS_FILE = Path("data/model_weights.json")

DEFAULT_WEIGHTS = {"LSTM": 0.30, "TFT": 0.35, "XGBoost": 0.25, "GARCH": 0.10}

ENTRY_BOOST_MIN_AGREEMENT = 3
ENTRY_BLOCK_MIN_DISAGREEMENT = 2


@dataclass
class ForecastSignal:
    signal: str = "HOLD"             # ENTRY_BOOST / ENTRY_BLOCK / EXIT_EARLY / HOLD / SKIP
    direction: str = "FLAT"          # UP / DOWN / FLAT
    confidence: float = 0.0          # 0-1
    size_factor: float = 1.0         # Multiply position size by this
    stop_multiplier: float = 1.5     # ATR multiplier for stop sizing
    reason: str = ""                 # Human-readable explanation
    model_votes: dict = field(default_factory=dict)
    garch_regime: str = "NORMAL"
    p10: float = 0.0                 # TFT 10th percentile return
    p50: float = 0.0                 # TFT median return
    p90: float = 0.0                 # TFT 90th percentile return


class ForecastEnsemble:
    """
    Manages all 4 forecasters per pair and produces ForecastSignal.

    Usage:
        ensemble = ForecastEnsemble(store)
        ensemble.ensure_trained("AKT-USD", candles)
        signal = ensemble.forecast("AKT-USD", candles, ta_direction=1)
    """

    RETRAIN_INTERVAL_H = 24
    MIN_CANDLES_TRAIN = 300

    def __init__(self, historical_store):
        self._store = historical_store
        self._models: dict[str, dict] = {}
        self._weights = self._load_weights()
        self._last_trained: dict[str, float] = {}
        self._lock = threading.Lock()

    def ensure_trained(self, pair: str, candles: list):
        """
        Check if models need training/retraining. If so, train in background.
        """
        last = self._last_trained.get(pair, 0)
        elapsed_h = (time.time() - last) / 3600

        if elapsed_h < self.RETRAIN_INTERVAL_H and pair in self._models:
            return

        if len(candles) < self.MIN_CANDLES_TRAIN:
            log.debug(f"Ensemble: {pair} needs {self.MIN_CANDLES_TRAIN} candles to train (has {len(candles)})")
            return

        threading.Thread(
            target=self._train_pair,
            args=(pair, candles),
            daemon=True,
            name=f"train_{pair}",
        ).start()

    def _train_pair(self, pair: str, candles: list):
        log.info(f"Ensemble: training models for {pair} ({len(candles)} candles)")
        with self._lock:
            if pair not in self._models:
                self._models[pair] = {
                    "lstm": LSTMForecaster(pair),
                    "tft": TFTForecaster(pair),
                    "xgb": XGBoostForecaster(pair),
                    "garch": GARCHForecaster(pair),
                }

        models = self._models[pair]

        for name, m in [("LSTM", models["lstm"]),
                        ("TFT", models["tft"]),
                        ("XGB", models["xgb"])]:
            try:
                r = m.train(candles)
                log.info(f"  {name} {pair}: {r}")
            except Exception as e:
                log.error(f"  {name} {pair} training error: {e}")

        self._last_trained[pair] = time.time()
        log.info(f"Ensemble: training complete for {pair}")

    def forecast(self, pair: str, candles: list,
                 ta_direction: int = 0) -> ForecastSignal:
        """
        Generate ensemble forecast signal.

        Args:
            pair:         e.g. "AKT-USD"
            candles:      recent OHLCV candles (last 100+ recommended)
            ta_direction: +1 = TA wants LONG, -1 = TA wants SHORT, 0 = unknown
        """
        if pair not in self._models:
            self._models[pair] = {
                "lstm": LSTMForecaster(pair),
                "tft": TFTForecaster(pair),
                "xgb": XGBoostForecaster(pair),
                "garch": GARCHForecaster(pair),
            }

        m = self._models[pair]

        # Get all predictions
        lstm_pred = m["lstm"].predict(candles)
        tft_pred = m["tft"].predict(candles)
        xgb_pred = m["xgb"].predict(candles)
        garch_pred = m["garch"].fit_and_forecast(candles)

        # GARCH check first
        if garch_pred["vol_regime"] == "EXTREME":
            return ForecastSignal(
                signal="SKIP",
                direction="FLAT",
                confidence=0.0,
                size_factor=0.0,
                stop_multiplier=2.5,
                reason="GARCH: EXTREME volatility forecast, do not trade",
                garch_regime="EXTREME",
                model_votes={"GARCH": "EXTREME_VOL"},
            )

        # Directional consensus (LSTM + TFT + XGBoost)
        dir_map = {"UP": 1, "DOWN": -1, "FLAT": 0}
        weights = self._weights

        weighted_score = 0.0
        votes = {}

        for name, pred in [("LSTM", lstm_pred), ("TFT", tft_pred), ("XGB", xgb_pred)]:
            d = pred["direction"]
            w = weights.get(name, 0.33)
            score = dir_map.get(d, 0) * pred.get("confidence", 0.5) * w
            weighted_score += score
            votes[name] = d

        votes["GARCH"] = garch_pred["vol_regime"]

        if ta_direction != 0:
            ta_dir_str = "UP" if ta_direction == 1 else "DOWN"
            ta_opp_str = "DOWN" if ta_direction == 1 else "UP"
            models_agree = sum(
                1 for n, d in votes.items()
                if n != "GARCH" and d == ta_dir_str
            )
            models_oppose = sum(
                1 for n, d in votes.items()
                if n != "GARCH" and d == ta_opp_str
            )
        else:
            models_agree = 0
            models_oppose = 0

        # Determine signal
        dir_weight_sum = weights.get("LSTM", 0.3) + weights.get("TFT", 0.35) + weights.get("XGBoost", 0.25)
        confidence = min(1.0, abs(weighted_score) / dir_weight_sum) if dir_weight_sum > 0 else 0

        if ta_direction != 0 and models_oppose >= ENTRY_BLOCK_MIN_DISAGREEMENT:
            signal = "ENTRY_BLOCK"
            reason = (
                f"FORECAST BLOCK: {models_oppose}/3 models predict "
                f"{'DOWN' if ta_direction == 1 else 'UP'} while TA wants "
                f"{'LONG' if ta_direction == 1 else 'SHORT'}. "
                f"LSTM={votes['LSTM']} TFT={votes['TFT']} XGB={votes['XGB']}"
            )
            size_factor = 0.0

        elif ta_direction != 0 and models_agree == 3:
            signal = "ENTRY_BOOST"
            size_factor = 1.5
            reason = (
                f"FORECAST BOOST: All 3 models align with TA "
                f"{'LONG' if ta_direction == 1 else 'SHORT'} "
                f"(LSTM={votes['LSTM']}, TFT={votes['TFT']}, XGB={votes['XGB']}, "
                f"conf={confidence:.2f})"
            )

        elif ta_direction != 0 and models_agree == 2:
            signal = "ENTRY_BOOST"
            size_factor = 1.2
            reason = (
                f"FORECAST MILD BOOST: 2/3 models align with TA direction "
                f"(LSTM={votes['LSTM']}, TFT={votes['TFT']}, XGB={votes['XGB']})"
            )

        else:
            signal = "HOLD"
            size_factor = 1.0
            reason = (
                f"FORECAST NEUTRAL: split or inconclusive "
                f"(LSTM={votes['LSTM']}, TFT={votes['TFT']}, XGB={votes['XGB']}, "
                f"score={weighted_score:.2f})"
            )

        # Consensus direction
        if weighted_score > 0.1:
            consensus_dir = "UP"
        elif weighted_score < -0.1:
            consensus_dir = "DOWN"
        else:
            consensus_dir = "FLAT"

        return ForecastSignal(
            signal=signal,
            direction=consensus_dir,
            confidence=round(confidence, 3),
            size_factor=size_factor,
            stop_multiplier=garch_pred["stop_multiplier"],
            reason=reason,
            model_votes=votes,
            garch_regime=garch_pred["vol_regime"],
            p10=tft_pred.get("p10", 0),
            p50=tft_pred.get("p50", 0),
            p90=tft_pred.get("p90", 0),
        )

    def forecast_for_exit(self, pair: str, candles: list,
                          open_direction: int) -> ForecastSignal:
        """
        Called by IntelligentExitManager to check if forecasts support early exit.
        """
        signal = self.forecast(pair, candles, ta_direction=open_direction)
        if signal.signal == "ENTRY_BLOCK":
            signal.signal = "EXIT_EARLY"
            signal.reason = f"EXIT_EARLY via forecast: {signal.reason}"
        return signal

    def update_weights(self, pair: str, actual_return: float,
                       lstm_pred: str, tft_pred: str, xgb_pred: str):
        """
        Update model weights based on prediction accuracy.
        Called after each candle close following a prediction.
        """
        actual_dir = "UP" if actual_return > 0.002 else ("DOWN" if actual_return < -0.002 else "FLAT")

        updates = {
            "LSTM": lstm_pred == actual_dir,
            "TFT": tft_pred == actual_dir,
            "XGBoost": xgb_pred == actual_dir,
        }

        for name, correct in updates.items():
            if correct:
                self._weights[name] = min(0.5, self._weights.get(name, 0.33) + 0.01)
            else:
                self._weights[name] = max(0.1, self._weights.get(name, 0.33) - 0.005)

        dir_total = sum(self._weights[k] for k in ("LSTM", "TFT", "XGBoost"))
        if dir_total > 0:
            for k in ("LSTM", "TFT", "XGBoost"):
                self._weights[k] = round(self._weights[k] / dir_total * 0.9, 3)

        self._save_weights()

    def get_weights(self) -> dict:
        """Return current model weights (for dashboard)."""
        return dict(self._weights)

    def _load_weights(self) -> dict:
        if WEIGHTS_FILE.exists():
            try:
                with open(WEIGHTS_FILE) as f:
                    return json.load(f)
            except Exception:
                pass
        return DEFAULT_WEIGHTS.copy()

    def _save_weights(self):
        WEIGHTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(WEIGHTS_FILE, "w") as f:
            json.dump(self._weights, f, indent=2)
