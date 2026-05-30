"""
GARCH(1,1) volatility forecaster.
Fits on log returns and forecasts next N-period conditional variance.
Used for: dynamic stop sizing, identifying breakout setups.

Install: pip install arch --break-system-packages
"""
import logging
import math
from pathlib import Path
import numpy as np

log = logging.getLogger("garch_model")

MODELS_DIR = Path("models")
GARCH_AVAILABLE = False
try:
    from arch import arch_model
    GARCH_AVAILABLE = True
except ImportError:
    pass


class GARCHForecaster:
    """
    GARCH(1,1) model per pair.
    Refit on every call (fast: <50ms for 500 observations).
    No persistent model needed.
    """

    MIN_OBS = 100
    FORECAST_H = 6

    def __init__(self, pair: str):
        self.pair = pair
        self._last_result = None

    def fit_and_forecast(self, candles: list) -> dict:
        """
        Fit GARCH(1,1) and forecast next 6-candle volatility.

        Returns:
          forecast_vol_pct:    hourly vol forecast (percentage)
          vol_regime:          "LOW" / "NORMAL" / "HIGH" / "EXTREME"
          stop_multiplier:     suggested ATR multiplier for stops
          size_factor:         position size adjustment
          trade_recommendation:"PROCEED" / "REDUCE_SIZE" / "AVOID"
        """
        if not GARCH_AVAILABLE:
            return self._fallback()

        if len(candles) < self.MIN_OBS:
            return self._fallback()

        closes = [float(c["close"]) for c in candles]
        returns = [
            100 * math.log(closes[i] / closes[i - 1])
            for i in range(1, len(closes))
            if closes[i - 1] > 0 and closes[i] > 0
        ]

        if len(returns) < self.MIN_OBS:
            return self._fallback()

        try:
            returns_arr = np.array(returns[-500:])

            am = arch_model(returns_arr, vol="Garch", p=1, q=1, dist="normal", rescale=False)
            res = am.fit(disp="off", show_warning=False, options={"maxiter": 200})

            forecasts = res.forecast(horizon=self.FORECAST_H, reindex=False)
            var_h = forecasts.variance.values[-1]
            vol_h = np.sqrt(var_h)
            avg_vol = float(np.mean(vol_h))

            recent_vol = float(np.std(returns[-24:])) if len(returns) >= 24 else avg_vol

            hist_vol = float(np.std(returns))
            if avg_vol < hist_vol * 0.6:
                regime = "LOW"
            elif avg_vol < hist_vol * 1.3:
                regime = "NORMAL"
            elif avg_vol < hist_vol * 2.0:
                regime = "HIGH"
            else:
                regime = "EXTREME"

            stop_mult = {"LOW": 1.2, "NORMAL": 1.5, "HIGH": 2.0, "EXTREME": 2.5}[regime]
            size_factor = {"LOW": 1.2, "NORMAL": 1.0, "HIGH": 0.7, "EXTREME": 0.3}[regime]
            rec = {"LOW": "PROCEED", "NORMAL": "PROCEED", "HIGH": "REDUCE_SIZE", "EXTREME": "AVOID"}[regime]

            self._last_result = {
                "forecast_vol_pct": round(avg_vol, 4),
                "vol_regime": regime,
                "stop_multiplier": stop_mult,
                "size_factor": size_factor,
                "trade_recommendation": rec,
                "current_vol_pct": round(recent_vol, 4),
                "forecast_vs_current": round(avg_vol / recent_vol, 2) if recent_vol > 0 else 1.0,
                "model": "GARCH",
            }
            return self._last_result

        except Exception as e:
            log.debug(f"GARCH {self.pair}: fit failed: {e}")
            return self._fallback()

    def _fallback(self):
        return {
            "forecast_vol_pct": 0.0,
            "vol_regime": "NORMAL",
            "stop_multiplier": 1.5,
            "size_factor": 1.0,
            "trade_recommendation": "PROCEED",
            "current_vol_pct": 0.0,
            "forecast_vs_current": 1.0,
            "model": "GARCH_FALLBACK",
        }
