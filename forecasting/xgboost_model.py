"""
XGBoost tabular classifier.
Fastest model in the ensemble -- <1ms inference on CPU.
Uses all 34 TA features directly without sequential modeling.
Best for: entry/exit signal probability at moment of trigger.

Install: pip install xgboost scikit-learn --break-system-packages
"""
import logging
import pickle
from pathlib import Path
from typing import Optional
import numpy as np

log = logging.getLogger("xgboost_model")

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

XGB_AVAILABLE = False
try:
    import xgboost as xgb
    from sklearn.preprocessing import RobustScaler
    XGB_AVAILABLE = True
except ImportError:
    pass

DOWN_THRESHOLD = -0.003
UP_THRESHOLD = +0.003


class XGBoostForecaster:
    """
    XGBoost direction classifier -- per pair.
    Uses current-timestep feature vector (no sequence needed).
    Trains in ~5 seconds even on 2000 rows.
    """

    MIN_TRAIN = 200

    def __init__(self, pair: str):
        self.pair = pair
        self._model = None
        self._scaler = None
        self._feature_cols = None
        self._model_path = MODELS_DIR / f"xgb_{pair.replace('-', '_')}.pkl"

        if XGB_AVAILABLE:
            self._load()

    def train(self, candles: list) -> dict:
        if not XGB_AVAILABLE:
            return {"error": "xgboost not installed. Run: pip install xgboost scikit-learn --break-system-packages"}

        from forecasting.feature_builder import build_features, FEATURE_COLUMNS

        df = build_features(candles, include_targets=True).dropna(subset=["target_ret_3"])
        feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]

        if len(df) < self.MIN_TRAIN:
            return {"error": f"Need {self.MIN_TRAIN} rows, got {len(df)}"}

        X = df[feature_cols].values.astype(np.float32)
        y = df["target_ret_3"].apply(
            lambda r: 0 if r < DOWN_THRESHOLD else (2 if r > UP_THRESHOLD else 1)
        ).values

        scaler = RobustScaler()
        X_norm = scaler.fit_transform(X)

        split = int(len(X_norm) * 0.8)
        X_tr, X_v = X_norm[:split], X_norm[split:]
        y_tr, y_v = y[:split], y[split:]

        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="mlogloss",
            n_jobs=-1,
            early_stopping_rounds=20,
            verbosity=0,
        )
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_v, y_v)],
            verbose=False,
        )

        preds = model.predict(X_v)
        acc = float((preds == y_v).mean())
        n_down = int((y == 0).sum())
        n_flat = int((y == 1).sum())
        n_up = int((y == 2).sum())

        self._model = model
        self._scaler = scaler
        self._feature_cols = feature_cols
        with open(str(self._model_path), "wb") as f:
            pickle.dump({"model": model, "scaler": scaler, "features": feature_cols}, f)

        importances = dict(zip(feature_cols, model.feature_importances_))
        top5 = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:5]

        log.info(
            f"XGB {self.pair}: trained on {len(df)} rows, val_acc={acc:.2%} "
            f"(DOWN={n_down}, FLAT={n_flat}, UP={n_up})\n"
            f"  Top features: {top5}"
        )
        return {"val_accuracy": acc, "rows": len(df), "top_features": top5}

    def predict(self, candles: list) -> dict:
        if not XGB_AVAILABLE or self._model is None:
            return self._fallback()

        from forecasting.feature_builder import get_live_feature_vector

        fv = get_live_feature_vector(candles)
        if fv is None:
            return self._fallback()

        fv_norm = self._scaler.transform(fv.reshape(1, -1))

        probs = self._model.predict_proba(fv_norm)[0]
        cls = np.argmax(probs)
        direction = ["DOWN", "FLAT", "UP"][cls]
        confidence = float(probs[cls])

        return {
            "direction": direction,
            "confidence": confidence,
            "probabilities": {"DOWN": float(probs[0]), "FLAT": float(probs[1]), "UP": float(probs[2])},
            "model": "XGBoost",
        }

    def _load(self):
        if self._model_path.exists():
            try:
                with open(str(self._model_path), "rb") as f:
                    d = pickle.load(f)
                self._model = d["model"]
                self._scaler = d["scaler"]
                self._feature_cols = d.get("features")
                log.info(f"XGB {self.pair}: loaded from {self._model_path}")
            except Exception as e:
                log.warning(f"XGB {self.pair}: load failed: {e}")

    def is_trained(self) -> bool:
        return self._model is not None

    def _fallback(self) -> dict:
        return {
            "direction": "FLAT",
            "confidence": 0.0,
            "probabilities": {"DOWN": 0.33, "FLAT": 0.34, "UP": 0.33},
            "model": "XGB_FALLBACK",
        }
