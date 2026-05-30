"""
Temporal Fusion Transformer for multi-horizon crypto price forecasting.

Based on: Lim et al. 2020 (Google), validated on crypto by Penmetsa & Vemula 2025.
Best 2025 benchmark performance for 3-12 step horizon predictions.

Library: pytorch-forecasting
Install: pip install pytorch-forecasting lightning --break-system-packages

Key outputs:
  - Forecast 3 and 6 candles ahead with 10/50/90 percentiles
  - Variable importance: which features the model attended to most
  - Quantile forecast range -> feeds into dynamic stop sizing

Per-pair models: models/tft_{pair}/
Retrain: every 24h if >500 new candles since last training
"""

import logging
from pathlib import Path
from typing import Optional
import numpy as np

log = logging.getLogger("tft_model")

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

TFT_AVAILABLE = False
try:
    import pytorch_forecasting
    import lightning
    TFT_AVAILABLE = True
except ImportError:
    pass


class TFTForecaster:
    """
    Temporal Fusion Transformer forecaster.

    If pytorch-forecasting is not installed, gracefully degrades to FLAT.
    Install: pip install pytorch-forecasting lightning --break-system-packages
    """

    MAX_ENCODER_LEN = 72
    MAX_PRED_LEN = 6
    MIN_TRAIN_ROWS = 500

    def __init__(self, pair: str):
        self.pair = pair
        self._tft = None
        self._trainer = None
        self._model_dir = MODELS_DIR / f"tft_{pair.replace('-', '_')}"

        if TFT_AVAILABLE:
            self._load()

    def train(self, candles: list) -> dict:
        if not TFT_AVAILABLE:
            return {"error": "pytorch-forecasting not installed. Run: pip install pytorch-forecasting lightning --break-system-packages"}

        from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
        from pytorch_forecasting.metrics import QuantileLoss
        from forecasting.feature_builder import build_features, FEATURE_COLUMNS
        import lightning as L
        import pandas as pd
        import torch

        if len(candles) < self.MIN_TRAIN_ROWS + self.MAX_ENCODER_LEN + self.MAX_PRED_LEN + 10:
            return {"error": "Insufficient candles for TFT training"}

        df = build_features(candles, include_targets=True).dropna()
        if len(df) < self.MIN_TRAIN_ROWS:
            return {"error": f"Need {self.MIN_TRAIN_ROWS} feature rows, got {len(df)}"}

        df = df.reset_index(drop=True)
        df["time_idx"] = range(len(df))
        df["pair"] = self.pair
        df["target"] = df["target_ret_3"].fillna(0)

        feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]

        time_known = ["time_idx"] + [c for c in feature_cols if "hour" in c or "dow" in c]
        time_unknown = [c for c in feature_cols if c not in time_known]

        training = TimeSeriesDataSet(
            df[df["time_idx"] <= int(len(df) * 0.8)],
            time_idx="time_idx",
            target="target",
            group_ids=["pair"],
            max_encoder_length=self.MAX_ENCODER_LEN,
            max_prediction_length=self.MAX_PRED_LEN,
            time_varying_known_reals=time_known,
            time_varying_unknown_reals=time_unknown,
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
        )

        validation = TimeSeriesDataSet.from_dataset(
            training, df, predict=True, stop_randomization=True
        )

        train_dl = training.to_dataloader(train=True, batch_size=64, num_workers=0)
        val_dl = validation.to_dataloader(train=False, batch_size=128, num_workers=0)

        tft = TemporalFusionTransformer.from_dataset(
            training,
            learning_rate=0.001,
            hidden_size=32,
            attention_head_size=2,
            dropout=0.1,
            hidden_continuous_size=16,
            output_size=7,
            loss=QuantileLoss(),
            reduce_on_plateau_patience=3,
        )

        trainer = L.Trainer(
            max_epochs=30,
            gradient_clip_val=0.1,
            enable_model_summary=False,
            enable_progress_bar=False,
            accelerator="auto",
        )
        trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)

        self._tft = tft
        self._trainer = trainer
        self._model_dir.mkdir(exist_ok=True)
        trainer.save_checkpoint(str(self._model_dir / "tft.ckpt"))

        val_preds = tft.predict(val_dl, mode="prediction", return_x=False)
        val_targets = torch.cat([y[0] for x, y in val_dl])
        mae = float((val_preds.median(dim=-1).values - val_targets).abs().mean())

        log.info(f"TFT {self.pair}: trained, val_MAE={mae:.6f}")
        return {"val_mae": mae, "rows": len(df)}

    def predict(self, candles: list) -> dict:
        """
        Multi-horizon forecast with confidence intervals.
        Returns: direction, confidence, p10, p50, p90
        """
        if not TFT_AVAILABLE or self._tft is None:
            return self._fallback()

        try:
            from forecasting.feature_builder import build_features, FEATURE_COLUMNS
            import pandas as pd
            import torch

            df = build_features(candles, include_targets=False)
            if len(df) < self.MAX_ENCODER_LEN + 5:
                return self._fallback()

            df = df.reset_index(drop=True)
            df["time_idx"] = range(len(df))
            df["pair"] = self.pair
            df["target"] = 0.0

            from pytorch_forecasting import TimeSeriesDataSet

            df_inf = df.tail(self.MAX_ENCODER_LEN + self.MAX_PRED_LEN + 2).copy()
            ds = TimeSeriesDataSet.from_dataset(self._tft.hparams, df_inf, predict=True)
            dl = ds.to_dataloader(train=False, batch_size=1, num_workers=0)

            raw_preds = self._tft.predict(dl, mode="raw")
            quantiles = raw_preds["prediction"][0]
            q10 = float(quantiles[2, 1])
            q50 = float(quantiles[2, 3])
            q90 = float(quantiles[2, 5])

            interval_width = abs(q90 - q10)
            base_width = abs(q50) + 1e-8
            confidence = max(0, min(1, 1 - interval_width / (base_width * 10)))

            if q50 > 0.003:
                direction = "UP"
            elif q50 < -0.003:
                direction = "DOWN"
            else:
                direction = "FLAT"

            return {
                "direction": direction,
                "confidence": confidence,
                "p10": q10,
                "p50": q50,
                "p90": q90,
                "model": "TFT",
            }
        except Exception as e:
            log.debug(f"TFT predict error {self.pair}: {e}")
            return self._fallback()

    def _load(self):
        ckpt = self._model_dir / "tft.ckpt"
        if ckpt.exists():
            try:
                from pytorch_forecasting import TemporalFusionTransformer
                self._tft = TemporalFusionTransformer.load_from_checkpoint(str(ckpt))
                self._tft.eval()
                log.info(f"TFT {self.pair}: loaded from checkpoint")
            except Exception as e:
                log.warning(f"TFT {self.pair}: load failed: {e}")

    def is_trained(self) -> bool:
        return self._tft is not None

    def _fallback(self) -> dict:
        return {
            "direction": "FLAT",
            "confidence": 0.0,
            "p10": 0,
            "p50": 0,
            "p90": 0,
            "model": "TFT_FALLBACK",
        }
