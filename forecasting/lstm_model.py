"""
LSTM model for short-term price direction prediction.

Architecture:
  Input:  (batch, seq_len=48, n_features=34)
  LSTM:   2 layers, hidden=128, dropout=0.2
  Output: 3-class softmax (DOWN / FLAT / UP) for next 3 candles

Per-pair models: each pair gets its own model checkpoint.
  Saved to: models/lstm_{pair}.pt
  Retrained: every 24h or when >500 new candles available

Inference: <5ms on CPU. No GPU required for production.
"""

import logging
import math
import pickle
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger("lstm_model")

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

DOWN_THRESHOLD = -0.003   # -0.3%
UP_THRESHOLD = +0.003     # +0.3%
CLASS_NAMES = ["DOWN", "FLAT", "UP"]


def _torch_available():
    try:
        import torch
        return True
    except ImportError:
        return False


class LSTMForecaster:
    """
    Per-pair LSTM price direction forecaster.

    Usage:
        model = LSTMForecaster(pair="AKT-USD")
        model.train(candles)           # Initial training
        pred = model.predict(candles)  # Live inference
    """

    SEQ_LEN = 48
    HIDDEN = 128
    LAYERS = 2
    DROPOUT = 0.2
    MIN_TRAIN = 200

    def __init__(self, pair: str):
        self.pair = pair
        self._model = None
        self._scaler = None
        self._n_features = None
        self._model_path = MODELS_DIR / f"lstm_{pair.replace('-', '_')}.pt"
        self._scaler_path = MODELS_DIR / f"lstm_{pair.replace('-', '_')}_scaler.pkl"
        self._load()

    def train(self, candles: list) -> dict:
        """Train or retrain the LSTM on historical candles."""
        if not _torch_available():
            log.warning("PyTorch not installed. Install: pip install torch")
            return {"error": "torch not installed"}

        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        from sklearn.preprocessing import RobustScaler
        from forecasting.feature_builder import build_features, FEATURE_COLUMNS

        if len(candles) < self.MIN_TRAIN + self.SEQ_LEN + 6:
            return {"error": f"Need {self.MIN_TRAIN + self.SEQ_LEN + 6} candles, got {len(candles)}"}

        df = build_features(candles, include_targets=True)
        feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
        df = df.dropna(subset=["target_ret_3"])

        if len(df) < self.MIN_TRAIN:
            return {"error": f"Too few feature rows after NA drop: {len(df)}"}

        labels = df["target_ret_3"].apply(
            lambda r: 0 if r < DOWN_THRESHOLD else (2 if r > UP_THRESHOLD else 1)
        ).values

        X_raw = df[feature_cols].values.astype(np.float32)

        scaler = RobustScaler()
        X_norm = scaler.fit_transform(X_raw)

        X_seqs, y_seqs = [], []
        for i in range(self.SEQ_LEN, len(X_norm)):
            X_seqs.append(X_norm[i - self.SEQ_LEN:i])
            y_seqs.append(labels[i])

        X_t = torch.FloatTensor(np.array(X_seqs))
        y_t = torch.LongTensor(np.array(y_seqs))

        split = int(len(X_t) * 0.8)
        ds_train = TensorDataset(X_t[:split], y_t[:split])
        ds_val = TensorDataset(X_t[split:], y_t[split:])
        dl_train = DataLoader(ds_train, batch_size=64, shuffle=True)
        dl_val = DataLoader(ds_val, batch_size=128)

        n_features = X_t.shape[2]
        model = _build_lstm_net(n_features, self.HIDDEN, self.LAYERS, self.DROPOUT, 3)
        opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        crit = nn.CrossEntropyLoss()

        best_val = float("inf")
        best_state = None
        patience = 10
        wait = 0

        for epoch in range(100):
            model.train()
            for xb, yb in dl_train:
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            with torch.no_grad():
                val_losses = []
                for xb, yb in dl_val:
                    val_losses.append(crit(model(xb), yb).item())
                val_loss = np.mean(val_losses) if val_losses else float("inf")

            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    log.info(f"LSTM {self.pair}: early stop at epoch {epoch + 1}, best_val={best_val:.4f}")
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        # Validation accuracy
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in dl_val:
                preds = model(xb).argmax(dim=1)
                correct += (preds == yb).sum().item()
                total += len(yb)

        acc = correct / total if total > 0 else 0

        torch.save(model.state_dict(), str(self._model_path))
        with open(str(self._scaler_path), "wb") as f:
            pickle.dump({"scaler": scaler, "n_features": n_features}, f)
        self._model = model
        self._scaler = scaler
        self._n_features = n_features

        log.info(f"LSTM {self.pair}: trained on {len(df)} rows, val_acc={acc:.2%}, val_loss={best_val:.4f}")
        return {"val_accuracy": acc, "val_loss": best_val, "rows": len(df), "epochs": epoch + 1}

    def predict(self, candles: list) -> dict:
        """
        Predict direction for next 3 candles.
        Returns: {"direction": "UP"/"DOWN"/"FLAT", "confidence": 0-1,
                  "probabilities": {...}, "model": "LSTM"}
        """
        if not _torch_available() or self._model is None or self._scaler is None:
            return self._fallback()

        import torch
        from forecasting.feature_builder import get_sequence_for_lstm

        seq = get_sequence_for_lstm(candles, self.SEQ_LEN)
        if seq is None:
            return self._fallback()

        n_features = seq.shape[2]
        seq_2d = seq.reshape(-1, n_features)
        seq_norm = self._scaler.transform(seq_2d)
        seq_tensor = torch.FloatTensor(seq_norm.reshape(seq.shape))

        self._model.eval()
        with torch.no_grad():
            logits = self._model(seq_tensor)
            probs = torch.softmax(logits, dim=1).numpy()[0]

        direction = CLASS_NAMES[np.argmax(probs)]
        confidence = float(np.max(probs))

        return {
            "direction": direction,
            "confidence": confidence,
            "probabilities": {"DOWN": float(probs[0]), "FLAT": float(probs[1]), "UP": float(probs[2])},
            "model": "LSTM",
        }

    def _load(self):
        """Load saved model if it exists."""
        if not _torch_available():
            return
        try:
            if self._model_path.exists() and self._scaler_path.exists():
                import torch
                with open(str(self._scaler_path), "rb") as f:
                    data = pickle.load(f)
                scaler = data["scaler"]
                n_features = data["n_features"]
                model = _build_lstm_net(n_features, self.HIDDEN, self.LAYERS, self.DROPOUT, 3)
                model.load_state_dict(torch.load(str(self._model_path), weights_only=True))
                model.eval()
                self._model = model
                self._scaler = scaler
                self._n_features = n_features
                log.info(f"LSTM {self.pair}: loaded from {self._model_path}")
        except Exception as e:
            log.warning(f"LSTM {self.pair}: could not load model: {e}")

    def is_trained(self) -> bool:
        return self._model is not None

    def _fallback(self) -> dict:
        return {
            "direction": "FLAT",
            "confidence": 0.0,
            "probabilities": {"DOWN": 0.33, "FLAT": 0.34, "UP": 0.33},
            "model": "LSTM_FALLBACK",
        }


def _build_lstm_net(n_features, hidden, n_layers, dropout, n_classes):
    """Build PyTorch LSTM model. Returns None if torch unavailable."""
    if not _torch_available():
        return None
    import torch.nn as nn

    class _Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                n_features, hidden, n_layers,
                batch_first=True,
                dropout=dropout if n_layers > 1 else 0,
            )
            self.bn = nn.BatchNorm1d(hidden)
            self.drop = nn.Dropout(0.3)
            self.fc1 = nn.Linear(hidden, 64)
            self.fc2 = nn.Linear(64, n_classes)
            self.relu = nn.ReLU()

        def forward(self, x):
            out, _ = self.lstm(x)
            out = out[:, -1, :]
            out = self.bn(out)
            out = self.drop(out)
            out = self.relu(self.fc1(out))
            return self.fc2(out)

    return _Net()
