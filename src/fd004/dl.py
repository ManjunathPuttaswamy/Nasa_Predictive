from typing import Tuple, List, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Try TensorFlow; allow graceful skip if not available
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    DL_AVAILABLE = True
except Exception as _e:
    DL_AVAILABLE = False
    tf = keras = layers = None  # type: ignore


class SequenceBuilder:
    """Create fixed-length sequences per unit with left padding if needed."""
    def __init__(self, window: int = 30, step: int = 1):
        self.window = window
        self.step = step

    def _pad(self, arr: np.ndarray) -> np.ndarray:
        if arr.shape[0] < self.window:
            pad = np.repeat(arr[:1], self.window - arr.shape[0], axis=0)
            arr = np.vstack([pad, arr])
        return arr

    def make(self, df: pd.DataFrame, feature_cols: List[str], last_cycle_only: bool = False):
        X, y, idx = [], [], []
        for uid, g in df.groupby('unit_id'):
            g = g.sort_values('time_cycles')
            f = g[feature_cols].values
            target = g['RUL'].values if 'RUL' in g.columns else np.zeros(len(g))
            end_indices = [len(g)-1] if last_cycle_only else list(range(self.window-1, len(g), self.step))
            for end in end_indices:
                start = max(0, end - self.window + 1)
                seq = f[start:end+1]
                seq = self._pad(seq)
                X.append(seq)
                y.append(target[end] if len(target) > end else 0.0)
                idx.append((int(uid), int(g.iloc[end]['time_cycles'])))
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        return X, y, idx


class DLTrainer:
    """Train LSTM/GRU models on sequence data."""
    def __init__(self, input_shape: Tuple[int, int], seed: int = 42):
        if not DL_AVAILABLE:
            raise RuntimeError("TensorFlow/Keras not available")
        self.input_shape = input_shape
        self.seed = seed
        self.models: Dict[str, object] = {}
        self.histories: Dict[str, Dict] = {}
        tf.random.set_seed(seed)
        np.random.seed(seed)

    def _build(self, kind: str = 'lstm', units: int = 64, dropout: float = 0.2):
        core1 = layers.LSTM(units, return_sequences=True) if kind == 'lstm' else layers.GRU(units, return_sequences=True)
        core2 = layers.LSTM(units) if kind == 'lstm' else layers.GRU(units)
        model = keras.Sequential([
            layers.Input(shape=self.input_shape),
            core1,
            layers.Dropout(dropout),
            core2,
            layers.Dropout(dropout),
            layers.Dense(64, activation='relu'),
            layers.Dense(1)
        ])
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse', metrics=['mae'])
        return model

    def fit(self, X_tr, y_tr, X_va, y_va, kind: str = 'lstm', epochs: int = 20, batch_size: int = 256):
        model = self._build(kind)
        es = keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        hist = model.fit(
            X_tr, y_tr, validation_data=(X_va, y_va),
            epochs=epochs, batch_size=batch_size, shuffle=True, verbose=2, callbacks=[es]
        )
        self.models[kind] = model
        self.histories[kind] = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        return model

    @staticmethod
    def evaluate(model, X, y) -> Dict[str, float]:
        y_pred = model.predict(X, verbose=0).ravel()
        return {
            'rmse': float(np.sqrt(mean_squared_error(y, y_pred))),
            'mae': float(mean_absolute_error(y, y_pred)),
            'r2': float(r2_score(y, y_pred)),
            'y_true': y.tolist(),
            'y_pred': y_pred.tolist()
        }
