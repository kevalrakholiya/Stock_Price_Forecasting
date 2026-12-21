"""LSTM forecaster. TensorFlow is imported lazily so the rest of the package
(and the test suite) works without it."""

from __future__ import annotations

import numpy as np

from ..config import ForecastConfig
from ..data import MinMaxScaler, make_windows


def _require_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "The LSTM model needs TensorFlow: pip install -r requirements-ml.txt"
        ) from exc
    return tf


def build_model(lags: int, units: int, learning_rate: float):
    """LSTM -> Dense -> Dense -> Dense(1), as in the original study."""
    tf = _require_tensorflow()
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input((lags, 1)),
            tf.keras.layers.LSTM(units),
            tf.keras.layers.Dense(units, activation="relu"),
            tf.keras.layers.Dense(units, activation="relu"),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(
        loss="mse",
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        metrics=["mean_absolute_error"],
    )
    return model


class LSTMForecaster:
    name = "lstm"

    def __init__(self, config: ForecastConfig) -> None:
        self.config = config
        self.model = None
        self.history_ = None
        self._scaler = MinMaxScaler()
        self._train: np.ndarray | None = None
        self._fitted: np.ndarray | None = None

    def _to_model_space(self, values: np.ndarray) -> np.ndarray:
        return self._scaler.transform(values) if self.config.scale else np.asarray(values, float)

    def _from_model_space(self, values: np.ndarray) -> np.ndarray:
        return self._scaler.inverse_transform(values) if self.config.scale else values

    def fit(self, history: np.ndarray) -> LSTMForecaster:
        cfg = self.config
        self._train = np.asarray(history, dtype=float).ravel()
        self._scaler.fit(self._train)
        X, y = make_windows(self._to_model_space(self._train), cfg.lags)
        self.model = build_model(cfg.lags, cfg.units, cfg.learning_rate)
        self.history_ = self.model.fit(
            X, y, epochs=cfg.epochs, batch_size=cfg.batch_size, verbose=0, shuffle=False
        )
        fitted = self.model.predict(X, verbose=0).ravel()
        self._fitted = self._from_model_space(fitted)
        return self

    @property
    def fitted_values(self) -> np.ndarray:
        """In-sample predictions, aligned with ``history[lags:]``."""
        if self._fitted is None:
            raise RuntimeError("call fit() first")
        return self._fitted

    def in_sample_residuals(self) -> np.ndarray:
        return self._train[self.config.lags :] - self.fitted_values

    def predict_one_step(self, history: np.ndarray, future: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("call fit() first")
        lags = self.config.lags
        history = np.asarray(history, dtype=float).ravel()
        future = np.asarray(future, dtype=float).ravel()
        series = np.concatenate([history[-lags:], future])
        X = np.lib.stride_tricks.sliding_window_view(series[:-1], lags)[: len(future)]
        X = self._to_model_space(X).reshape(-1, lags, 1)
        return self._from_model_space(self.model.predict(X, verbose=0).ravel())

    def summary(self) -> str:
        lines: list[str] = []
        self.model.summary(print_fn=lines.append)
        return "\n".join(lines)
