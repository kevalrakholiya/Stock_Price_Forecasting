"""Run configuration: hyperparameters, seeds and I/O paths in one place."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass
class ForecastConfig:
    # Data
    target: str = "Adj_Close"
    horizon: int = 10  # number of trailing days held out as the test set

    # LSTM
    lags: int = 12  # length of the input window fed to the LSTM
    units: int = 32
    epochs: int = 15
    batch_size: int = 32
    learning_rate: float = 1e-3
    scale: bool = True  # min-max scale prices before training the LSTM

    # Residual ARIMA (order chosen by AIC over this grid)
    max_p: int = 3
    max_d: int = 1
    max_q: int = 3
    residual_window: int = 500  # fit ARIMA on the most recent N residuals
    acf_lags: int = 12

    # Reproducibility
    seed: int = 42

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ForecastConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**values)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ForecastConfig:
        import yaml

        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    @classmethod
    def from_env(cls) -> ForecastConfig:
        """Read the environment variables used by the original script (.env)."""
        mapping = {
            "LAG": ("acf_lags", int),
            "NN_LAGS": ("lags", int),
            "EPOCHS": ("epochs", int),
            "LEARNING_RATE": ("learning_rate", float),
            "BATCH_SIZE": ("batch_size", int),
            "NUMBER_NODES": ("units", int),
            "Prediction_days": ("horizon", int),
        }
        values = {}
        for env_name, (field_name, cast) in mapping.items():
            raw = os.getenv(env_name)
            if raw not in (None, ""):
                values[field_name] = cast(raw)
        return cls.from_dict(values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def set_seeds(seed: int) -> None:
    """Seed numpy and, when it is installed, TensorFlow."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
    except ImportError:
        return
    tf.keras.utils.set_random_seed(seed)
