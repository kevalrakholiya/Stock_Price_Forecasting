"""Loading, splitting, scaling and windowing of price series."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj_Close", "Volume"]


def load_prices(path: str | Path) -> pd.DataFrame:
    """Load a daily OHLCV CSV indexed by date.

    Column names are normalised so that ``Adj Close`` becomes ``Adj_Close``.
    Rows with missing values are dropped and the index is sorted.
    """
    frame = pd.read_csv(path, index_col="Date", parse_dates=True)
    frame.columns = [str(c).strip().replace(" ", "_") for c in frame.columns]
    missing = set(PRICE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    frame = frame[PRICE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return frame.dropna().sort_index()


def train_test_split(series: pd.Series, horizon: int) -> tuple[pd.Series, pd.Series]:
    """Chronological split: the last ``horizon`` points become the test set."""
    if horizon <= 0 or horizon >= len(series):
        raise ValueError(f"horizon must be between 1 and {len(series) - 1}, got {horizon}")
    cut = len(series) - horizon
    return series.iloc[:cut], series.iloc[cut:]


def make_windows(values: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Turn a 1-D series into supervised samples.

    Returns ``X`` with shape ``(len(values) - lags, lags, 1)`` where row ``i``
    holds ``values[i:i + lags]``, and ``y`` with the value that follows it.
    """
    values = np.asarray(values, dtype=float).ravel()
    if lags <= 0:
        raise ValueError("lags must be positive")
    if len(values) <= lags:
        raise ValueError(f"need more than {lags} points to build windows, got {len(values)}")
    windows = np.lib.stride_tricks.sliding_window_view(values[:-1], lags)
    X = windows.reshape(-1, lags, 1).copy()
    y = values[lags:].copy()
    return X, y


@dataclass
class MinMaxScaler:
    """Tiny min-max scaler fitted on the training data only (no leakage)."""

    low: float = 0.0
    high: float = 1.0

    def fit(self, values: np.ndarray) -> MinMaxScaler:
        values = np.asarray(values, dtype=float)
        self.low, self.high = float(values.min()), float(values.max())
        if self.high == self.low:
            self.high = self.low + 1.0
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=float) - self.low) / (self.high - self.low)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=float) * (self.high - self.low) + self.low
