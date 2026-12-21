"""Common interface shared by every forecaster in the package."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Forecaster(Protocol):
    """A model that produces one-step-ahead forecasts.

    ``fit`` trains on a 1-D history. ``predict_one_step`` forecasts each point
    of ``future`` using only the values observed before it (the actual value
    at ``t - 1`` is fed back in before forecasting ``t``), which is how the
    model would be used day by day in production.
    """

    name: str

    def fit(self, history: np.ndarray) -> Forecaster: ...

    def in_sample_residuals(self) -> np.ndarray: ...

    def predict_one_step(self, history: np.ndarray, future: np.ndarray) -> np.ndarray: ...


class NaiveForecaster:
    """Random-walk baseline: tomorrow's price equals today's price."""

    name = "naive"

    def __init__(self) -> None:
        self._history: np.ndarray | None = None

    def fit(self, history: np.ndarray) -> NaiveForecaster:
        self._history = np.asarray(history, dtype=float).ravel()
        if len(self._history) < 2:
            raise ValueError("need at least two points")
        return self

    def in_sample_residuals(self) -> np.ndarray:
        if self._history is None:
            raise RuntimeError("call fit() first")
        return np.diff(self._history)

    def predict_one_step(self, history: np.ndarray, future: np.ndarray) -> np.ndarray:
        history = np.asarray(history, dtype=float).ravel()
        future = np.asarray(future, dtype=float).ravel()
        observed = np.concatenate([history[-1:], future[:-1]])
        return observed.copy()
