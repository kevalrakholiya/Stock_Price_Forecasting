"""ARIMA utilities: AIC-based order search and a plain ARIMA forecaster."""

from __future__ import annotations

import itertools
import warnings

import numpy as np


def _fit(values: np.ndarray, order: tuple[int, int, int]):
    from statsmodels.tsa.arima.model import ARIMA

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(values, order=order).fit()


def select_order(
    values: np.ndarray, max_p: int = 3, max_d: int = 1, max_q: int = 3
) -> tuple[int, int, int]:
    """Pick the (p, d, q) with the lowest AIC over a small grid.

    Replaces ``pmdarima.auto_arima`` so the project only depends on statsmodels.
    """
    values = np.asarray(values, dtype=float).ravel()
    best_order, best_aic = (0, 0, 0), np.inf
    for order in itertools.product(range(max_p + 1), range(max_d + 1), range(max_q + 1)):
        try:
            aic = _fit(values, order).aic
        except Exception:  # some orders fail to converge; skip them
            continue
        if np.isfinite(aic) and aic < best_aic:
            best_order, best_aic = order, aic
    return best_order


class ARIMAForecaster:
    """Statistical baseline: ARIMA on the price itself, refit-free one-step forecasts."""

    name = "arima"

    def __init__(self, max_p: int = 3, max_d: int = 1, max_q: int = 3, window: int = 500):
        self.max_p, self.max_d, self.max_q, self.window = max_p, max_d, max_q, window
        self.order: tuple[int, int, int] | None = None
        self.result = None

    def fit(self, history: np.ndarray) -> ARIMAForecaster:
        values = np.asarray(history, dtype=float).ravel()[-self.window :]
        self.order = select_order(values, self.max_p, self.max_d, self.max_q)
        self.result = _fit(values, self.order)
        return self

    def in_sample_residuals(self) -> np.ndarray:
        return np.asarray(self.result.resid)

    def predict_one_step(self, history: np.ndarray, future: np.ndarray) -> np.ndarray:
        future = np.asarray(future, dtype=float).ravel()
        preds = []
        result = self.result
        for value in future:
            preds.append(float(np.asarray(result.forecast(1))[0]))
            result = result.append([value])
        return np.array(preds)
