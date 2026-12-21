"""Hybrid model: a base forecaster plus an ARIMA model of its residuals.

final_t = base_t + residual_forecast_t

The base model (the LSTM in this project) captures non-linear structure; ARIMA
captures the linear, autocorrelated part of what the base model gets wrong.
"""

from __future__ import annotations

import warnings

import numpy as np

from .config import ForecastConfig
from .models.arima import _fit, select_order


class ResidualCorrectedForecaster:
    """Wraps any forecaster and corrects it with ARIMA fitted on its residuals.

    ``mode="online"`` (default): before forecasting day ``t`` the residual of
    day ``t - 1`` is known, so it is appended to the ARIMA state and the
    correction is a one-step forecast. No future information is used.

    ``mode="static"``: the correction for the whole test window is a
    multi-step ARIMA forecast made at the end of training, as in the
    original script.
    """

    def __init__(self, base, config: ForecastConfig, mode: str = "online") -> None:
        if mode not in {"online", "static"}:
            raise ValueError("mode must be 'online' or 'static'")
        self.base = base
        self.config = config
        self.mode = mode
        self.name = f"{base.name}+arima"
        self.order: tuple[int, int, int] | None = None
        self.result = None
        self.residuals_: np.ndarray | None = None
        self.last_base_predictions_: np.ndarray | None = None
        self.last_corrections_: np.ndarray | None = None

    def fit(self, history: np.ndarray) -> ResidualCorrectedForecaster:
        cfg = self.config
        self.base.fit(history)
        residuals = np.asarray(self.base.in_sample_residuals(), dtype=float)
        self.residuals_ = residuals[-cfg.residual_window :]
        self.order = select_order(self.residuals_, cfg.max_p, cfg.max_d, cfg.max_q)
        self.result = _fit(self.residuals_, self.order)
        return self

    def in_sample_residuals(self) -> np.ndarray:
        return np.asarray(self.result.resid)

    def predict_one_step(self, history: np.ndarray, future: np.ndarray) -> np.ndarray:
        future = np.asarray(future, dtype=float).ravel()
        base_preds = self.base.predict_one_step(history, future)
        if self.mode == "static":
            corrections = np.asarray(self.result.forecast(len(future)), dtype=float)
        else:
            corrections = np.empty(len(future))
            result = self.result
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for i in range(len(future)):
                    corrections[i] = float(np.asarray(result.forecast(1))[0])
                    result = result.append([future[i] - base_preds[i]])
        self.last_base_predictions_ = base_preds
        self.last_corrections_ = corrections
        return base_preds + corrections

    def forecast_next(self, history: np.ndarray) -> float:
        """Forecast the first point after ``history`` (no actuals beyond it)."""
        history = np.asarray(history, dtype=float).ravel()
        base_next = self.base.predict_one_step(history, np.array([np.nan]))[0]
        return float(base_next + np.asarray(self.result.forecast(1))[0])
