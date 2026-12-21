"""LSTM tests run only where TensorFlow is installed (skipped in CI)."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from forecasting.config import ForecastConfig, set_seeds  # noqa: E402
from forecasting.hybrid import ResidualCorrectedForecaster  # noqa: E402
from forecasting.models.lstm import LSTMForecaster  # noqa: E402


def test_lstm_fits_and_forecasts_one_step(random_walk):
    set_seeds(0)
    cfg = ForecastConfig(lags=5, units=8, epochs=2, batch_size=16)
    model = LSTMForecaster(cfg).fit(random_walk[:290])
    assert model.fitted_values.shape == (285,)
    assert model.in_sample_residuals().shape == (285,)
    preds = model.predict_one_step(random_walk[:290], random_walk[290:])
    assert preds.shape == (10,)
    assert np.isfinite(preds).all()


def test_lstm_hybrid_end_to_end(random_walk):
    set_seeds(0)
    cfg = ForecastConfig(
        lags=5, units=8, epochs=2, batch_size=16, max_p=1, max_d=0, max_q=1, residual_window=200
    )
    hybrid = ResidualCorrectedForecaster(LSTMForecaster(cfg), cfg).fit(random_walk[:290])
    preds = hybrid.predict_one_step(random_walk[:290], random_walk[290:])
    assert preds.shape == (10,)
    assert np.isfinite(hybrid.forecast_next(random_walk))
