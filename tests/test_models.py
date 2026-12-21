import numpy as np
import pytest

from forecasting.backtest import make_folds, summarize, walk_forward
from forecasting.config import ForecastConfig
from forecasting.hybrid import ResidualCorrectedForecaster
from forecasting.metrics import rmse
from forecasting.models import ARIMAForecaster, NaiveForecaster, select_order

SMALL_GRID = dict(max_p=2, max_d=0, max_q=1)


class BiasedForecaster:
    """Naive forecast plus a persistent, autocorrelated error the ARIMA layer can learn."""

    name = "biased"

    def __init__(self, bias: float = 5.0):
        self.bias = bias
        self._history = None

    def fit(self, history):
        self._history = np.asarray(history, dtype=float)
        return self

    def in_sample_residuals(self):
        return np.diff(self._history) - self.bias

    def predict_one_step(self, history, future):
        observed = np.concatenate([np.asarray(history)[-1:], np.asarray(future)[:-1]])
        return observed + self.bias


def test_naive_forecaster_uses_previous_actual():
    model = NaiveForecaster().fit(np.array([1.0, 2.0, 3.0]))
    preds = model.predict_one_step(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0]))
    np.testing.assert_array_equal(preds, [3.0, 4.0])
    np.testing.assert_array_equal(model.in_sample_residuals(), [1.0, 1.0])


def test_select_order_finds_ar_structure():
    rng = np.random.default_rng(1)
    e = rng.normal(size=400)
    x = np.zeros(400)
    for t in range(1, 400):
        x[t] = 0.8 * x[t - 1] + e[t]
    p, d, q = select_order(x, **SMALL_GRID)
    assert p >= 1 and d == 0


def test_residual_correction_removes_systematic_bias(random_walk):
    cfg = ForecastConfig(**SMALL_GRID, residual_window=250)
    train, test = random_walk[:280], random_walk[280:]
    base = BiasedForecaster(bias=5.0).fit(train)
    base_error = rmse(test, base.predict_one_step(train, test))

    hybrid = ResidualCorrectedForecaster(BiasedForecaster(bias=5.0), cfg).fit(train)
    corrected = hybrid.predict_one_step(train, test)
    assert rmse(test, corrected) < base_error / 2
    np.testing.assert_allclose(corrected, hybrid.last_base_predictions_ + hybrid.last_corrections_)


@pytest.mark.parametrize("mode", ["online", "static"])
def test_hybrid_modes_return_one_value_per_day(random_walk, mode):
    cfg = ForecastConfig(**SMALL_GRID, residual_window=200)
    hybrid = ResidualCorrectedForecaster(NaiveForecaster(), cfg, mode=mode)
    hybrid.fit(random_walk[:290])
    preds = hybrid.predict_one_step(random_walk[:290], random_walk[290:])
    assert preds.shape == (10,)
    assert np.isfinite(preds).all()
    assert np.isfinite(hybrid.forecast_next(random_walk))


def test_hybrid_rejects_unknown_mode():
    with pytest.raises(ValueError):
        ResidualCorrectedForecaster(NaiveForecaster(), ForecastConfig(), mode="oracle")


def test_arima_forecaster_one_step(random_walk):
    model = ARIMAForecaster(**SMALL_GRID, window=200).fit(random_walk[:290])
    preds = model.predict_one_step(random_walk[:290], random_walk[290:])
    assert preds.shape == (10,)
    assert rmse(random_walk[290:], preds) < 5


def test_make_folds_are_contiguous_and_cover_the_tail():
    folds = make_folds(n_obs=200, horizon=10, n_folds=3)
    assert [f.train_end for f in folds] == [170, 180, 190]
    assert folds[-1].test_end == 200
    with pytest.raises(ValueError):
        make_folds(n_obs=60, horizon=10, n_folds=3)


def test_walk_forward_scores_every_model_and_fold(random_walk):
    results = walk_forward(random_walk, {"naive": NaiveForecaster}, horizon=10, n_folds=3)
    assert len(results) == 3
    assert set(results.columns) >= {"model", "fold", "rmse", "mae"}
    summary = summarize(results)
    assert ("rmse", "mean") in summary.columns
