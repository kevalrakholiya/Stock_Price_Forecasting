import numpy as np
import pytest

from forecasting.metrics import evaluate, mae, mape, mse, rmse


def test_known_values():
    actual = [1.0, 2.0, 3.0, 4.0]
    pred = [1.0, 2.0, 3.0, 6.0]
    assert mse(actual, pred) == pytest.approx(1.0)
    assert rmse(actual, pred) == pytest.approx(1.0)
    assert mae(actual, pred) == pytest.approx(0.5)
    assert mape(actual, pred) == pytest.approx(12.5)


def test_perfect_forecast_is_zero():
    x = np.linspace(1, 2, 10)
    assert all(v == 0 for v in evaluate(x, x).values())


def test_mape_skips_zero_actuals():
    assert mape([0.0, 2.0], [1.0, 1.0]) == pytest.approx(50.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        mse([1, 2], [1, 2, 3])
