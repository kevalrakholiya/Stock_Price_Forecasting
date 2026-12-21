import numpy as np
import pandas as pd
import pytest

from forecasting.data import MinMaxScaler, load_prices, make_windows, train_test_split


def test_make_windows_shapes_and_alignment():
    values = np.arange(10, dtype=float)
    X, y = make_windows(values, lags=3)
    assert X.shape == (7, 3, 1)
    assert y.shape == (7,)
    np.testing.assert_array_equal(X[0, :, 0], [0, 1, 2])
    assert y[0] == 3
    np.testing.assert_array_equal(X[-1, :, 0], [6, 7, 8])
    assert y[-1] == 9


def test_make_windows_rejects_short_series():
    with pytest.raises(ValueError):
        make_windows(np.arange(3), lags=3)
    with pytest.raises(ValueError):
        make_windows(np.arange(10), lags=0)


def test_train_test_split_is_chronological():
    s = pd.Series(range(20))
    train, test = train_test_split(s, horizon=5)
    assert len(train) == 15 and len(test) == 5
    assert train.index.max() < test.index.min()
    with pytest.raises(ValueError):
        train_test_split(s, horizon=20)


def test_scaler_round_trip_and_range():
    values = np.array([5.0, 10.0, 15.0])
    scaler = MinMaxScaler().fit(values)
    scaled = scaler.transform(values)
    np.testing.assert_allclose(scaled, [0, 0.5, 1])
    np.testing.assert_allclose(scaler.inverse_transform(scaled), values)


def test_scaler_handles_constant_series():
    scaler = MinMaxScaler().fit(np.array([3.0, 3.0]))
    assert np.isfinite(scaler.transform(np.array([3.0]))).all()


def test_load_prices_normalises_columns(price_csv):
    frame = load_prices(price_csv)
    assert "Adj_Close" in frame.columns
    assert frame.index.is_monotonic_increasing
    assert not frame.isna().any().any()


def test_load_prices_reads_project_dataset():
    frame = load_prices("Dataset_01.csv")
    assert len(frame) > 5000
    assert frame["Adj_Close"].gt(0).all()
