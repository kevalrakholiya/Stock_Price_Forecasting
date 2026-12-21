import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def random_walk() -> np.ndarray:
    rng = np.random.default_rng(0)
    return 100 + np.cumsum(rng.normal(0, 1, 300))


@pytest.fixture
def price_csv(tmp_path, random_walk):
    dates = pd.bdate_range("2020-01-01", periods=len(random_walk))
    frame = pd.DataFrame(
        {
            "Date": dates,
            "Open": random_walk,
            "High": random_walk + 1,
            "Low": random_walk - 1,
            "Close": random_walk,
            "Adj Close": random_walk,
            "Volume": 1000,
        }
    )
    path = tmp_path / "prices.csv"
    frame.to_csv(path, index=False)
    return path
