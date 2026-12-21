"""Walk-forward (expanding window) backtesting.

A single train/test split says little about a forecaster: the last 10 days
might be unusually calm or volatile. Walk-forward evaluation refits the model
on an expanding window and scores it on several consecutive test windows.

    fold 1: train [0 .. T-3h)  test [T-3h .. T-2h)
    fold 2: train [0 .. T-2h)  test [T-2h .. T-h)
    fold 3: train [0 .. T-h)   test [T-h .. T)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import evaluate


@dataclass
class Fold:
    index: int
    train_end: int
    test_end: int


def make_folds(n_obs: int, horizon: int, n_folds: int, min_train: int = 50) -> list[Fold]:
    if horizon <= 0 or n_folds <= 0:
        raise ValueError("horizon and n_folds must be positive")
    first_train_end = n_obs - n_folds * horizon
    if first_train_end < min_train:
        raise ValueError(
            f"not enough data: {n_obs} points for {n_folds} folds of {horizon} "
            f"with at least {min_train} training points"
        )
    return [
        Fold(i + 1, first_train_end + i * horizon, first_train_end + (i + 1) * horizon)
        for i in range(n_folds)
    ]


def walk_forward(
    values: np.ndarray,
    model_factories: dict[str, Callable[[], object]],
    horizon: int,
    n_folds: int,
    min_train: int = 50,
) -> pd.DataFrame:
    """Score every model on every fold. Returns one row per (model, fold)."""
    values = np.asarray(values, dtype=float).ravel()
    rows = []
    for fold in make_folds(len(values), horizon, n_folds, min_train):
        train = values[: fold.train_end]
        test = values[fold.train_end : fold.test_end]
        for name, factory in model_factories.items():
            model = factory().fit(train)
            preds = model.predict_one_step(train, test)
            rows.append({"model": name, "fold": fold.index, **evaluate(test, preds)})
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric per model, best RMSE first."""
    metrics = [c for c in ("mse", "rmse", "mae", "mape") if c in results.columns]
    summary = results.groupby("model")[metrics].agg(["mean", "std"])
    return summary.sort_values(("rmse", "mean"))
