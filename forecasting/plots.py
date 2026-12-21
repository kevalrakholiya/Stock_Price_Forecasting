"""Matplotlib figures written to the output directory."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _save(fig, out_dir: Path, title: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{title}.jpg"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def raw_series(series: pd.Series, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(series.index, series.values, label="Close price")
    ax.set(title="Raw Time Series Data", xlabel="Date", ylabel="Price")
    ax.legend()
    return _save(fig, out_dir, "Raw Time Series Data")


def train_test(train: pd.Series, test: pd.Series, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(train.index, train.values, label="Train set")
    ax.plot(test.index, test.values, label="Test set", color="orange")
    ax.set(title="Train and Test Data", xlabel="Date", ylabel="Price")
    ax.legend()
    return _save(fig, out_dir, "Train and Test Data")


def actual_vs_predicted(
    actual: pd.Series, predictions: dict[str, np.ndarray], title: str, out_dir: Path
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(actual.index, actual.values, label="Actual", color="black", linewidth=2)
    for label, values in predictions.items():
        ax.plot(actual.index, values, label=label, marker="o", markersize=3)
    ax.set(title=title, xlabel="Date", ylabel="Price")
    ax.legend()
    fig.autofmt_xdate()
    return _save(fig, out_dir, title)


def residuals(values: np.ndarray, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(values, label="Residual (actual - predicted)")
    ax.axhline(0, color="grey", linewidth=1)
    ax.set(title="Prediction Errors over Time", xlabel="Time step", ylabel="Error")
    ax.legend()
    return _save(fig, out_dir, "Prediction Errors over Time")


def acf_pacf(values: np.ndarray, lags: int, out_dir: Path) -> list[Path]:
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    paths = []
    for name, fn in (("ACF", plot_acf), ("PACF", plot_pacf)):
        fig = fn(values, lags=lags)
        paths.append(_save(fig, out_dir, name))
    return paths


def metric_bars(metrics: dict[str, dict[str, float]], out_dir: Path) -> Path:
    frame = pd.DataFrame(metrics).T[["rmse", "mae"]]
    fig, ax = plt.subplots(figsize=(10, 5))
    frame.plot.bar(ax=ax, rot=0)
    ax.set(title="Model Accuracy Metrics", ylabel="Error (price units)")
    return _save(fig, out_dir, "Model Accuracy Metrics")
