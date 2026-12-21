import json
import os

import pytest

from forecasting.cli import main
from forecasting.config import ForecastConfig


def test_cli_holdout_and_backtest_without_tensorflow(price_csv, tmp_path, monkeypatch):
    config = tmp_path / "cfg.yaml"
    config.write_text("max_p: 1\nmax_d: 0\nmax_q: 1\nresidual_window: 150\n")
    out = tmp_path / "out"
    report = main(
        [
            "--data",
            str(price_csv),
            "--out",
            str(out),
            "--config",
            str(config),
            "--models",
            "naive",
            "naive+arima",
            "--backtest-folds",
            "2",
            "--no-plots",
        ]
    )
    assert set(report["metrics"]) == {"naive", "naive+arima"}
    saved = json.loads((out / "metrics.json").read_text())
    assert saved["config"]["horizon"] == 10
    assert (out / "predictions.csv").exists()
    assert (out / "backtest_summary.csv").exists()


def test_cli_writes_plots(price_csv, tmp_path):
    out = tmp_path / "plots"
    main(["--data", str(price_csv), "--out", str(out), "--models", "naive"])
    assert (out / "Final Predictions with Error Correction.jpg").exists()
    assert (out / "Model Accuracy Metrics.jpg").exists()


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        ForecastConfig.from_dict({"epoch": 3})


def test_config_reads_legacy_env(monkeypatch):
    for key, value in {"NN_LAGS": "8", "EPOCHS": "3", "Prediction_days": "5"}.items():
        monkeypatch.setenv(key, value)
    cfg = ForecastConfig.from_env()
    assert (cfg.lags, cfg.epochs, cfg.horizon) == (8, 3, 5)
    assert os.environ["NN_LAGS"] == "8"
