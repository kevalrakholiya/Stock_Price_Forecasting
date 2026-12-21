"""Command-line entry point.

Examples
--------
Hold-out evaluation of the hybrid model and baselines::

    python -m forecasting --data Dataset_01.csv --out outputs/dataset_01

Walk-forward backtest over 5 windows of 10 trading days, no TensorFlow needed::

    python -m forecasting --data Dataset_01.csv --models naive arima naive+arima \\
        --backtest-folds 5
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .backtest import summarize, walk_forward
from .config import ForecastConfig, set_seeds
from .data import load_prices, train_test_split
from .hybrid import ResidualCorrectedForecaster
from .metrics import evaluate
from .models import ARIMAForecaster, NaiveForecaster

log = logging.getLogger("forecasting")

MODEL_CHOICES = ["hybrid", "lstm", "arima", "naive", "naive+arima"]


def _factories(cfg: ForecastConfig, names: list[str]) -> dict:
    def lstm():
        from .models.lstm import LSTMForecaster

        return LSTMForecaster(cfg)

    table = {
        "naive": NaiveForecaster,
        "arima": lambda: ARIMAForecaster(cfg.max_p, cfg.max_d, cfg.max_q, cfg.residual_window),
        "naive+arima": lambda: ResidualCorrectedForecaster(NaiveForecaster(), cfg),
        "lstm": lstm,
        "hybrid": lambda: ResidualCorrectedForecaster(lstm(), cfg),
    }
    return {("lstm+arima" if n == "hybrid" else n): table[n] for n in names}


def run_holdout(
    prices: pd.DataFrame,
    cfg: ForecastConfig,
    names: list[str],
    out_dir: Path,
    make_plots: bool = True,
) -> dict:
    series = prices[cfg.target]
    train, test = train_test_split(series, cfg.horizon)
    log.info("train=%d points, test=%d points", len(train), len(test))
    predictions: dict[str, np.ndarray] = {}
    extra: dict = {}

    for name, factory in _factories(cfg, names).items():
        if name == "lstm" and "lstm+arima" in predictions:
            continue  # already produced as the hybrid's base model
        started = time.perf_counter()
        model = factory().fit(train.values)
        preds = model.predict_one_step(train.values, test.values)
        predictions[name] = preds
        log.info("%-12s fitted in %.1fs", name, time.perf_counter() - started)
        if isinstance(model, ResidualCorrectedForecaster):
            extra[name] = {"residual_arima_order": list(model.order)}
            if name == "lstm+arima" and "lstm" in names:
                predictions["lstm"] = model.last_base_predictions_
            if name == "lstm+arima":
                extra[name]["next_day_forecast"] = model.forecast_next(series.values)
                if make_plots:
                    plots.actual_vs_predicted(
                        train.iloc[cfg.lags :],
                        {"LSTM": model.base.fitted_values},
                        "LSTM PREDICTIONS VS ACTUAL Values For TRAIN Data Set",
                        out_dir,
                    )
                    plots.residuals(model.residuals_, out_dir)
                    plots.acf_pacf(model.residuals_, cfg.acf_lags, out_dir)
        elif isinstance(model, ARIMAForecaster):
            extra[name] = {"arima_order": list(model.order)}

    metrics = {name: evaluate(test.values, p) for name, p in predictions.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"actual": test.values, **predictions}, index=test.index)
    frame.to_csv(out_dir / "predictions.csv", index_label="Date")
    report = {"config": cfg.to_dict(), "metrics": metrics, "details": extra}
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if make_plots:
        plots.raw_series(series, out_dir)
        plots.train_test(train, test, out_dir)
        plots.actual_vs_predicted(
            test, predictions, "Final Predictions with Error Correction", out_dir
        )
        plots.metric_bars(metrics, out_dir)
    return report


def run_backtest(
    prices: pd.DataFrame, cfg: ForecastConfig, names: list[str], folds: int, out_dir: Path
) -> pd.DataFrame:
    values = prices[cfg.target].values
    results = walk_forward(
        values, _factories(cfg, names), cfg.horizon, folds, min_train=max(50, cfg.lags + 10)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "backtest_folds.csv", index=False)
    summary = summarize(results)
    summary.to_csv(out_dir / "backtest_summary.csv")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="forecasting",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data", required=True, help="CSV with Date, OHLC, Adj Close, Volume")
    p.add_argument("--out", default="outputs", help="output directory")
    p.add_argument("--config", help="YAML file with ForecastConfig fields")
    p.add_argument(
        "--models", nargs="+", choices=MODEL_CHOICES, default=["hybrid", "lstm", "arima", "naive"]
    )
    p.add_argument(
        "--backtest-folds",
        type=int,
        default=0,
        help="also run a walk-forward backtest with this many folds",
    )
    p.add_argument("--horizon", type=int, help="override test window length")
    p.add_argument("--epochs", type=int, help="override LSTM epochs")
    p.add_argument("--seed", type=int, help="override random seed")
    p.add_argument("--no-plots", action="store_true")
    return p


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = ForecastConfig.from_yaml(args.config) if args.config else ForecastConfig()
    for field in ("horizon", "epochs", "seed"):
        if getattr(args, field) is not None:
            setattr(cfg, field, getattr(args, field))
    set_seeds(cfg.seed)

    prices = load_prices(args.data)
    out_dir = Path(args.out)
    report = run_holdout(prices, cfg, args.models, out_dir, make_plots=not args.no_plots)
    print(pd.DataFrame(report["metrics"]).T.sort_values("rmse").round(4).to_string())
    if args.backtest_folds:
        summary = run_backtest(prices, cfg, args.models, args.backtest_folds, out_dir)
        print(f"\nWalk-forward backtest ({args.backtest_folds} folds x {cfg.horizon} days)")
        print(summary.round(4).to_string())
    print(f"\nOutputs written to {out_dir.resolve()}")
    return report


if __name__ == "__main__":
    main()
