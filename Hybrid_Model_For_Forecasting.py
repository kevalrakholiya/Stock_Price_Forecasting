"""Backwards-compatible entry point for the original script.

The implementation now lives in the ``forecasting`` package. This wrapper
keeps the old workflow working: it reads the same variables from ``.env``
(FILE_ADDRESS, OUTPUT_ADDRESS, NN_LAGS, EPOCHS, LEARNING_RATE, BATCH_SIZE,
NUMBER_NODES, Prediction_days, LAG) and runs the hybrid model.

Prefer the CLI for new work:  python -m forecasting --data Dataset_01.csv
"""

import os
import sys

from forecasting.cli import main as cli_main
from forecasting.config import ForecastConfig

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional
    load_dotenv = None


def main() -> None:
    if load_dotenv is not None:
        load_dotenv()
    data = os.getenv("FILE_ADDRESS", "Dataset_01.csv")
    out = os.getenv("OUTPUT_ADDRESS", "outputs/")
    cfg = ForecastConfig.from_env()
    sys.argv = [
        "forecasting", "--data", data, "--out", out,
        "--horizon", str(cfg.horizon), "--epochs", str(cfg.epochs),
    ]
    cli_main()


if __name__ == "__main__":
    main()
