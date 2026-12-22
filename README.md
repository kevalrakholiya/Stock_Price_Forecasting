# Stock Price Forecasting using LSTM + ARIMA Hybrid Model

[![CI](https://github.com/kevalrakholiya/Stock_Price_Forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/kevalrakholiya/Stock_Price_Forecasting/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![statsmodels](https://img.shields.io/badge/statsmodels-ARIMA-4c72b0)

## Overview

This project focuses on building a stock price forecasting system using a hybrid approach that combines LSTM (Long Short-Term Memory) and ARIMA models.

Instead of relying on a single method, the model uses LSTM to learn patterns from historical data and ARIMA to correct prediction errors. This helps improve overall accuracy and stability in forecasts.

The code is a small, tested Python package (`forecasting/`) with a command-line interface, a YAML config, and a **walk-forward backtest** that scores the hybrid against simple baselines over several test windows rather than a single split.

---

## Objective

- Build a complete time-series forecasting pipeline
- Improve prediction performance using a hybrid modeling approach
- Apply machine learning and statistical methods to a real-world financial use case
- Evaluate honestly: compare against naive and ARIMA baselines on repeated out-of-sample windows

---

## Approach

The model works in two stages:

- LSTM captures trends, seasonality, and non-linear patterns in stock prices
- ARIMA is applied on residual errors to correct consistent deviations

Final prediction is calculated by combining both outputs: **Final Prediction = LSTM Prediction + ARIMA Correction**

---

## Architecture

```mermaid
flowchart LR
    A[CSV prices<br/>Date, OHLC, Adj Close] --> B[load_prices<br/>clean + sort]
    B --> C[Chronological split<br/>last N days = test]
    C --> D[Min-max scaling<br/>fit on train only]
    D --> E[Sliding windows<br/>12 lags to next day]
    E --> F[LSTM<br/>LSTM, Dense, Dense, 1]
    F --> G[In-sample residuals<br/>actual minus LSTM]
    G --> H[ARIMA on residuals<br/>order chosen by AIC]
    F --> I((+))
    H --> I
    I --> J[Hybrid forecast]
    J --> K[Metrics + plots<br/>hold-out and walk-forward]
```

Every model implements the same small interface (`fit`, `in_sample_residuals`, `predict_one_step`), so the ARIMA correction layer (`ResidualCorrectedForecaster`) can wrap any base model, and the backtester can score any model.

---

## Results

All numbers below come from `python -m forecasting --data Dataset_0X.csv --backtest-folds 5` with `configs/default.yaml` (seed 42). Forecasts are one step ahead: the actual price of day *t − 1* is known when forecasting day *t*. Errors are in price units; full outputs are in [`results/`](results/).

**Walk-forward backtest** (5 consecutive windows of 10 trading days, model refit on an expanding window each time), mean RMSE ± std:

| Model | Dataset 01 | Dataset 02 |
|---|---|---|
| LSTM alone | 64.62 ± 16.07 | 17.40 ± 5.84 |
| **LSTM + ARIMA (hybrid)** | **22.19 ± 3.68** | **10.63 ± 2.81** |
| ARIMA on prices | 21.92 ± 2.15 | 10.07 ± 3.10 |
| Naive (tomorrow = today) | 20.63 ± 2.78 | 10.18 ± 3.15 |

**Hold-out** (last 10 trading days), RMSE:

| Model | Dataset 01 | Dataset 02 |
|---|---|---|
| LSTM alone | 24.40 | 11.01 |
| **LSTM + ARIMA (hybrid)** | **22.61** | **8.20** |
| ARIMA on prices | 23.02 | 7.90 |
| Naive | 21.93 | 8.08 |

<p align="center"><img src="results/dataset_01/holdout_predictions.jpg" width="80%" alt="Hold-out forecasts for Dataset 01"></p>

---

## Key Observations

- **The ARIMA correction works.** Modeling the LSTM's residuals cut its walk-forward RMSE by 66% on Dataset 01 (64.6 → 22.2) and 39% on Dataset 02 (17.4 → 10.6), and made it far more stable across windows.
- **Scaling matters for the LSTM.** Training on min-max scaled prices lowered the LSTM's hold-out RMSE from 55.18 to 24.40 on Dataset 01 and from 37.48 to 11.01 on Dataset 02, compared with the original unscaled run (see `Output_Dataset_0X/output.txt`).
- **Baselines are hard to beat.** For one-day-ahead prices, the naive random-walk forecast and a plain ARIMA are as good as or slightly better than the hybrid. This is consistent with daily prices being close to a random walk, and it is why the project reports baselines next to every model.
- The residual ARIMA orders chosen by AIC were (1, 1, 3) for Dataset 01 and (1, 1, 1) for Dataset 02.

---

## Tech Stack

- Python
- TensorFlow / Keras
- Pandas, NumPy
- Matplotlib
- Statsmodels (ARIMA)
- pytest, ruff, GitHub Actions

---

## Workflow

### 1. Data Preprocessing
- Load stock price data and normalise column names
- Handle missing values
- Prepare data for time-series modeling

### 2. Data Transformation
- Convert time-series into supervised learning format
- Create sequences using past observations (sliding windows)
- Min-max scale using statistics from the training set only

### 3. Train-Test Split
- Use chronological split
- Preserve time dependency (no random sampling)

### 4. LSTM Model
- Train model on sequential data
- Capture long-term dependencies and non-linear patterns
- Generate initial predictions

### 5. Residual Analysis
- Calculate prediction errors
- Identify patterns in residuals (ACF / PACF)

### 6. ARIMA Model
- Train ARIMA on residuals, choosing (p, d, q) by AIC
- Model linear structure in errors
- Generate correction values (updated each day with the latest known residual)

### 7. Final Output
- Combine LSTM predictions with ARIMA corrections
- Produce refined forecasts

### 8. Backtesting
- Repeat the whole pipeline on an expanding window over several consecutive test periods
- Compare against naive and ARIMA baselines

---

## Evaluation Metrics

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Mean Absolute Percentage Error (MAPE)

---

## Project Structure

```text
Stock_Price_Forecasting/
├── forecasting/                 # the package
│   ├── cli.py                   # python -m forecasting ...
│   ├── config.py                # ForecastConfig (hyperparameters, seeds)
│   ├── data.py                  # loading, split, scaling, windowing
│   ├── hybrid.py                # ResidualCorrectedForecaster (base + ARIMA)
│   ├── backtest.py              # walk-forward evaluation
│   ├── metrics.py               # MSE, RMSE, MAE, MAPE
│   ├── plots.py                 # figures
│   └── models/
│       ├── base.py              # interface + naive baseline
│       ├── lstm.py              # LSTM (TensorFlow imported lazily)
│       └── arima.py             # AIC order search + ARIMA baseline
├── configs/default.yaml         # settings used for the results above
├── tests/                       # pytest suite (synthetic data)
├── results/                     # metrics, predictions and backtests per dataset
├── docs/methodology.md          # detailed write-up of the method
├── Output_Dataset_01/, Output_Dataset_02/   # outputs of the original study
├── Dataset_01.csv, Dataset_02.csv
└── Hybrid_Model_For_Forecasting.py          # original entry point (.env based)
```

---

## How to Run

```bash
git clone https://github.com/kevalrakholiya/Stock_Price_Forecasting.git
cd Stock_Price_Forecasting
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-ml.txt        # includes TensorFlow
```

Hybrid model plus baselines on one dataset, with a 5-fold walk-forward backtest:

```bash
python -m forecasting --data Dataset_01.csv --out outputs/dataset_01 \
    --config configs/default.yaml --backtest-folds 5
```

Baselines only (no TensorFlow needed):

```bash
pip install -r requirements.txt
python -m forecasting --data Dataset_01.csv --models naive arima naive+arima --backtest-folds 5
```

Each run writes `metrics.json`, `predictions.csv`, `backtest_summary.csv` and the figures to `--out`. The original `.env` workflow still works: `python Hybrid_Model_For_Forecasting.py`.

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check forecasting tests
```

The tests use synthetic series, so they run in seconds. They check the windowing and scaling, the metrics, AIC order selection, that the ARIMA layer removes a known bias from a base model, the walk-forward folds and the CLI end to end. LSTM tests run when TensorFlow is installed and are skipped otherwise. CI runs lint and tests on every push.

---

## Methodology

A detailed explanation of LSTM, ARIMA and each step of the pipeline is in [docs/methodology.md](docs/methodology.md).

---

## Author

**Keval Rakholiya**: designed and built this project end to end, from data preparation and modeling through testing, CI and documentation.

[Portfolio](https://kevalrakholiya.com) · [LinkedIn](https://www.linkedin.com/in/kevalrakholiya/) · [GitHub](https://github.com/kevalrakholiya)
