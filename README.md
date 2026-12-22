# Forecasting the US beef value chain

Forecasts of gross revenue for US cow-calf operations, comparing classical time series models with machine learning. This is undergraduate research at Texas A&M, which I presented at Student Research Week.

## Data

`d.csv` has 348 monthly rows, January 1996 to December 2024. `compiled2.csv` is a shorter set covering 2014 to 2023. The predictors are CPI, gas price, corn price and the yen to dollar exchange rate.

## Results

| Model | Accuracy | MAE (approx.) |
|---|---:|---:|
| Random forest | 96.75% | 130,000 |
| SARIMA | 95.10% | 196,000 |
| AdaBoost | 94.10% | 236,000 |
| ARIMA | 93.67% | 253,200 |
| SVR | 90.30% | 388,000 |
| SARIMAX | 89.97% | 401,200 |

Accuracy here means 1 minus MAE divided by the mean of the test values. The scripts also print R² and RMSE, which are stricter. The time series scripts train on the first 80% of the series and test on the last 20%.

## Code

Each model has its own script: `arima_univariate.py`, `sarima.py`, `sarimax.py`, `randomf.py`, `adaboost.py`, `svr.py`, `xg.py` and `lstm.py`. The LSTM is tuned with Optuna. `deeper_models/` holds the CNN-LSTM and transformer experiments.

Some scripts still use absolute paths from my machine, so change the `read_csv` line before running them.
