# Electricity Consumption Forecasting

Hour-by-hour electricity demand forecasts for four US power-grid regions, made **24 hours** and **168 hours (one week)** ahead, using only the information a grid operator would have had when the forecast was made. Models are chosen on 2016 and tested on 19 months (January 2017 – August 2018) they never saw.

**Headline result (PJM East, day-ahead, test period):** gradient boosting forecasts with a **5.91% mean absolute percentage error** (1,871 MW on an average load of 32.1 GW), **19% lower error than the "same hour yesterday" baseline** and 47% lower than "same hour last week".

---

## Project Overview

Grid operators commit power plants hours to days before demand arrives. Under-forecasting risks shortages and expensive last-minute generation; over-forecasting wastes fuel. This project builds and compares forecasting models for hourly load and asks two practical questions:

1. How much better than a simple "copy yesterday" rule can a machine-learning model do?
2. Does the same method hold up across different regions and a longer (week-ahead) horizon?

Objectives:

- Clean 16 years of hourly load data (duplicates, gaps, daylight-saving artefacts).
- Engineer calendar, holiday and lagged-load features **without look-ahead**: for a horizon of *h* hours, every input is at least *h* hours old.
- Compare naive baselines, ridge regression and gradient boosting on a strict time-based split.
- Add an 80% forecast range and check honestly whether it holds 80% of hours.
- Serve the results in an interactive Streamlit dashboard.

---

## Dashboard Screenshots

### 1. Overview
![Overview](screenshots/1_overview.png)

### 2. Forecast a Day
![Forecast a Day](screenshots/2_forecast-a-day.png)

### 3. Model Comparison
![Model Comparison](screenshots/3_model-comparison.png)

### 4. Error Analysis
![Error Analysis](screenshots/4_error-analysis.png)

### 5. About
![About](screenshots/5_about.png)

---

## Key Features

- **Leak-free forecasting features**: lags of 24/25/26/48/168/336 hours (day-ahead) or 168/169/170/192/336 hours (week-ahead), rolling 24 h and 168 h statistics of already-known loads, hour/day/month, weekends, US public holidays and the days around them, and a smooth seasonal signal.
- **Strict time split**: train 2002–2015, validate 2016 (model and hyper-parameter choice), test 2017-01-01 → 2018-08-03 (reported once).
- **Four regions, two horizons**: PJM East, PJM West, American Electric Power and Dominion, each with its own tuned models.
- **Forecast range**: 10th and 90th percentile quantile gradient-boosting models, with measured coverage.
- **Error analysis**: error by hour and month, worst days, and permutation feature importance.
- **Dashboard**: pick any region, horizon and test-period day and see the 24-hour forecast against what actually happened.

---

## Machine Learning Approach

| Model | Role | Why it is included |
|---|---|---|
| Naive (same hour yesterday) | Baseline | What a planner gets for free; only valid day-ahead |
| Seasonal naive (same hour last week) | Baseline | Captures the weekly cycle; valid for both horizons |
| Ridge regression | Candidate | Fast, stable linear model on one-hot calendar features plus lags; alpha tuned on 2016 |
| Gradient boosting (`HistGradientBoostingRegressor`) | Candidate | Learns non-linear interactions between calendar and recent load; learning rate and tree size tuned on 2016 |
| Quantile gradient boosting (10th / 90th percentile) | Forecast range | Gives a lower and upper bound for each hour |

For each region and horizon, the model with the lowest validation MAE is selected. Ridge and gradient boosting are then refitted on 2002–2016 and evaluated once on the test period.

**Why gradient boosting won**: it was selected for seven of the eight region/horizon pairs and is the best day-ahead model in three of four regions on the test period. The likely reason is that it can learn interactions (for example weekday afternoons in July) that a linear model cannot. A week ahead the recent-load signal is much weaker, and ridge regression turned out to be as good or slightly better on the test period, so the extra complexity buys little at that horizon.

---

## Technology Stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Data | pandas, NumPy, PyArrow |
| Modelling | scikit-learn (Ridge, HistGradientBoostingRegressor, permutation importance) |
| Features | `holidays` (US public holidays) |
| Visualisation | Matplotlib, Seaborn (EDA figures), Plotly (dashboard) |
| App | Streamlit |
| Testing | pytest |

---

## Dataset

Source: [Kaggle — Hourly Energy Consumption (PJM Interconnection)](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)

Hourly load in megawatts published by PJM Interconnection, a US regional transmission organisation. Four regions are modelled:

| Region | Period | Hours | Average load | Record peak |
|---|---|---|---|---|
| PJM East (PJME) — main study | 2002-01-01 → 2018-08-03 | 145,392 | 32.1 GW | 62.0 GW (2 Aug 2006) |
| PJM West (PJMW) | 2002-04-01 → 2018-08-03 | 143,232 | 5.6 GW | 9.6 GW |
| American Electric Power (AEP) | 2004-10-01 → 2018-08-03 | 121,296 | 15.5 GW | 25.7 GW |
| Dominion Virginia Power (DOM) | 2005-05-01 → 2018-08-03 | 116,208 | 10.9 GW | 21.7 GW |

Cleaning: 4 duplicate timestamps per region (daylight-saving changes) were averaged; missing hours (23–30 per region) were restored and gaps of up to 3 hours interpolated. No longer gaps remained.

---

## Model Performance

Test period: 2017-01-01 → 2018-08-03, never used for training, tuning or model selection.

**PJM East, day-ahead (main study)**

| Model | MAE (MW) | MAPE | Selected on validation |
|---|---|---|---|
| **Gradient boosting** | **1,871** | **5.91%** | ✓ |
| Ridge regression | 1,962 | 6.27% | |
| Naive (same hour yesterday) | 2,300 | 7.32% | |
| Seasonal naive (same hour last week) | 3,511 | 10.99% | |

**All regions (selected model vs. naive baseline)**

| Region | Horizon | Selected model | MAPE | Naive MAPE | Improvement in MAE |
|---|---|---|---|---|---|
| PJM East | Day-ahead | Gradient boosting | 5.91% | 7.32% | 19% |
| PJM West | Day-ahead | Gradient boosting | 5.46% | 6.76% | 17% |
| AEP | Day-ahead | Gradient boosting | 4.91% | 6.33% | 22% |
| Dominion | Day-ahead | Ridge regression | 7.32% | 8.03% | 8% |
| PJM East | Week-ahead | Gradient boosting | 9.66% | 10.99%* | 14% |
| PJM West | Week-ahead | Gradient boosting | 8.75% | 10.63%* | 17% |
| AEP | Week-ahead | Gradient boosting | 8.89% | 9.77%* | 11% |
| Dominion | Week-ahead | Gradient boosting | 11.00% | 13.75%* | 18% |

\* Week-ahead baseline is the seasonal naive (same hour last week), since yesterday is not yet known a week ahead.

**Forecast range.** The quantile models are meant to bracket 80% of hours. On the test period they held only **52–68%** (59% for PJM East day-ahead). The range is too narrow and should be read as a rough guide; see Limitations.

**Where errors concentrate (PJM East, day-ahead).** Errors peak in the late afternoon (3–6 pm, about 6.5%) and in January, June and July (about 7%), when weather drives demand. Spring and autumn months are near 4%. Two of the five worst test days were 5–6 January 2018. By permutation importance, the load 24 hours earlier is by far the most useful input, followed by day of week and hour of day.

---

## Project Architecture

```
electricity-consumption-forecasting/
├── app.py                     # Streamlit dashboard
├── src/
│   ├── config.py              # paths, regions, split dates, horizons, tuning grids
│   ├── preprocessing.py       # load raw CSVs, de-duplicate, fill gaps, save clean parquet + summary
│   ├── eda.py                 # EDA figures (reports/figures)
│   ├── features.py            # horizon-aware lag, rolling and calendar/holiday features
│   ├── train.py               # baselines, tuning on 2016, model selection, refit, quantile models
│   ├── evaluation.py          # test-period metrics, interval coverage, error analysis, importance
│   ├── predict.py             # forecast any day with the saved models
│   └── theme.py               # shared dashboard design system
├── tests/test_forecasting.py  # cleaning and no-look-ahead feature tests
├── data/raw/                  # Kaggle CSVs (not committed)
├── data/processed/            # cleaned parquet files (not committed)
├── models/                    # one bundle per region and horizon (.pkl)
├── reports/                   # metrics CSVs, forecasts, figures
└── screenshots/               # dashboard screenshots
```

---

## Installation and Setup

```powershell
git clone https://github.com/tusharrkabadi1/Electricity-Consumption-Forecasting.git
cd Electricity-Consumption-Forecasting
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the dataset from Kaggle and place the `*_hourly.csv` files in `data/raw/`.

---

## Usage

```powershell
python -m src.preprocessing   # clean data -> data/processed/, reports/dataset_summary.json
python -m src.eda             # figures -> reports/figures/
python -m src.train           # tune on 2016, save models/ (about 10-20 minutes on a laptop CPU)
python -m src.evaluation      # test-period results -> reports/
python -m src.predict         # example: forecast for 4 July 2018
pytest -q                     # run the tests
streamlit run app.py          # open the dashboard
```

---

## Limitations

- **No weather input.** Temperature is the main driver of extreme demand, so heat waves and cold snaps produce the largest errors and are only picked up once they appear in the load itself.
- **Under-calibrated forecast range.** The nominal 80% range covers 52–68% of hours on the test period.
- **Old data.** The series ends in August 2018; demand patterns (rooftop solar, electric vehicles, post-2020 work patterns) may have shifted.
- **Independent models.** Each region and horizon has its own model; nothing is shared across regions.
- **Point-in-time realism.** Features use actual past loads; a real operator might only have preliminary metered values.

---

## Future Improvements

- Add hourly temperature (actuals for backtesting, weather forecasts in production).
- Calibrate the forecast range with conformal prediction on a held-out year.
- Try a global model across all regions, and deep-learning sequence models (for example N-BEATS or a temporal convolutional network).
- Rolling-origin backtesting across several years instead of a single test period.
- Report cost-weighted error (under-forecasting peak hours is more expensive than over-forecasting at night).
