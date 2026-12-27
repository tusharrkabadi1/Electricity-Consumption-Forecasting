import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    REGIONS,
    HORIZONS,
    TRAIN_END,
    VALIDATION_END,
    HGB_GRID,
    HGB_MAX_ITER,
    RIDGE_ALPHAS,
    INTERVAL_QUANTILES,
    RANDOM_STATE,
    MODELS_DIR,
    REPORTS_DIR,
    TUNING_FILE,
    VALIDATION_FILE,
    clean_path,
    model_path,
)
from src.features import build_features, feature_columns, CATEGORICAL_FEATURES


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def forecast_metrics(actual, forecast):
    actual, forecast = np.asarray(actual), np.asarray(forecast)
    error = forecast - actual
    return {
        "MAE (MW)": float(np.mean(np.abs(error))),
        "RMSE (MW)": float(np.sqrt(np.mean(error ** 2))),
        "MAPE (%)": float(np.mean(np.abs(error) / actual) * 100),
        "Bias (MW)": float(np.mean(error)),
    }


# --------------------------------------------------
# MODELS
# --------------------------------------------------

def naive_forecasts(frame, horizon):
    """Baselines: the most recent known value at the same hour of day / of week."""
    out = {"Seasonal naive (same hour last week)": frame[f"lag_{max(168, horizon)}"]}
    if horizon <= 24:
        out["Naive (same hour yesterday)"] = frame["lag_24"]
    return out


def make_ridge(horizon, alpha):
    numeric = [c for c in feature_columns(horizon) if c not in CATEGORICAL_FEATURES]
    pre = ColumnTransformer([
        ("calendar", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("numeric", StandardScaler(), numeric),
    ])
    return make_pipeline(pre, Ridge(alpha=alpha))


def make_hgb(params, loss="squared_error", quantile=None):
    return HistGradientBoostingRegressor(
        loss=loss, quantile=quantile, max_iter=HGB_MAX_ITER, early_stopping=False,
        l2_regularization=1.0, random_state=RANDOM_STATE,
        categorical_features=[0, 1, 2],       # hour, day_of_week, month come first
        **params,
    )


if __name__ == "__main__":

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    tuning_rows, comparison_rows = [], []

    for region in REGIONS:
        series = pd.read_parquet(clean_path(region))
        for horizon_name, horizon in HORIZONS.items():
            frame = build_features(series, horizon)
            cols = feature_columns(horizon)
            train = frame[frame["timestamp"] <= TRAIN_END]
            val = frame[(frame["timestamp"] > TRAIN_END) & (frame["timestamp"] <= VALIDATION_END)]
            print(f"\n{region} · {horizon_name} ({horizon} h): train {len(train):,} h | validation {len(val):,} h")

            candidates = {}
            for name, forecast in naive_forecasts(val, horizon).items():
                candidates[name] = (forecast_metrics(val["load_mw"], forecast), None)

            best_ridge = None
            for alpha in RIDGE_ALPHAS:
                model = make_ridge(horizon, alpha).fit(train[cols], train["load_mw"])
                result = forecast_metrics(val["load_mw"], model.predict(val[cols]))
                tuning_rows.append({"Region": region, "Horizon": horizon_name, "Model": "Ridge regression",
                                    "Setting": f"alpha={alpha}", **result})
                if best_ridge is None or result["MAE (MW)"] < best_ridge[0]["MAE (MW)"]:
                    best_ridge = (result, alpha)
            candidates["Ridge regression"] = (best_ridge[0], best_ridge[1])

            best_hgb = None
            for params in HGB_GRID:
                start = time.time()
                model = make_hgb(params).fit(train[cols], train["load_mw"])
                result = forecast_metrics(val["load_mw"], model.predict(val[cols]))
                tuning_rows.append({"Region": region, "Horizon": horizon_name, "Model": "Gradient boosting",
                                    "Setting": str(params), **result})
                print(f"  HGB {params} MAE {result['MAE (MW)']:.1f} ({time.time() - start:.0f}s)")
                if best_hgb is None or result["MAE (MW)"] < best_hgb[0]["MAE (MW)"]:
                    best_hgb = (result, params)
            candidates["Gradient boosting"] = (best_hgb[0], best_hgb[1])

            for name, (result, setting) in candidates.items():
                comparison_rows.append({"Region": region, "Horizon": horizon_name, "Model": name,
                                        "Setting": "" if setting is None else str(setting), **result})
                print(f"  {name:<38} MAE {result['MAE (MW)']:>7.1f} MW | MAPE {result['MAPE (%)']:.2f}%")
            best_name = min(candidates, key=lambda n: candidates[n][0]["MAE (MW)"])
            print(f"  -> selected: {best_name}")

            # Refit the learned models on train + validation, plus quantile models for an 80% interval
            history = frame[frame["timestamp"] <= VALIDATION_END]
            bundle = {
                "region": region, "horizon": horizon, "horizon_name": horizon_name, "features": cols,
                "best": best_name,
                "ridge": make_ridge(horizon, best_ridge[1]).fit(history[cols], history["load_mw"]),
                "hgb": make_hgb(best_hgb[1]).fit(history[cols], history["load_mw"]),
                "hgb_params": best_hgb[1],
            }
            for q in INTERVAL_QUANTILES:
                bundle[f"q{int(q * 100)}"] = make_hgb(best_hgb[1], loss="quantile", quantile=q).fit(
                    history[cols], history["load_mw"])
            joblib.dump(bundle, model_path(region, horizon_name), compress=3)

    pd.DataFrame(tuning_rows).to_csv(TUNING_FILE, index=False)
    pd.DataFrame(comparison_rows).to_csv(VALIDATION_FILE, index=False)
    print(f"\nSaved models to {MODELS_DIR}/ and validation results to {VALIDATION_FILE}")
