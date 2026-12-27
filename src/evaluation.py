import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import (
    REGIONS,
    HORIZONS,
    MAIN_REGION,
    MAIN_HORIZON,
    VALIDATION_END,
    INTERVAL_QUANTILES,
    RANDOM_STATE,
    TEST_METRICS_FILE,
    ERROR_BY_HOUR_FILE,
    ERROR_BY_MONTH_FILE,
    INTERVAL_FILE,
    TEST_FORECASTS_FILE,
    FEATURE_IMPORTANCE_FILE,
    clean_path,
    model_path,
)
from src.features import build_features
from src.train import forecast_metrics, naive_forecasts

LOW, HIGH = (f"q{int(q * 100)}" for q in INTERVAL_QUANTILES)


def test_forecasts(region, horizon_name):
    """All models' forecasts for the test period (after the validation year)."""
    bundle = joblib.load(model_path(region, horizon_name))
    frame = build_features(pd.read_parquet(clean_path(region)), bundle["horizon"])
    test = frame[frame["timestamp"] > VALIDATION_END].reset_index(drop=True)
    cols = bundle["features"]
    out = pd.DataFrame({"timestamp": test["timestamp"], "actual": test["load_mw"]})
    for name, forecast in naive_forecasts(test, bundle["horizon"]).items():
        out[name] = forecast.to_numpy()
    out["Ridge regression"] = bundle["ridge"].predict(test[cols])
    out["Gradient boosting"] = bundle["hgb"].predict(test[cols])
    out["low"] = bundle[LOW].predict(test[cols])
    out["high"] = bundle[HIGH].predict(test[cols])
    return out, bundle, test


if __name__ == "__main__":

    rows, saved = [], []
    for region in REGIONS:
        for horizon_name in HORIZONS:
            forecasts, bundle, test = test_forecasts(region, horizon_name)
            models = [c for c in forecasts.columns if c not in ("timestamp", "actual", "low", "high")]
            for name in models:
                result = forecast_metrics(forecasts["actual"], forecasts[name])
                rows.append({"Region": region, "Horizon": horizon_name, "Model": name,
                             "Selected on validation": name == bundle["best"], **result})
            inside = forecasts["actual"].between(forecasts["low"], forecasts["high"])
            rows.append({"Region": region, "Horizon": horizon_name, "Model": "80% interval (quantile GB)",
                         "Selected on validation": False, "Interval coverage": float(inside.mean()),
                         "Mean interval width (MW)": float((forecasts["high"] - forecasts["low"]).mean())})

            if region == MAIN_REGION:
                forecasts.insert(0, "horizon", horizon_name)
                saved.append(forecasts)
                if horizon_name == MAIN_HORIZON:
                    main, main_bundle, main_test = forecasts, bundle, test

    results = pd.DataFrame(rows)
    results.to_csv(TEST_METRICS_FILE, index=False)
    pd.concat(saved).to_parquet(TEST_FORECASTS_FILE, index=False)

    show = results[results["Model"] != "80% interval (quantile GB)"]
    print("Test period: 2017-01-01 to 2018-08-02 (never used for training or tuning)\n")
    for (region, horizon), group in show.groupby(["Region", "Horizon"], sort=False):
        print(f"{region} · {horizon}")
        for _, r in group.sort_values("MAE (MW)").iterrows():
            flag = "  <- selected" if r["Selected on validation"] else ""
            print(f"   {r['Model']:<38} MAE {r['MAE (MW)']:>7.1f} | MAPE {r['MAPE (%)']:>5.2f}% | RMSE {r['RMSE (MW)']:>7.1f}{flag}")
    coverage = results[results["Model"] == "80% interval (quantile GB)"]
    coverage[["Region", "Horizon", "Interval coverage", "Mean interval width (MW)"]].to_csv(INTERVAL_FILE, index=False)
    print("\n80% prediction interval, share of actual loads inside it:")
    print(coverage[["Region", "Horizon", "Interval coverage", "Mean interval width (MW)"]].round(3).to_string(index=False))

    # Where does the main model go wrong? (PJME, day-ahead, selected model)
    best = main_bundle["best"]
    main = main.assign(abs_error=(main[best] - main["actual"]).abs(),
                       pct_error=(main[best] - main["actual"]).abs() / main["actual"] * 100)
    by_hour = main.groupby(main["timestamp"].dt.hour)[["abs_error", "pct_error"]].mean().rename_axis("hour")
    by_month = main.groupby(main["timestamp"].dt.month)[["abs_error", "pct_error"]].mean().rename_axis("month")
    by_hour.reset_index().to_csv(ERROR_BY_HOUR_FILE, index=False)
    by_month.reset_index().to_csv(ERROR_BY_MONTH_FILE, index=False)
    worst = main.set_index("timestamp")["abs_error"].resample("D").mean().nlargest(5)
    print(f"\n{MAIN_REGION} {MAIN_HORIZON} ({best}): worst days by mean absolute error")
    print(worst.round(0).to_string())

    # Which inputs matter? Permutation importance on a sample of the test period
    sample = main_test.sample(5000, random_state=RANDOM_STATE)
    imp = permutation_importance(main_bundle["hgb"], sample[main_bundle["features"]], sample["load_mw"],
                                 scoring="neg_mean_absolute_error", n_repeats=5, random_state=RANDOM_STATE)
    importance = pd.DataFrame({"feature": main_bundle["features"], "MAE increase (MW)": imp.importances_mean,
                               "std": imp.importances_std}).sort_values("MAE increase (MW)", ascending=False)
    importance.to_csv(FEATURE_IMPORTANCE_FILE, index=False)
    print("\nMost important inputs (MAE increase when shuffled):")
    print(importance.head(8).round(1).to_string(index=False))
    print(f"\nSaved: {TEST_METRICS_FILE} | {TEST_FORECASTS_FILE} | {INTERVAL_FILE} | {FEATURE_IMPORTANCE_FILE}")
