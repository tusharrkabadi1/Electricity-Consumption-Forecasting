"""Produce a forecast for any day in the data, using only what was known beforehand."""

import joblib
import pandas as pd

from src.config import MAIN_REGION, MAIN_HORIZON, INTERVAL_QUANTILES, clean_path, model_path
from src.features import build_features

LOW, HIGH = (f"q{int(q * 100)}" for q in INTERVAL_QUANTILES)


def load_bundle(region=MAIN_REGION, horizon_name=MAIN_HORIZON):
    return joblib.load(model_path(region, horizon_name))


def forecast_day(bundle, day, series=None):
    """
    24 hourly forecasts for `day` with an 80% interval.
    Every input is at least `horizon` hours older than the hour being forecast.
    """
    if series is None:
        series = pd.read_parquet(clean_path(bundle["region"]))
    frame = build_features(series, bundle["horizon"])
    day = pd.Timestamp(day).normalize()
    rows = frame[(frame["timestamp"] >= day) & (frame["timestamp"] < day + pd.Timedelta(days=1))]
    if rows.empty:
        raise ValueError(f"No data for {day.date()}")
    cols = bundle["features"]
    model = bundle["hgb"] if bundle["best"] == "Gradient boosting" else bundle["ridge"]
    return pd.DataFrame({
        "timestamp": rows["timestamp"].to_numpy(),
        "actual_mw": rows["load_mw"].to_numpy(),
        "forecast_mw": model.predict(rows[cols]),
        "low_mw": bundle[LOW].predict(rows[cols]),
        "high_mw": bundle[HIGH].predict(rows[cols]),
    })


if __name__ == "__main__":

    bundle = load_bundle()
    print(f"{bundle['region']} · {bundle['horizon_name']} · model: {bundle['best']}\n")
    result = forecast_day(bundle, "2018-07-04")
    result["error_mw"] = result["forecast_mw"] - result["actual_mw"]
    print(result.round(0).to_string(index=False))
    print(f"\nMean absolute error that day: {result['error_mw'].abs().mean():,.0f} MW")
