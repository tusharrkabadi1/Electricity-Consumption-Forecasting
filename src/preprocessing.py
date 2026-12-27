import json
import os

import numpy as np
import pandas as pd

from src.config import (
    RAW_DIR,
    REGIONS,
    REGION_NAMES,
    PROCESSED_DIR,
    REPORTS_DIR,
    DATASET_SUMMARY_FILE,
    MAX_INTERPOLATE_HOURS,
    clean_path,
)


def load_region(region):
    raw = pd.read_csv(f"{RAW_DIR}/{region}_hourly.csv", parse_dates=["Datetime"])
    return raw.rename(columns={"Datetime": "timestamp", f"{region}_MW": "load_mw"})


def clean_series(raw):
    """
    Hourly series with one row per hour:
    - duplicate timestamps (daylight-saving fall-back) are averaged
    - missing hours are added; short gaps interpolated, long gaps left missing
    """
    stats = {"raw_rows": int(len(raw))}
    series = raw.groupby("timestamp")["load_mw"].mean().sort_index()
    stats["duplicate_timestamps"] = int(len(raw) - len(series))

    full_index = pd.date_range(series.index.min(), series.index.max(), freq="h")
    series = series.reindex(full_index)
    missing = series.isna()
    stats["missing_hours"] = int(missing.sum())

    # length of each run of missing hours
    run_id = (missing != missing.shift()).cumsum()
    run_length = missing.groupby(run_id).transform("sum")
    fillable = missing & (run_length <= MAX_INTERPOLATE_HOURS)
    interpolated = series.interpolate(limit_area="inside")
    series = series.where(~fillable, interpolated)
    stats["interpolated_hours"] = int(fillable.sum())
    stats["still_missing_hours"] = int(series.isna().sum())

    frame = series.rename("load_mw").rename_axis("timestamp").reset_index()
    frame["interpolated"] = fillable.to_numpy()
    return frame, stats


def describe(frame):
    load = frame.set_index("timestamp")["load_mw"]
    hourly = load.groupby(load.index.hour).mean()
    monthly = load.groupby(load.index.month).mean()
    weekday = load.groupby(load.index.day_of_week).mean()
    yearly = load.resample("YS").mean().dropna()
    return {
        "start": str(load.index.min()),
        "end": str(load.index.max()),
        "hours": int(len(load)),
        "mean_mw": float(load.mean()),
        "peak_mw": float(load.max()),
        "peak_time": str(load.idxmax()),
        "min_mw": float(load.min()),
        "min_time": str(load.idxmin()),
        "by_hour": {int(k): float(v) for k, v in hourly.items()},
        "by_month": {int(k): float(v) for k, v in monthly.items()},
        "by_weekday": {int(k): float(v) for k, v in weekday.items()},
        "by_year": {str(k.year): float(v) for k, v in yearly.items()},
        "daily_peak_to_trough": float((load.resample("D").max() / load.resample("D").min()).median()),
    }


if __name__ == "__main__":

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    summary = {}

    for region in REGIONS:
        frame, stats = clean_series(load_region(region))
        frame.to_parquet(clean_path(region), index=False)
        summary[region] = {"name": REGION_NAMES[region], **stats, **describe(frame)}
        print(f"{region:<5} {stats['raw_rows']:>7,} rows | duplicates {stats['duplicate_timestamps']:>3} | "
              f"missing hours {stats['missing_hours']:>3} -> interpolated {stats['interpolated_hours']:>3}, "
              f"left missing {stats['still_missing_hours']:>3} | {summary[region]['start'][:10]} to {summary[region]['end'][:10]}")

    with open(DATASET_SUMMARY_FILE, "w") as file:
        json.dump(summary, file, indent=4)
    print("\nSaved cleaned series to", PROCESSED_DIR, "and", DATASET_SUMMARY_FILE)
