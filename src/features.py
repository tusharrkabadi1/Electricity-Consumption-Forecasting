"""
Forecasting features. For a horizon of h hours, every feature for hour t only
uses loads from t-h or earlier, i.e. what was known when the forecast was made.
"""

import holidays
import numpy as np
import pandas as pd

CALENDAR_FEATURES = ["hour", "day_of_week", "month", "is_weekend", "is_holiday",
                     "near_holiday", "doy_sin", "doy_cos"]
CATEGORICAL_FEATURES = ["hour", "day_of_week", "month"]


def lag_hours(horizon):
    """Recent hours, the same hour one and two days before that, and the same hour 1-2 weeks back."""
    week = max(168, horizon)
    return sorted({horizon, horizon + 1, horizon + 2, horizon + 24, week, week + 168})


def lag_features(horizon):
    return [f"lag_{h}" for h in lag_hours(horizon)] + [
        "roll_mean_24", "roll_max_24", "roll_min_24", "roll_mean_168"]


def feature_columns(horizon):
    return CALENDAR_FEATURES + lag_features(horizon)


def us_holidays(years):
    return pd.to_datetime(list(holidays.US(years=years).keys()))


def add_calendar(frame):
    frame = frame.copy()
    ts = frame["timestamp"]
    frame["hour"] = ts.dt.hour
    frame["day_of_week"] = ts.dt.day_of_week
    frame["month"] = ts.dt.month
    frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)
    days = ts.dt.normalize()
    holiday_days = us_holidays(range(ts.dt.year.min(), ts.dt.year.max() + 1))
    frame["is_holiday"] = days.isin(holiday_days).astype(int)
    near = holiday_days.append([holiday_days - pd.Timedelta(days=1), holiday_days + pd.Timedelta(days=1)])
    frame["near_holiday"] = (days.isin(near) & ~days.isin(holiday_days)).astype(int)
    day_of_year = ts.dt.day_of_year
    frame["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    frame["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return frame


def build_features(frame, horizon):
    """Calendar + lagged loads for every hour; rows without full history are dropped."""
    frame = add_calendar(frame.sort_values("timestamp").reset_index(drop=True))
    load = frame["load_mw"]
    for h in lag_hours(horizon):
        frame[f"lag_{h}"] = load.shift(h)
    known = load.shift(horizon)          # newest value available at forecast time
    frame["roll_mean_24"] = known.rolling(24).mean()
    frame["roll_max_24"] = known.rolling(24).max()
    frame["roll_min_24"] = known.rolling(24).min()
    frame["roll_mean_168"] = known.rolling(168).mean()
    return frame.dropna(subset=feature_columns(horizon) + ["load_mw"]).reset_index(drop=True)
