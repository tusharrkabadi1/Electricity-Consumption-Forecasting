import numpy as np
import pandas as pd
import pytest

from src.preprocessing import clean_series
from src.features import build_features, feature_columns, lag_hours
from src.train import forecast_metrics


def hourly(n_hours=24 * 30, start="2016-01-01 00:00"):
    ts = pd.date_range(start, periods=n_hours, freq="h")
    load = 1000 + 200 * np.sin(2 * np.pi * ts.hour / 24) + np.arange(n_hours) * 0.1
    return pd.DataFrame({"timestamp": ts, "load_mw": load})


def test_duplicates_averaged_and_short_gaps_filled():
    raw = hourly(48).rename(columns={})
    raw = pd.concat([raw, raw.iloc[[5]].assign(load_mw=raw.loc[5, "load_mw"] + 100)])   # duplicate hour
    raw = raw.drop(index=[10, 11])                                                        # 2-hour gap
    clean, stats = clean_series(raw)
    assert stats["duplicate_timestamps"] == 1
    assert stats["interpolated_hours"] == 2 and stats["still_missing_hours"] == 0
    assert len(clean) == 48
    assert clean["timestamp"].is_unique


def test_long_gaps_are_not_invented():
    raw = hourly(48).drop(index=range(10, 20))     # 10-hour gap
    clean, stats = clean_series(raw)
    assert stats["still_missing_hours"] == 10


@pytest.mark.parametrize("horizon", [24, 168])
def test_features_never_use_load_newer_than_the_horizon(horizon):
    frame = hourly(24 * 40)
    features = build_features(frame, horizon)
    assert min(lag_hours(horizon)) == horizon
    # change the most recent `horizon` hours: features of the last row must not move
    changed = frame.copy()
    changed.loc[changed.index[-horizon:], "load_mw"] += 10_000
    after = build_features(changed, horizon)
    cols = [c for c in feature_columns(horizon)]
    pd.testing.assert_series_equal(features[cols].iloc[-1], after[cols].iloc[-1])


def test_calendar_flags_holidays():
    frame = hourly(24 * 10, start="2016-07-01 00:00")
    features = build_features(frame.assign(load_mw=1.0), 24)
    july4 = features[features["timestamp"].dt.date == pd.Timestamp("2016-07-04").date()]
    assert (july4["is_holiday"] == 1).all()


def test_forecast_metrics():
    result = forecast_metrics([100, 200], [110, 190])
    assert result["MAE (MW)"] == pytest.approx(10)
    assert result["MAPE (%)"] == pytest.approx(7.5)
    assert result["Bias (MW)"] == pytest.approx(0)
