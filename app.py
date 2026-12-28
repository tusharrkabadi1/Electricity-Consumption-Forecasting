import ast
import json

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    REGIONS,
    REGION_NAMES,
    HORIZONS,
    MAIN_REGION,
    MAIN_HORIZON,
    TRAIN_END,
    VALIDATION_END,
    DATASET_SUMMARY_FILE,
    VALIDATION_FILE,
    TEST_METRICS_FILE,
    INTERVAL_FILE,
    ERROR_BY_HOUR_FILE,
    ERROR_BY_MONTH_FILE,
    FEATURE_IMPORTANCE_FILE,
    clean_path,
    model_path,
)
from src.features import build_features
from src.predict import LOW, HIGH
from src import theme
from src.theme import SERIES, TEXT_MUTED, show_chart


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Electricity Load Forecasting | Grid Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)
ACCENT = SERIES[3]          # yellow: electricity
theme.inject_css(ACCENT)

MODEL_COLORS = {
    "Gradient boosting": SERIES[0],
    "Ridge regression": SERIES[2],
    "Naive (same hour yesterday)": SERIES[1],
    "Seasonal naive (same hour last week)": SERIES[6],
}
INTERVAL_ROW = "80% interval (quantile GB)"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
FEATURE_LABELS = {
    "hour": "Hour of day", "day_of_week": "Day of week", "month": "Month",
    "is_weekend": "Weekend", "is_holiday": "Public holiday", "near_holiday": "Day next to a holiday",
    "doy_sin": "Season (sine)", "doy_cos": "Season (cosine)",
    "roll_mean_24": "Mean of last known 24 h", "roll_max_24": "Max of last known 24 h",
    "roll_min_24": "Min of last known 24 h", "roll_mean_168": "Mean of last known week",
}


# =========================================================
# DATA LOADING
# =========================================================
@st.cache_data
def load_json(path):
    with open(path) as file:
        return json.load(file)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_series(region):
    return pd.read_parquet(clean_path(region))


@st.cache_resource
def load_bundle(region, horizon_name):
    return joblib.load(model_path(region, horizon_name))


@st.cache_data
def test_features(region, horizon_name):
    """Feature table for the test period only (features use loads >= horizon hours old)."""
    bundle = load_bundle(region, horizon_name)
    frame = build_features(load_series(region), bundle["horizon"])
    return frame[frame["timestamp"] > VALIDATION_END].reset_index(drop=True)


def feature_label(name):
    if name.startswith("lag_"):
        hours = int(name.split("_")[1])
        if hours % 24 == 0:
            days = hours // 24
            return f"Load {days} day{'s' if days > 1 else ''} earlier"
        return f"Load {hours} h earlier"
    return FEATURE_LABELS.get(name, name)


def readable_setting(value):
    """'{'learning_rate': 0.05, 'max_leaf_nodes': 63}' -> 'learning rate 0.05, 63 leaves'; '0.1' -> 'alpha 0.1'."""
    if pd.isna(value) or str(value) in ("", "None"):
        return "—"
    text = str(value)
    if text.startswith("{"):
        params = ast.literal_eval(text)
        return f"lr {params['learning_rate']}, {params['max_leaf_nodes']} leaves"
    return f"alpha {text}"


def mw(value):
    return f"{value / 1000:,.1f} GW" if abs(value) >= 10000 else f"{value:,.0f} MW"


def view_data(frame, label="View data"):
    with st.expander(label):
        st.dataframe(frame, width="stretch", hide_index=True)


try:
    summary = load_json(DATASET_SUMMARY_FILE)
    validation = load_csv(VALIDATION_FILE)
    test_metrics = load_csv(TEST_METRICS_FILE)
    intervals = load_csv(INTERVAL_FILE)
    error_by_hour = load_csv(ERROR_BY_HOUR_FILE)
    error_by_month = load_csv(ERROR_BY_MONTH_FILE)
    importance = load_csv(FEATURE_IMPORTANCE_FILE)
except FileNotFoundError as error:
    st.error(
        f"Missing file: {error.filename}. Run the pipeline first: "
        "`python -m src.preprocessing`, `python -m src.train`, `python -m src.evaluation`."
    )
    st.stop()

point_metrics = test_metrics[test_metrics["Model"] != INTERVAL_ROW]


def result_for(region, horizon, model):
    row = point_metrics[(point_metrics["Region"] == region) & (point_metrics["Horizon"] == horizon)
                        & (point_metrics["Model"] == model)]
    return row.iloc[0]


main_rows = point_metrics[(point_metrics["Region"] == MAIN_REGION) & (point_metrics["Horizon"] == MAIN_HORIZON)]
main_best = main_rows[main_rows["Selected on validation"]].iloc[0]
main_naive = result_for(MAIN_REGION, MAIN_HORIZON, "Naive (same hour yesterday)")
main_interval = intervals[(intervals["Region"] == MAIN_REGION) & (intervals["Horizon"] == MAIN_HORIZON)].iloc[0]
gain = 1 - main_best["MAE (MW)"] / main_naive["MAE (MW)"]


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## Main model")
    st.markdown(f"**{main_best['Model']}** · {REGION_NAMES[MAIN_REGION]}")
    st.caption(f"{MAIN_HORIZON} · test MAPE {main_best['MAPE (%)']:.2f}%")
    st.markdown("## Data")
    st.markdown(f"{len(REGIONS)} US grid regions · hourly load")
    main_summary = summary[MAIN_REGION]
    st.caption(f"{main_summary['start'][:10]} → {main_summary['end'][:10]} · PJM Interconnection")
    st.markdown("## Time split")
    st.caption(f"Train: up to {TRAIN_END[:10]}")
    st.caption(f"Validation: {int(TRAIN_END[:4]) + 1}")
    st.caption(f"Test: {int(VALIDATION_END[:4]) + 1}-01-01 → {main_summary['end'][:10]}")
    st.markdown("## Status")
    theme.status_badge("Models loaded", "good")


# =========================================================
# HERO + KPI ROW
# =========================================================
theme.hero(
    "Time-series forecasting · Energy",
    "Electricity Load Forecasting",
    "Hour-by-hour demand forecasts for US power grids, a day and a week ahead, "
    "using only the information a grid operator would have had at the time.",
    chips=["Gradient boosting", "Ridge regression", "Quantile intervals", "No look-ahead features",
           "Tested on 19 unseen months"],
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Day-ahead error (MAPE)", f"{main_best['MAPE (%)']:.2f}%", f"{REGION_NAMES[MAIN_REGION]}, test period")
k2.metric("Mean absolute error", mw(main_best["MAE (MW)"]), f"average load {mw(main_summary['mean_mw'])}")
k3.metric("Better than naive", f"{gain * 100:.0f}%", "vs. same hour yesterday")
k4.metric("Hours of history", f"{main_summary['hours']:,}", f"{REGION_NAMES[MAIN_REGION]} · {len(REGIONS)} regions modelled")

overview_tab, forecast_tab, compare_tab, errors_tab, about_tab = st.tabs(
    ["Overview", "Forecast a Day", "Model Comparison", "Error Analysis", "About"]
)


# =========================================================
# OVERVIEW
# =========================================================
with overview_tab:
    region = st.selectbox("Region", REGIONS, format_func=lambda r: f"{REGION_NAMES[r]} ({r})", key="ov_region")
    info = summary[region]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average load", mw(info["mean_mw"]))
    c2.metric("Record peak", mw(info["peak_mw"]), info["peak_time"][:16])
    c3.metric("Daily peak ÷ trough", f"{info['daily_peak_to_trough']:.2f}×", "average day")
    c4.metric("Gaps filled", f"{info['interpolated_hours']} h", f"{info['duplicate_timestamps']} duplicate hours removed")

    theme.section("Load over time", "Daily average load across the full history. Shaded areas show the time split.")
    daily = load_series(region).set_index("timestamp")["load_mw"].resample("D").mean().reset_index()
    fig = go.Figure(go.Scatter(x=daily["timestamp"], y=daily["load_mw"], mode="lines",
                               line=dict(width=1.2, color=SERIES[0]), name="Daily average",
                               hovertemplate="%{x|%d %b %Y}<br>%{y:,.0f} MW<extra></extra>"))
    fig.add_vrect(x0=pd.Timestamp(TRAIN_END), x1=pd.Timestamp(VALIDATION_END), fillcolor=SERIES[3], opacity=0.10,
                  line_width=0, annotation_text="Validation", annotation_position="top left",
                  annotation_font_color=TEXT_MUTED)
    fig.add_vrect(x0=pd.Timestamp(VALIDATION_END), x1=daily["timestamp"].max(), fillcolor=SERIES[2], opacity=0.12,
                  line_width=0, annotation_text="Test", annotation_position="top right",
                  annotation_font_color=TEXT_MUTED)
    fig.update_layout(yaxis_title="Load (MW)", showlegend=False)
    show_chart(fig, height=360)

    left, mid, right = st.columns(3)
    with left:
        by_hour = pd.Series(info["by_hour"]).astype(float)
        fig = go.Figure(go.Scatter(x=list(range(24)), y=by_hour.values, mode="lines+markers",
                                   line=dict(color=SERIES[0]), hovertemplate="%{x}:00<br>%{y:,.0f} MW<extra></extra>"))
        fig.update_layout(title="By hour of day", xaxis=dict(title="Hour", dtick=3), yaxis_title="MW")
        show_chart(fig, height=300)
    with mid:
        by_weekday = pd.Series(info["by_weekday"]).astype(float)
        fig = go.Figure(go.Bar(x=DAYS, y=by_weekday.values,
                               marker_color=[SERIES[0]] * 5 + [SERIES[1]] * 2,
                               hovertemplate="%{x}<br>%{y:,.0f} MW<extra></extra>"))
        fig.update_layout(title="By day of week", yaxis_title="MW")
        show_chart(fig, height=300)
    with right:
        by_month = pd.Series(info["by_month"]).astype(float)
        fig = go.Figure(go.Bar(x=MONTHS, y=by_month.values, marker_color=SERIES[0],
                               hovertemplate="%{x}<br>%{y:,.0f} MW<extra></extra>"))
        fig.update_layout(title="By month", yaxis_title="MW")
        show_chart(fig, height=300)

    theme.callout(
        "Demand follows three clear cycles: daily (low around 4 am, high in the early evening), weekly "
        "(weekends are lower) and yearly (peaks in summer for air conditioning and in winter for heating). "
        "These cycles are why calendar features and the load from the same hour yesterday carry most of the signal."
    )


# =========================================================
# FORECAST A DAY
# =========================================================
with forecast_tab:
    theme.section("Forecast any day in the test period",
                  "The models never saw these days during training or tuning. Each forecast uses only loads "
                  "that were known at least one day (or one week) before the hour being forecast.")

    f1, f2, f3 = st.columns([1.2, 1, 1])
    region = f1.selectbox("Region", REGIONS, format_func=lambda r: f"{REGION_NAMES[r]} ({r})", key="fc_region")
    horizon_name = f2.radio("Forecast made", list(HORIZONS), horizontal=True, key="fc_horizon",
                            format_func=lambda h: f"{h} ({HORIZONS[h]} h)")
    features = test_features(region, horizon_name)
    first_day = features["timestamp"].min().date()
    last_day = (features["timestamp"].max() - pd.Timedelta(hours=23)).date()
    day = f3.date_input("Day", value=pd.Timestamp("2018-07-04").date(), min_value=first_day, max_value=last_day)

    bundle = load_bundle(region, horizon_name)
    start = pd.Timestamp(day)
    rows = features[(features["timestamp"] >= start) & (features["timestamp"] < start + pd.Timedelta(days=1))]
    cols = bundle["features"]
    model = bundle["hgb"] if bundle["best"] == "Gradient boosting" else bundle["ridge"]
    result = pd.DataFrame({
        "Hour": rows["timestamp"].dt.strftime("%H:00").to_numpy(),
        "Actual (MW)": rows["load_mw"].to_numpy(),
        "Forecast (MW)": model.predict(rows[cols]),
        "Low (MW)": bundle[LOW].predict(rows[cols]),
        "High (MW)": bundle[HIGH].predict(rows[cols]),
    })
    error = result["Forecast (MW)"] - result["Actual (MW)"]
    inside = result["Actual (MW)"].between(result["Low (MW)"], result["High (MW)"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Forecast peak", mw(result["Forecast (MW)"].max()),
              f"actual {mw(result['Actual (MW)'].max())}")
    m2.metric("Mean absolute error", mw(error.abs().mean()),
              f"{(error.abs() / result['Actual (MW)']).mean() * 100:.1f}% of load")
    m3.metric("Bias", f"{error.mean():+,.0f} MW", "over-forecast" if error.mean() > 0 else "under-forecast")
    m4.metric("Hours inside range", f"{inside.sum()} / {len(result)}", "nominal 80% range")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=result["Hour"], y=result["High (MW)"], mode="lines", line=dict(width=0),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=result["Hour"], y=result["Low (MW)"], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(51, 140, 237, 0.18)", name="Forecast range",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=result["Hour"], y=result["Forecast (MW)"], mode="lines+markers", name="Forecast",
                             line=dict(color=SERIES[0], width=2.5),
                             hovertemplate="%{x}<br>Forecast %{y:,.0f} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=result["Hour"], y=result["Actual (MW)"], mode="lines+markers", name="Actual",
                             line=dict(color=SERIES[1], width=2, dash="dot"),
                             hovertemplate="%{x}<br>Actual %{y:,.0f} MW<extra></extra>"))
    fig.update_layout(title=f"{REGION_NAMES[region]} · {pd.Timestamp(day):%A %d %B %Y} · model: {bundle['best']}",
                      yaxis_title="Load (MW)", xaxis=dict(dtick=2), hovermode="x unified")
    show_chart(fig, height=430)
    st.caption(
        "The shaded range comes from two quantile gradient-boosting models (10th and 90th percentile). "
        "It is meant to hold 80% of hours, but on the test period it held only about 52–68% (see Error Analysis), "
        "so treat it as a rough guide, not a guarantee."
    )
    view_data(result.round(0), "View hourly forecast")


# =========================================================
# MODEL COMPARISON
# =========================================================
with compare_tab:
    region = st.selectbox("Region", REGIONS, format_func=lambda r: f"{REGION_NAMES[r]} ({r})", key="cmp_region")

    left, right = st.columns(2)
    for column, horizon_name in zip((left, right), HORIZONS):
        with column:
            rows = point_metrics[(point_metrics["Region"] == region) & (point_metrics["Horizon"] == horizon_name)]
            rows = rows.sort_values("MAE (MW)", ascending=False)
            labels = [f"{m}  ✓" if s else m for m, s in zip(rows["Model"], rows["Selected on validation"])]
            fig = go.Figure(go.Bar(
                x=rows["MAE (MW)"], y=labels, orientation="h",
                marker_color=[MODEL_COLORS.get(m, SERIES[7]) for m in rows["Model"]],
                text=[f"{v:,.0f} MW · {p:.1f}%" for v, p in zip(rows["MAE (MW)"], rows["MAPE (%)"])],
                textposition="outside", cliponaxis=False,
                hovertemplate="%{y}<br>MAE %{x:,.0f} MW<extra></extra>"))
            fig.update_layout(title=f"{horizon_name} · test-period error (lower is better)",
                              xaxis=dict(title="Mean absolute error (MW)", range=[0, rows["MAE (MW)"].max() * 1.5]))
            show_chart(fig, height=300)
    st.caption("✓ marks the model chosen on the 2016 validation year, before the test period was looked at.")

    theme.section("Day-ahead accuracy across all regions",
                  "The same method, tuned separately for each region, compared with the naive baseline.")
    rows = []
    for r in REGIONS:
        chosen = point_metrics[(point_metrics["Region"] == r) & (point_metrics["Horizon"] == MAIN_HORIZON)
                               & point_metrics["Selected on validation"]].iloc[0]
        naive = result_for(r, MAIN_HORIZON, "Naive (same hour yesterday)")
        rows.append({"Region": f"{REGION_NAMES[r]} ({r})", "Selected model": chosen["Model"],
                     "MAPE (%)": round(chosen["MAPE (%)"], 2), "MAE (MW)": round(chosen["MAE (MW)"]),
                     "Naive MAPE (%)": round(naive["MAPE (%)"], 2),
                     "Improvement over naive": f"{(1 - chosen['MAE (MW)'] / naive['MAE (MW)']) * 100:.0f}%"})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    theme.section("Validation results (used to choose the model)", "2016, after tuning on 2002–2015.")
    shown = validation[validation["Region"] == region][["Horizon", "Model", "Setting", "MAE (MW)", "MAPE (%)",
                                                        "RMSE (MW)", "Bias (MW)"]].copy()
    shown["Setting"] = shown["Setting"].map(readable_setting)
    st.dataframe(shown.round(2), width="stretch", hide_index=True)

    theme.callout(
        "Gradient boosting wins three of the four day-ahead comparisons, most likely because it can learn "
        "interactions such as 'weekday afternoons in July' that a linear model cannot. A week ahead, the recent-load signal is much weaker and the simpler "
        "ridge regression is as good or slightly better on the test period, so the extra complexity buys little there."
    )


# =========================================================
# ERROR ANALYSIS
# =========================================================
with errors_tab:
    theme.section(f"Where the main model goes wrong",
                  f"{REGION_NAMES[MAIN_REGION]}, {MAIN_HORIZON.lower()}, {main_best['Model'].lower()}, test period.")
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Bar(x=error_by_hour["hour"], y=error_by_hour["pct_error"], marker_color=SERIES[0],
                               hovertemplate="%{x}:00<br>%{y:.2f}% error<extra></extra>"))
        fig.update_layout(title="Average error by hour of day", xaxis=dict(title="Hour", dtick=3),
                          yaxis_title="Mean absolute % error")
        show_chart(fig, height=320)
    with right:
        fig = go.Figure(go.Bar(x=[MONTHS[m - 1] for m in error_by_month["month"]], y=error_by_month["pct_error"],
                               marker_color=SERIES[0], hovertemplate="%{x}<br>%{y:.2f}% error<extra></extra>"))
        fig.update_layout(title="Average error by month", yaxis_title="Mean absolute % error")
        show_chart(fig, height=320)

    left, right = st.columns([1.2, 1])
    with left:
        top = importance.head(10).iloc[::-1]
        fig = go.Figure(go.Bar(x=top["MAE increase (MW)"], y=[feature_label(f) for f in top["feature"]],
                               orientation="h", marker_color=SERIES[2],
                               error_x=dict(type="data", array=top["std"], color=TEXT_MUTED, thickness=1),
                               hovertemplate="%{y}<br>+%{x:,.0f} MW error when shuffled<extra></extra>"))
        fig.update_layout(title="What the model relies on (permutation importance)",
                          xaxis_title="Increase in MAE when the input is shuffled (MW)")
        show_chart(fig, height=380)
    with right:
        table = intervals.copy()
        table["Region"] = table["Region"].map(lambda r: f"{r}")
        table["Coverage"] = (table["Interval coverage"] * 100).round(1).astype(str) + "%"
        table["Mean width"] = table["Mean interval width (MW)"].round(0).astype(int).map(lambda v: f"{v:,} MW")
        theme.section("Prediction range coverage", "Share of actual hours inside the nominal 80% range.")
        st.dataframe(table[["Region", "Horizon", "Coverage", "Mean width"]], width="stretch", hide_index=True)
        theme.callout(
            f"The range is too narrow: on {REGION_NAMES[MAIN_REGION]} day-ahead it held "
            f"{main_interval['Interval coverage'] * 100:.0f}% of hours instead of 80%. The quantile models were fitted "
            "on the same years as the point model and are over-confident on new data. A calibration step "
            "(for example conformal prediction on a held-out year) would fix this."
        )

    theme.callout(
        "Errors are largest in the late-afternoon peak (3–6 pm, about 6.5%) and in January, June and July "
        "(about 7%), when weather drives demand; spring and autumn months are near 4%. The model has no "
        "temperature input, so cold snaps and heat waves (two of the five worst test days were 5–6 January 2018) "
        "are only seen once they show up in the load itself."
    )


# =========================================================
# ABOUT
# =========================================================
with about_tab:
    theme.section("About this project")
    c1, c2, c3 = st.columns(3)
    with c1:
        theme.card("Problem",
                   "Grid operators must schedule power plants before demand arrives. This project forecasts "
                   "hourly load 24 hours and 168 hours ahead, the two horizons used for day-ahead and "
                   "week-ahead planning.")
    with c2:
        theme.card("Data",
                   "PJM Interconnection hourly load (Kaggle 'Hourly Energy Consumption'): PJM East, PJM West, "
                   "American Electric Power and Dominion. Duplicate hours removed; gaps of up to 3 hours "
                   "interpolated.")
    with c3:
        theme.card("Method",
                   "Calendar and holiday features plus lagged loads that respect the horizon (nothing newer "
                   "than 24 h or 168 h). Two naive baselines, ridge regression and gradient boosting, tuned on "
                   "2016 and tested on 2017–2018.")

    theme.section("Models compared")
    models = pd.DataFrame([
        {"Model": "Naive (same hour yesterday)", "Role": "Baseline", "Why": "What a planner gets for free; day-ahead only."},
        {"Model": "Seasonal naive (same hour last week)", "Role": "Baseline", "Why": "Captures the weekly cycle."},
        {"Model": "Ridge regression", "Role": "Candidate", "Why": "Fast, stable, one-hot calendar plus lags."},
        {"Model": "Gradient boosting (HistGradientBoosting)", "Role": "Candidate",
         "Why": "Learns non-linear calendar × load interactions."},
        {"Model": "Quantile gradient boosting (10th, 90th)", "Role": "Range", "Why": "Gives a forecast range."},
    ])
    st.dataframe(models, width="stretch", hide_index=True)

    theme.section("Limitations")
    st.markdown(
        "- No weather input, so extreme temperature days have the largest errors.\n"
        "- The forecast range is under-calibrated (about 52–68% coverage instead of 80%).\n"
        "- Data ends in August 2018; demand patterns may have shifted since.\n"
        "- One model per region and horizon; no hierarchical or multi-region model."
    )
    theme.footer("Electricity Load Forecasting · ML portfolio project · data: PJM Interconnection via Kaggle")
