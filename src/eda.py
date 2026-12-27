import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import MAIN_REGION, REGIONS, FIGURES_DIR, clean_path

SURFACE = "#151b23"
GRID = "#262f3a"
TEXT = "#eef2f6"
MUTED = "#9aa7b4"
COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05"]


def styled_axes(figsize=(10, 4.5)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    return fig, ax


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, name), dpi=140, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":

    os.makedirs(FIGURES_DIR, exist_ok=True)
    frame = pd.read_parquet(clean_path(MAIN_REGION)).set_index("timestamp")
    load = frame["load_mw"]

    print(f"\n========== {MAIN_REGION} OVERVIEW ==========")
    print(f"Hours: {len(load):,} | {load.index.min()} -> {load.index.max()}")
    print(f"Mean {load.mean():,.0f} MW | peak {load.max():,.0f} MW at {load.idxmax()} | "
          f"minimum {load.min():,.0f} MW at {load.idxmin()}")

    print("\n========== SEASONALITY ==========")
    by_hour = load.groupby(load.index.hour).mean()
    by_month = load.groupby(load.index.month).mean()
    by_day = load.groupby(load.index.day_of_week).mean()
    print(f"Daily cycle: lowest at {by_hour.idxmin()}:00 ({by_hour.min():,.0f} MW), "
          f"highest at {by_hour.idxmax()}:00 ({by_hour.max():,.0f} MW)")
    print(f"Yearly cycle: highest month {by_month.idxmax()} ({by_month.max():,.0f} MW), "
          f"lowest month {by_month.idxmin()} ({by_month.min():,.0f} MW)")
    print(f"Weekend vs weekday: {by_day[5:].mean() / by_day[:5].mean() - 1:+.1%}")

    print("\n========== AUTOCORRELATION ==========")
    for lag in [1, 24, 48, 168, 8760]:
        print(f"lag {lag:>5} h: {load.autocorr(lag):.3f}")

    # Two years of daily averages
    daily = load.resample("D").mean()
    fig, ax = styled_axes((11, 4.5))
    ax.plot(daily.index, daily.values / 1000, color=COLORS[0], linewidth=0.8)
    ax.set_title(f"{MAIN_REGION}: daily average load, 2002-2018 (summer and winter peaks)")
    ax.set_ylabel("GW")
    save(fig, "daily_load.png")

    # Average day by season
    fig, ax = styled_axes()
    seasons = {"Winter (Dec-Feb)": [12, 1, 2], "Summer (Jun-Aug)": [6, 7, 8], "Spring/Autumn": [3, 4, 5, 9, 10, 11]}
    for color, (name, months) in zip(COLORS, seasons.items()):
        part = load[load.index.month.isin(months)]
        profile = part.groupby(part.index.hour).mean() / 1000
        ax.plot(profile.index, profile.values, color=color, linewidth=2, label=name)
    ax.set_title("Average day: summer has one afternoon peak, winter has morning and evening peaks")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("GW")
    ax.legend(facecolor=SURFACE, edgecolor=GRID, labelcolor=TEXT)
    save(fig, "daily_profile_by_season.png")

    # Regions compared, indexed to their own mean
    fig, ax = styled_axes()
    for color, region in zip(COLORS, REGIONS):
        series = pd.read_parquet(clean_path(region)).set_index("timestamp")["load_mw"]
        monthly = series.groupby(series.index.month).mean()
        ax.plot(monthly.index, monthly / series.mean(), color=color, linewidth=2, marker="o", label=region)
    ax.set_title("Seasonal shape by region (monthly mean / overall mean)")
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Month")
    ax.legend(facecolor=SURFACE, edgecolor=GRID, labelcolor=TEXT)
    save(fig, "regions_seasonality.png")

    print(f"\nFigures saved to {FIGURES_DIR}")
