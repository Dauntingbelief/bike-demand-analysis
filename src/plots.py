"""Every chart in the report. Each function returns a matplotlib figure."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from src import config

# Colour-blind-safe colours. Each user type keeps its colour in every chart.
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9a9a9a"
LIGHT_BLUE, DARK_BLUE = "#84b9f3", "#1b64be"
TEXT, MUTED = "#191919", "#666666"
USER_COLOURS = {"registered": BLUE, "casual": ORANGE}
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"])
WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]


def set_style() -> None:
    sns.set_theme(style="whitegrid", rc={
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": MUTED, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": "#e8e8e8",
        "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def _hour_axis(ax) -> None:
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Hour of day (start of hour)")


# ---------- Exploratory charts ----------

def daily_demand(df: pd.DataFrame):
    daily = df.groupby("date")["cnt"].sum()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(daily, color=GREY, linewidth=0.8, label="Daily total")
    ax.plot(daily.rolling(28, center=True).mean(), color=BLUE, label="28-day average")
    ax.axvspan(config.TEST_START, daily.index.max(), color="#f3f3f3", zorder=0)
    ax.text(config.TEST_START + pd.Timedelta(days=5), 200, "Test period", color=MUTED)
    ax.set(title="Daily rentals, 2011-2012", xlabel="Date", ylabel="Rentals per day")
    ax.set_ylim(0)
    ax.legend(loc="upper left", ncols=2)
    return fig


def hour_by_weekday(df: pd.DataFrame):
    table = df.pivot_table(index="weekday", columns="hour", values="cnt", aggfunc="mean")
    table = table.loc[[1, 2, 3, 4, 5, 6, 0]]
    table.index = [WEEKDAYS[i] for i in table.index]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    sns.heatmap(table, cmap=BLUES, vmin=0, linewidths=0.8, ax=ax,
                cbar_kws={"label": "Mean rentals per hour"})
    ax.set(title="Mean demand by weekday and hour", ylabel="Day of week",
           xlabel="Hour of day (start of hour)")
    ax.tick_params(axis="both", rotation=0, length=0)
    return fig


def season_by_year(df: pd.DataFrame):
    table = df.pivot_table(index="season", columns="year", values="cnt", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    positions = np.arange(len(table))
    for offset, year, colour in [(-0.2, 2011, LIGHT_BLUE), (0.2, 2012, DARK_BLUE)]:
        bars = ax.bar(positions + offset, table[year], width=0.37, color=colour, label=str(year))
        ax.bar_label(bars, fmt="%.0f", padding=2, color=TEXT, fontsize=9)
    ax.set_xticks(positions, [config.SEASONS[s] for s in table.index])
    ax.set(title="Mean demand by season and year", xlabel="Season", ylabel="Mean rentals per hour")
    ax.set_ylim(0, table.to_numpy().max() * 1.2)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncols=2)
    return fig


def weather_effect(effects: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 2.7))
    y = np.arange(len(effects))[::-1]
    mean = effects["mean_relative_demand"]
    ax.axvline(1, color=GREY, linewidth=1, linestyle="--")
    ax.errorbar(mean, y, xerr=[mean - effects["ci_low"], effects["ci_high"] - mean],
                fmt="o", color=BLUE, markersize=8, capsize=4)
    for value, position in zip(mean, y):
        ax.annotate(f"{value:.2f}", (value, position), xytext=(0, 9),
                    textcoords="offset points", ha="center", color=TEXT)
    ax.set_yticks(y, effects["weather"] + " (n = " + effects["hours"].map("{:,}".format) + " h)")
    ax.set(title="Demand relative to normal, by weather",
           xlabel="Demand / average for the same month, day type and hour (95% interval)",
           ylabel="Weather", xlim=(0.5, 1.15), ylim=(-0.5, 2.6))
    ax.grid(axis="y", visible=False)
    return fig


def temperature_by_user(table: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for user, colour in USER_COLOURS.items():
        ax.plot(table["bin_centre_c"], table[user], marker="o", color=colour,
                label=user.capitalize())
    ax.axhline(100, color=GREY, linewidth=1, linestyle="--")
    ax.set(title="Daily rentals by temperature and user type",
           xlabel="Daily mean temperature (°C, 4-degree bins)",
           ylabel="Rentals (% of own daily average)")
    ax.set_ylim(0)
    ax.legend(loc="upper left")
    return fig


def user_profiles(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, flag, title in zip(axes, [1, 0], ["Working days", "Weekends and holidays"]):
        profile = df[df["workingday"] == flag].groupby("hour")[["registered", "casual"]].mean()
        for user, colour in USER_COLOURS.items():
            ax.plot(profile[user], color=colour, label=user.capitalize())
        ax.set_title(title)
        _hour_axis(ax)
    axes[0].set_ylabel("Mean rentals per hour")
    axes[0].set_ylim(0)
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    return fig


def autocorrelation(acf_raw: pd.DataFrame, acf_relative: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(acf_raw["lag"], acf_raw["acf"], color=BLUE, label="Raw demand")
    ax.plot(acf_relative["lag"], acf_relative["acf"], color=ORANGE,
            label="Relative to month, day type and hour")
    ax.axhline(0, color=GREY, linewidth=1)
    ax.set_xticks(range(0, 193, 24))
    ax.set(title="Autocorrelation of hourly demand", xlabel="Lag (hours)",
           ylabel="Autocorrelation", ylim=(-0.4, 1.25))
    ax.legend(loc="upper right", ncols=2)
    return fig


# ---------- Model charts ----------

def importance(single: pd.DataFrame, grouped: pd.DataFrame):
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 5.2), sharex=True,
                             height_ratios=[len(single), len(grouped) + 0.6])
    for ax, table, title in [(axes[0], single, "One input shuffled at a time"),
                             (axes[1], grouped, "Whole group shuffled together")]:
        bars = ax.barh(table["input"], table["mae_increase"], height=0.65, color=BLUE)
        ax.bar_label(bars, fmt="%.1f", padding=4, color=TEXT, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[1].set_xlabel("Rise in test MAE (rentals per hour)")
    axes[1].set_xlim(0, 1.1 * grouped["mae_increase"].max())
    fig.tight_layout()
    return fig


def error_breakdown(by_hour: pd.DataFrame, by_season: pd.DataFrame, by_weather: pd.DataFrame):
    by_season = by_season.set_index("season_name").loc[["Summer", "Autumn", "Winter"]].reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), sharey=True, width_ratios=[2.6, 1, 1])
    axes[0].bar(by_hour["hour"], by_hour["MAE"], width=0.75, color=BLUE)
    axes[0].set_title("By hour")
    _hour_axis(axes[0])
    axes[0].set_ylabel("Test MAE (rentals per hour)")
    for ax, table, column, title in [(axes[1], by_season, "season_name", "By season"),
                                     (axes[2], by_weather, "weather_name", "By weather")]:
        bars = ax.bar(table[column], table["MAE"], width=0.65, color=BLUE)
        ax.bar_label(bars, labels=[f"{m:.0f}\n({p:.0f}%)" for m, p in
                                   zip(table["MAE"], table["MAE_pct_of_demand"])],
                     padding=2, color=TEXT, fontsize=9)
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=30)
    for ax in axes:
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, 1.15 * by_hour["MAE"].max())
    fig.tight_layout()
    return fig


def forecast_weeks(test: pd.DataFrame, prediction: str, weeks: dict):
    fig, axes = plt.subplots(len(weeks), 1, figsize=(9, 2.7 * len(weeks)), sharey=True)
    for ax, (title, start) in zip(axes, weeks.items()):
        calendar = pd.date_range(start, periods=7 * 24, freq="h")
        # Reindexing leaves a visible gap wherever the data has no row.
        week = test.set_index("timestamp").reindex(calendar)
        ax.plot(week["cnt"], color=GREY, label="Actual")
        ax.plot(week[prediction], color=BLUE, linewidth=1.5, label="Predicted")
        ax.set_title(title)
        ax.set_ylabel("Rentals per hour")
        days = calendar[::24]
        ax.set_xticks(days, [day.strftime("%a %d %b") for day in days])
    axes[0].set_ylim(0)
    axes[0].legend(loc="upper right", ncols=2)
    axes[-1].set_xlabel("Date (2012)")
    fig.tight_layout()
    return fig
