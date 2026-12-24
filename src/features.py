"""Turn the clean data into model inputs for a 24-hour-ahead forecast.

Rule for every feature: it must be known 24 hours before the hour being predicted.
Calendar features always are. Demand features are at least 24 hours old. Weather is the
exception: observed weather stands in for a weather forecast (a stated limitation).
"""

import numpy as np
import pandas as pd

from src.config import HORIZON

TARGET = "cnt"
FORBIDDEN = {"casual", "registered", "cnt"}  # the first two sum to the target

N_HARMONICS = 4
HOUR_WAVES = [f"hour_{f}{k}" for k in range(1, N_HARMONICS + 1) for f in ("sin", "cos")]
CALENDAR = ["hour", "weekday", "workingday", "holiday"]
YEAR_WAVES = ["year_sin", "year_cos"]
WEATHER = ["temp_c", "humidity", "wind_kmh", "mist", "rain"]
LAGS = ["lag_24", "lag_168", "lag_same_daytype", "mean_last_week"]

# Trees can split on the raw hour and find interactions on their own.
TREE_FEATURES = CALENDAR + YEAR_WAVES + WEATHER + LAGS

# A linear model needs curves and interactions written out for it.
LINEAR_FEATURES = (
    ["workingday", "holiday"] + HOUR_WAVES + [f"work_x_{w}" for w in HOUR_WAVES]
    + YEAR_WAVES + WEATHER + ["temp_squared"] + LAGS
    + ["rain_x_lag", "temp_x_lag"]
)


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Add past-demand features, looked up by clock time rather than by row position."""
    # The file has no row for some hours. No recorded count is ever 0, so an absent row
    # most likely means no rentals. It counts as 0 here, but only inside lag features.
    calendar = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h")
    demand = df.set_index("timestamp")[TARGET].reindex(calendar).fillna(0)

    past = pd.DataFrame(index=calendar)
    past["lag_24"] = demand.shift(24)
    past["lag_168"] = demand.shift(168)
    past["mean_last_week"] = demand.rolling(168).mean().shift(HORIZON)

    # Same hour on the latest earlier day of the same type, so that a Monday is
    # compared with the previous Friday rather than with Sunday.
    working = df.groupby("date")["workingday"].first()
    day_type = working.reindex(calendar.normalize()).to_numpy()
    past["lag_same_daytype"] = demand.groupby([day_type, calendar.hour]).shift(1)

    return df.merge(past, left_on="timestamp", right_index=True, how="left")


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add every column that is calculated from other inputs in the same row."""
    out = df.copy()

    # Cyclical encoding: 23:00 sits next to 00:00, and 31 December next to 1 January.
    # Several waves are needed because commuting creates two peaks a day.
    for k in range(1, N_HARMONICS + 1):
        angle = 2 * np.pi * k * out["hour"] / 24
        out[f"hour_sin{k}"] = np.sin(angle)
        out[f"hour_cos{k}"] = np.cos(angle)
    year_angle = 2 * np.pi * out["day_of_year"] / 365.25
    out["year_sin"] = np.sin(year_angle)
    out["year_cos"] = np.cos(year_angle)

    out["mist"] = (out["weather"] == 2).astype(int)
    out["rain"] = (out["weather"] == 3).astype(int)

    # Interactions for the linear model.
    for wave in HOUR_WAVES:  # the daily shape differs on working days
        out[f"work_x_{wave}"] = out["workingday"] * out[wave]
    out["temp_squared"] = out["temp_c"] ** 2  # demand levels off when it is hot
    out["rain_x_lag"] = out["rain"] * out["lag_same_daytype"]  # rain cuts a percentage
    out["temp_x_lag"] = out["temp_c"] * out["lag_same_daytype"]
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the clean data plus every model feature, without the warm-up rows."""
    out = add_lags(df)
    out["day_of_year"] = out["timestamp"].dt.day_of_year
    # The first days have no full week of history behind them.
    out = out.dropna(subset=LAGS).reset_index(drop=True)
    return add_derived(out)


def with_day_old_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Replace each hour's weather with the weather 24 hours earlier.

    This is the crudest possible weather forecast. It gives a pessimistic check on the
    assumption that a day-ahead forecast is as good as the observed weather.
    """
    columns = ["temp_c", "humidity", "wind_kmh", "weather"]
    calendar = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h")
    old = df.set_index("timestamp")[columns].reindex(calendar).ffill().shift(HORIZON).bfill()
    out = df.copy()
    out[columns] = old.loc[df["timestamp"]].to_numpy()
    return out
