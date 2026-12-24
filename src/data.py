"""Load, check and clean the hourly bike-share data."""

import numpy as np
import pandas as pd

from src import config


def load_raw(path=config.RAW_CSV) -> pd.DataFrame:
    """Read hour.csv and add a proper timestamp column."""
    df = pd.read_csv(path, parse_dates=["dteday"])
    df["timestamp"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    return df.sort_values("timestamp").reset_index(drop=True)


def missing_hours(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Hours between the first and last record that have no row."""
    full = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h")
    return full.difference(df["timestamp"])


def quality_report(raw: pd.DataFrame) -> pd.DataFrame:
    """Run every data-quality check on the raw file and return one row per check."""
    missing = missing_hours(raw)
    by_day = pd.Series(missing.date).value_counts()
    iso_weekday = (raw["dteday"].dt.day_of_week + 1) % 7  # dataset uses 0 = Sunday
    is_weekday = raw["weekday"].between(1, 5)
    expected_working = (is_weekday & (raw["holiday"] == 0)).astype(int)
    unit_columns = raw[["temp", "atemp", "hum", "windspeed"]]

    checks = {
        "Rows in raw file": len(raw),
        "Missing cells": int(raw.isna().sum().sum()),
        "Duplicate timestamps": int(raw["timestamp"].duplicated().sum()),
        "Rows where casual + registered != cnt": int(
            (raw["casual"] + raw["registered"] != raw["cnt"]).sum()
        ),
        "Weekday label disagrees with date": int((raw["weekday"] != iso_weekday).sum()),
        "Working-day flag inconsistent": int(
            (raw["workingday"] != expected_working).sum()
        ),
        "Normalised weather values outside 0-1": int(
            ((unit_columns < 0) | (unit_columns > 1)).sum().sum()
        ),
        "Minimum hourly count": int(raw["cnt"].min()),
        "Hours in full calendar": len(raw) + len(missing),
        "Hours with no row": len(missing),
        "Missing hours between 02:00 and 05:59": int(missing.hour.isin([2, 3, 4, 5]).sum()),
        "Missing hours on 5 worst days": int(by_day.head(5).sum()),
        "Rows with humidity = 0": int((raw["hum"] == 0).sum()),
        "Rows with stuck feels-like temperature (2012-08-17)": int(
            (raw["dteday"] == "2012-08-17").sum()
        ),
        "Rows with wind speed = 0": int((raw["windspeed"] == 0).sum()),
        "Rows with heavy rain/snow (code 4)": int((raw["weathersit"] == 4).sum()),
    }
    return pd.DataFrame({"check": checks.keys(), "value": checks.values()})


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning decisions documented in the report."""
    df = raw.copy()

    # 1. Real units. The UCI web page gives min-max scaling for the hourly file.
    #    The Readme in the zip (multiply by 41 and 50) describes different scaling.
    df["temp_c"] = df["temp"] * (39 - -8) + -8
    df["feels_c"] = df["atemp"] * (50 - -16) + -16
    df["humidity"] = df["hum"] * 100
    df["wind_kmh"] = df["windspeed"] * 67

    # 2. Humidity of exactly 0% for all of 2011-03-10 is a sensor failure. Use the
    #    typical humidity for the same hour of day in that month instead.
    broken = df["humidity"] == 0
    df.loc[broken, "humidity"] = np.nan
    same_hour_in_month = df.groupby(["yr", "mnth", "hr"])["humidity"].transform("median")
    df["humidity"] = df["humidity"].fillna(same_hour_in_month)

    # 3. Feels-like temperature is stuck at one value for all of 2012-08-17.
    #    It is not used in any model, so it is marked missing rather than guessed.
    df.loc[df["dteday"] == "2012-08-17", "feels_c"] = np.nan

    # 4. Only three hours have weather code 4, too few to analyse separately.
    df["weather"] = df["weathersit"].clip(upper=3)

    # 5. Readable labels. Code 1 covers 21 December to 20 March, so it is winter.
    df["season_name"] = df["season"].map(config.SEASONS)
    df["weather_name"] = df["weather"].map(config.WEATHER)

    columns = [
        "timestamp", "dteday", "yr", "mnth", "hr", "weekday", "workingday", "holiday",
        "season", "season_name", "weather", "weather_name",
        "temp_c", "feels_c", "humidity", "wind_kmh", "casual", "registered", "cnt",
    ]
    tidy = df[columns].rename(
        columns={"dteday": "date", "yr": "year", "mnth": "month", "hr": "hour"}
    )
    tidy["year"] += 2011
    weather_columns = ["temp_c", "feels_c", "humidity", "wind_kmh"]
    tidy[weather_columns] = tidy[weather_columns].round(2)
    return tidy


def load_clean() -> pd.DataFrame:
    """Read the processed file written by the pipeline."""
    return pd.read_csv(config.PROCESSED_CSV, parse_dates=["timestamp", "date"])
