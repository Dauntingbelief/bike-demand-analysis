"""Checks on the parts of the project where a silent mistake would do most harm."""

import numpy as np
import pandas as pd
import pytest

from src import config, data, features, modelling, stats


@pytest.fixture(scope="module")
def raw():
    return data.load_raw()


@pytest.fixture(scope="module")
def clean(raw):
    return data.clean(raw)


@pytest.fixture(scope="module")
def table(clean):
    return features.build_features(clean)


# ---------- Data ----------

def test_cleaning_keeps_every_row_and_the_target(raw, clean):
    assert len(clean) == len(raw) == 17379
    assert (clean["cnt"] == raw["cnt"]).all()
    assert clean["timestamp"].is_unique and clean["timestamp"].is_monotonic_increasing


def test_weather_is_in_real_units(raw, clean):
    # Feels-like temperatures were recorded in whole degrees. They only come back as
    # whole degrees if the right conversion formula is used.
    feels = clean["feels_c"].dropna()
    assert (feels - feels.round()).abs().max() < 0.02
    assert clean["temp_c"].between(-8, 39).all()
    assert clean["humidity"].between(1, 100).all()  # the 0% sensor failure is gone


# ---------- Leakage ----------

@pytest.mark.parametrize("name", modelling.FEATURES)
def test_target_components_are_never_predictors(name):
    assert not features.FORBIDDEN & set(modelling.FEATURES[name])


def test_features_ignore_demand_inside_the_forecast_horizon(clean, table):
    """Corrupt all demand after the forecast is made. Features must not change."""
    target_hour = pd.Timestamp("2012-05-16 17:00")
    corrupted = clean.copy()
    unknown = corrupted["timestamp"] > target_hour - pd.Timedelta(hours=config.HORIZON)
    corrupted.loc[unknown, ["cnt", "casual", "registered"]] = 99_999

    columns = sorted(set(features.TREE_FEATURES + features.LINEAR_FEATURES))
    before = table.loc[table["timestamp"] == target_hour, columns]
    rebuilt = features.build_features(corrupted)
    after = rebuilt.loc[rebuilt["timestamp"] == target_hour, columns]
    np.testing.assert_allclose(before.to_numpy(float), after.to_numpy(float))


def test_split_and_folds_are_chronological_with_a_gap(table):
    train, test = modelling.split(table)
    gap = pd.Timedelta(hours=config.HORIZON)
    assert test["timestamp"].min() - train["timestamp"].max() > gap
    for fit_rows, check_rows in modelling.CV.split(train):
        assert (train["timestamp"].iloc[check_rows].min()
                - train["timestamp"].iloc[fit_rows].max()) > gap


# ---------- Features and statistics ----------

def test_lags_follow_the_clock_when_rows_are_missing(clean, table):
    demand = clean.set_index("timestamp")["cnt"]
    # 2012-10-30 13:00 comes just after the Hurricane Sandy gap in the data.
    row = table.set_index("timestamp").loc["2012-10-30 13:00"]
    assert row["lag_24"] == 0  # no row for 29 October 13:00
    assert row["lag_168"] == demand["2012-10-23 13:00"]


def test_last_similar_day_skips_the_weekend(clean, table):
    demand = clean.set_index("timestamp")["cnt"]
    monday = table.set_index("timestamp").loc["2012-06-11 08:00"]
    assert monday["lag_same_daytype"] == demand["2012-06-08 08:00"]  # the Friday


def test_cyclical_encoding_joins_midnight(table):
    hours = table.drop_duplicates("hour").set_index("hour")[["hour_sin1", "hour_cos1"]]
    step = np.linalg.norm(hours.loc[23] - hours.loc[0])
    assert step == pytest.approx(np.linalg.norm(hours.loc[0] - hours.loc[1]))


def test_holm_correction():
    # Worked by hand: 0.01 x 3, 0.03 x 2, then 0.04 x 1 raised to keep the order.
    np.testing.assert_allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


# ---------- Report ----------

def test_report_table_matches_the_saved_results():
    report = (config.ROOT / "reports" / "report.md").read_text(encoding="utf-8")
    results = pd.read_csv(config.TABLES / "model_comparison.csv")
    for row in results.itertuples():
        cells = [f"{row.CV_MAE:.1f}", f"{row.CV_RMSE:.1f}", f"{row.CV_R2:.3f}",
                 f"{row.test_MAE:.1f}", f"{row.test_RMSE:.1f}", f"{row.test_R2:.3f}"]
        assert "| " + " | ".join(cells) + " |" in report, row.model
