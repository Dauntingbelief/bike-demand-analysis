"""Models, chronological validation, tuning and evaluation."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.features import (
    LAGS, LINEAR_FEATURES, TARGET, TREE_FEATURES, WEATHER, add_derived, with_day_old_weather,
)

BASELINE = "Seasonal naive"

# The gap drops the last 24 hours before each validation block. A forecast made 24
# hours ahead could not have been trained on them.
CV = TimeSeriesSplit(n_splits=5, gap=config.HORIZON)

FEATURES = {
    "Ridge regression": LINEAR_FEATURES,
    "Random forest": TREE_FEATURES,
    "Gradient boosting": TREE_FEATURES,
}


def candidates() -> dict:
    """Each model with the small grid of settings to try."""
    return {
        "Ridge regression": (
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": [0.1, 1, 10, 100, 1000]},
        ),
        "Random forest": (
            RandomForestRegressor(n_estimators=200, random_state=config.SEED),
            {"min_samples_leaf": [2, 5, 10], "max_features": [0.33, 0.66, 1.0]},
        ),
        "Gradient boosting": (
            HistGradientBoostingRegressor(
                max_iter=300, early_stopping=False, random_state=config.SEED
            ),
            {
                "learning_rate": [0.03, 0.1],
                "max_leaf_nodes": [15, 31],
                "min_samples_leaf": [20, 60],
                "loss": ["squared_error", "poisson"],
            },
        ),
    }


def split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split, leaving the same 24-hour gap before the test period."""
    last_known = config.TEST_START - pd.Timedelta(hours=config.HORIZON)
    train = data[data["timestamp"] < last_known].reset_index(drop=True)
    test = data[data["timestamp"] >= config.TEST_START].reset_index(drop=True)
    return train, test


def predict(model, name: str, data: pd.DataFrame) -> np.ndarray:
    """Predict demand. Counts cannot be negative, so predictions stop at 0."""
    if name == BASELINE:
        return data["lag_168"].to_numpy()  # same hour, one week earlier
    return np.clip(model.predict(data[FEATURES[name]]), 0, None)


def scores(actual, predicted) -> dict:
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "R2": r2_score(actual, predicted),
    }


def tune(train: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Grid-search each model on the training data. Returns fitted models and settings."""
    fitted, rows = {}, []
    for name, (model, grid) in candidates().items():
        search = GridSearchCV(
            model, grid, cv=CV, scoring="neg_root_mean_squared_error", n_jobs=config.N_JOBS
        )
        search.fit(train[FEATURES[name]], train[TARGET])
        fitted[name] = search.best_estimator_
        if name == "Random forest":  # the search is over, so its trees can use the spare cores
            fitted[name].set_params(n_jobs=config.N_JOBS)
        rows.append({
            "model": name,
            "settings_tried": len(search.cv_results_["params"]),
            "chosen_settings": str(search.best_params_),
        })
    return fitted, pd.DataFrame(rows)


def cross_validate(model, name: str, train: pd.DataFrame) -> pd.DataFrame:
    """Refit on each fold and return predictions for the validation blocks."""
    parts = []
    for fold, (fit_rows, check_rows) in enumerate(CV.split(train), start=1):
        check = train.iloc[check_rows]
        if name != BASELINE:
            fit = train.iloc[fit_rows]
            model = clone(model).fit(fit[FEATURES[name]], fit[TARGET])
        parts.append(check.assign(fold=fold, predicted=predict(model, name, check)))
    return pd.concat(parts, ignore_index=True)


def fold_table(name: str, oof: pd.DataFrame) -> pd.DataFrame:
    """RMSE and average error (bias) in each validation block."""
    rows = []
    for fold, block in oof.groupby("fold"):
        rows.append({
            "model": name,
            "fold": fold,
            "from": block["timestamp"].min().date(),
            "to": block["timestamp"].max().date(),
            "RMSE": root_mean_squared_error(block[TARGET], block["predicted"]),
            "bias": (block["predicted"] - block[TARGET]).mean(),
        })
    return pd.DataFrame(rows)


def mae_gap(test: pd.DataFrame, best: str, other: str, repeats: int = 5000) -> dict:
    """Extra MAE of another model over the best one, with a week-block 95% interval."""
    extra = (test[other] - test[TARGET]).abs() - (test[best] - test[TARGET]).abs()
    weekly = extra.groupby(test["timestamp"].dt.to_period("W-SUN")).agg(["sum", "size"])
    rng = np.random.default_rng(config.SEED)
    draws = rng.integers(0, len(weekly), size=(repeats, len(weekly)))
    sums, sizes = weekly["sum"].to_numpy()[draws], weekly["size"].to_numpy()[draws]
    low, high = np.percentile(sums.sum(axis=1) / sizes.sum(axis=1), [2.5, 97.5])
    return {"model": other, "extra_MAE": extra.mean(), "ci_low": low, "ci_high": high}


# ---------- What the model relies on ----------

# Inputs are shuffled before the derived columns are rebuilt. Shuffling "hour", for
# example, changes all its waves and interactions together.
INPUTS = {
    "Hour of day": ["hour"],
    "Working day / holiday": ["workingday", "holiday", "weekday"],
    "Time of year": ["day_of_year"],
    "Temperature": ["temp_c"],
    "Humidity": ["humidity"],
    "Wind speed": ["wind_kmh"],
    "Weather type": ["weather"],
    "Demand 24 h ago": ["lag_24"],
    "Demand 168 h ago": ["lag_168"],
    "Demand on last similar day": ["lag_same_daytype"],
    "Mean demand over a week": ["mean_last_week"],
}
INPUT_GROUPS = {
    "All past demand": LAGS,
    "All calendar": ["hour", "workingday", "holiday", "weekday", "day_of_year"],
    "All weather": ["temp_c", "humidity", "wind_kmh", "weather"],
}


def permutation_importance(
    model, name: str, data: pd.DataFrame, inputs: dict, repeats: int = 10
) -> pd.DataFrame:
    """How much MAE rises when an input is shuffled and so carries no information."""
    rng = np.random.default_rng(config.SEED)
    base = mean_absolute_error(data[TARGET], predict(model, name, data))
    rows = []
    for label, columns in inputs.items():
        rises = []
        for _ in range(repeats):
            shuffled = data.copy()
            order = rng.permutation(len(data))
            shuffled[columns] = data[columns].to_numpy()[order]
            shuffled = add_derived(shuffled)
            rises.append(
                mean_absolute_error(data[TARGET], predict(model, name, shuffled)) - base
            )
        rows.append({
            "model": name, "input": label,
            "mae_increase": np.mean(rises), "sd": np.std(rises, ddof=1),
        })
    return pd.DataFrame(rows).sort_values("mae_increase", ascending=False, ignore_index=True)


def ablation(model, name: str, train: pd.DataFrame) -> pd.DataFrame:
    """Cross-validated scores of one model when some information is taken away."""
    lag_based = LAGS + ["rain_x_lag", "temp_x_lag"]
    weather_based = WEATHER + ["temp_squared", "rain_x_lag", "temp_x_lag"]
    old_weather = add_derived(with_day_old_weather(train))
    versions = {
        "All features": (train, []),
        "Weather from 24 h earlier": (old_weather, []),
        "No weather": (train, weather_based),
        "No past demand": (train, lag_based),
    }
    rows = []
    for label, (data, dropped) in versions.items():
        columns = [c for c in FEATURES[name] if c not in dropped]
        actual, predicted = [], []
        for fit_rows, check_rows in CV.split(data):
            fit, check = data.iloc[fit_rows], data.iloc[check_rows]
            fitted = clone(model).fit(fit[columns], fit[TARGET])
            predicted.append(np.clip(fitted.predict(check[columns]), 0, None))
            actual.append(check[TARGET])
        result = scores(np.concatenate(actual), np.concatenate(predicted))
        rows.append({"version": label, **result})
    return pd.DataFrame(rows)


# ---------- Where the model fails ----------

def error_table(data: pd.DataFrame, by: str, prediction: str) -> pd.DataFrame:
    """Error size and direction for each level of one column."""
    error = data[prediction] - data[TARGET]
    table = pd.DataFrame({
        by: data[by], "actual": data[TARGET], "bias": error, "abs_error": error.abs(),
    }).groupby(by).agg(
        hours=("actual", "size"), mean_demand=("actual", "mean"),
        MAE=("abs_error", "mean"), bias=("bias", "mean"),
    )
    table["MAE_pct_of_demand"] = 100 * table["MAE"] / table["mean_demand"]
    return table.reset_index()


def worst_days(data: pd.DataFrame, prediction: str, n: int = 10) -> pd.DataFrame:
    """Days with the largest average hourly error."""
    error = data[prediction] - data[TARGET]
    days = data.assign(bias=error, MAE=error.abs()).groupby("date").agg(
        hours=(TARGET, "size"), workingday=("workingday", "first"),
        holiday=("holiday", "first"), rainy_hours=("rain", "sum"),
        mean_temp_c=("temp_c", "mean"), mean_demand=(TARGET, "mean"),
        mean_demand_week_before=("lag_168", "mean"),
        MAE=("MAE", "mean"), bias=("bias", "mean"),
    )
    return days.nlargest(n, "MAE").reset_index()


def error_by_weekly_change(data: pd.DataFrame, prediction: str) -> pd.DataFrame:
    """Error grouped by how different each day was from the same weekday a week before."""
    daily = data.assign(abs_error=(data[prediction] - data[TARGET]).abs()).groupby("date").agg(
        now=(TARGET, "sum"), before=("lag_168", "sum"), MAE=("abs_error", "mean")
    )
    change = 100 * (daily["now"] / daily["before"] - 1).abs()
    band = pd.cut(change, [0, 10, 30, np.inf], right=False,
                  labels=["under 10%", "10-30%", "over 30%"])
    in_worst = daily["MAE"].rank(ascending=False) <= 10
    return pd.DataFrame({
        "days": daily.groupby(band, observed=False).size(),
        "mean_daily_MAE": daily.groupby(band, observed=False)["MAE"].mean(),
        "days_in_worst_10": in_worst.groupby(band, observed=False).sum(),
    }).rename_axis("change_from_week_before").reset_index()


def error_overview(data: pd.DataFrame, models: list) -> pd.DataFrame:
    """Average direction of error, and how concentrated the squared error is."""
    rows = []
    for name in models:
        error = data[name] - data[TARGET]
        squared = np.sort(error.to_numpy() ** 2)[::-1]
        worst = squared[: int(0.05 * len(squared))].sum()
        rows.append({
            "model": name, "test_hours": len(data), "mean_demand": data[TARGET].mean(),
            "bias": error.mean(), "squared_error_from_worst_5pct": 100 * worst / squared.sum(),
        })
    return pd.DataFrame(rows)
