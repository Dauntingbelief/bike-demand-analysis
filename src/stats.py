"""Descriptive summaries and hypothesis tests.

Neighbouring hours are not independent, so ordinary p-values on hourly rows are far
too small. Each test is therefore done twice: the ordinary way for comparison, and in
a way that respects the time dependence.
"""

import numpy as np
import pandas as pd
from scipy import stats

from src import config


# ---------- Descriptive summaries ----------

def demand_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Mean and median hourly demand for each level of one column."""
    summary = df.groupby(by)["cnt"].agg(hours="size", mean="mean", median="median")
    return summary.reset_index()


def user_type_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compare casual and registered users on the features that separate them."""
    daily = df.groupby("date").agg(
        casual=("casual", "sum"), registered=("registered", "sum"),
        temp_c=("temp_c", "mean"), workingday=("workingday", "first"),
    )
    rows = []
    for user in ["casual", "registered"]:
        working = daily.loc[daily["workingday"] == 1, user].mean()
        other = daily.loc[daily["workingday"] == 0, user].mean()
        profile = df.groupby(["workingday", "hour"])[user].mean()
        rows.append({
            "user_type": user,
            "share_of_rentals_pct": 100 * df[user].sum() / df["cnt"].sum(),
            "daily_mean_working": working,
            "daily_mean_non_working": other,
            "peak_hour_working": profile[1].idxmax(),
            "peak_hour_non_working": profile[0].idxmax(),
            "spearman_with_daily_temp": daily[user].corr(daily["temp_c"], method="spearman"),
        })
    return pd.DataFrame(rows)


def hourly_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Mean demand for each hour, split by day type and user type."""
    return df.groupby(["workingday", "hour"])[["cnt", "registered", "casual"]].mean().reset_index()


def temperature_response(df: pd.DataFrame, width: int = 4, min_days: int = 10) -> pd.DataFrame:
    """Daily rentals as a percentage of each user type's own average, by temperature."""
    daily = df.groupby("date").agg(
        temp_c=("temp_c", "mean"), casual=("casual", "sum"), registered=("registered", "sum")
    )
    centre = (daily["temp_c"] // width) * width + width / 2
    relative = 100 * daily[["registered", "casual"]] / daily[["registered", "casual"]].mean()
    table = relative.groupby(centre).mean()
    table.insert(0, "days", relative.groupby(centre).size())
    return table[table["days"] >= min_days].rename_axis("bin_centre_c").reset_index()


def on_full_calendar(df: pd.DataFrame, column: str) -> pd.Series:
    """Put a column on an unbroken hourly index, with gaps left as missing."""
    index = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h")
    return df.set_index("timestamp")[column].reindex(index)


def autocorrelation(series: pd.Series, max_lag: int = 192) -> pd.DataFrame:
    """Correlation of a series with itself 0 to max_lag steps earlier."""
    lags = range(max_lag + 1)
    return pd.DataFrame({"lag": lags, "acf": [series.autocorr(lag) for lag in lags]})


def effective_sample_size(n: int, lag1: float) -> float:
    """Rough number of independent observations, assuming AR(1) dependence."""
    return n * (1 - lag1) / (1 + lag1)


# ---------- Shared helpers ----------

def rank_biserial(a: pd.Series, b: pd.Series) -> float:
    """Effect size for Mann-Whitney: P(a > b) - P(a < b), between -1 and 1."""
    u = stats.mannwhitneyu(a, b).statistic
    return 2 * u / (len(a) * len(b)) - 1


def holm(p_values) -> np.ndarray:
    """Holm correction for running several tests at once."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    steps = p_values[order] * np.arange(len(p_values), 0, -1)
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(np.maximum.accumulate(steps), 1)
    return adjusted


# ---------- Test 1: working days versus non-working days ----------

def weekly_pairs(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean daily total on working and non-working days, one row per calendar week.

    Comparing days within the same week removes the seasonal cycle and the growth of
    the scheme, because both sides of each pair share them.
    """
    daily = df.groupby("date").agg(total=(column, "sum"), workingday=("workingday", "first"))
    week = daily.index.to_period("W-SUN")  # weeks run Monday to Sunday
    pairs = daily.groupby([week, "workingday"])["total"].mean().unstack().dropna()
    pairs.columns = ["non_working", "working"]
    pairs["log_ratio"] = np.log(pairs["working"] / pairs["non_working"])
    return pairs


def block_bootstrap_mean(values: np.ndarray, block: int, repeats: int = 5000) -> np.ndarray:
    """95% interval for a mean, resampling runs of consecutive values together."""
    rng = np.random.default_rng(config.SEED)
    n_blocks = int(np.ceil(len(values) / block))
    starts = rng.integers(0, len(values) - block + 1, size=(repeats, n_blocks))
    positions = (starts[:, :, None] + np.arange(block)).reshape(repeats, -1)
    means = values[positions[:, : len(values)]].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def working_day_test(df: pd.DataFrame) -> pd.DataFrame:
    """H0: within a week, the working/non-working demand ratio is centred on 1."""
    rows = []
    for column in ["cnt", "registered", "casual"]:
        pairs = weekly_pairs(df, column)
        log_ratio = pairs["log_ratio"]
        test = stats.wilcoxon(log_ratio)
        ranks = log_ratio.abs().rank()
        low, high = block_bootstrap_mean(log_ratio.to_numpy(), block=4)
        naive = stats.mannwhitneyu(
            df.loc[df["workingday"] == 1, column], df.loc[df["workingday"] == 0, column]
        )
        rows.append({
            "users": {"cnt": "all"}.get(column, column),
            "weeks": len(pairs),
            "change_on_working_days_pct": 100 * (np.exp(log_ratio.mean()) - 1),
            "ci_low_pct": 100 * (np.exp(low) - 1),
            "ci_high_pct": 100 * (np.exp(high) - 1),
            "matched_rank_biserial": (ranks * np.sign(log_ratio)).sum() / ranks.sum(),
            "p_wilcoxon": test.pvalue,
            "shapiro_p": stats.shapiro(log_ratio).pvalue,
            "skewness": stats.skew(log_ratio),
            "lag1_autocorrelation": log_ratio.autocorr(1),
            "p_naive_hourly": naive.pvalue,
        })
    result = pd.DataFrame(rows)
    result.insert(7, "p_holm", holm(result["p_wilcoxon"]))
    return result


# ---------- Test 2: weather ----------

def relative_demand(df: pd.DataFrame) -> pd.Series:
    """Demand divided by its average for the same month, day type and hour.

    A value of 0.6 means 40% below normal. This stops weather effects being confused
    with, for example, rain being more common in some months or hours.
    """
    group = [df["year"], df["month"], df["workingday"], df["hour"]]
    return df["cnt"] / df.groupby(group)["cnt"].transform("mean")


def _kruskal_by_weather(ratio: np.ndarray, weather: np.ndarray) -> float:
    return stats.kruskal(*[ratio[weather == level] for level in (1, 2, 3)]).statistic


def weather_shift_test(df: pd.DataFrame) -> dict:
    """H0: relative demand has the same distribution in all three weather classes.

    The p-value comes from sliding the weather record along the demand record by whole
    days. Each slide keeps the autocorrelation of both series but breaks any real link
    between them, which shows how large the statistic gets by chance alone.
    """
    data = df.assign(ratio=relative_demand(df))
    ratio = on_full_calendar(data, "ratio").to_numpy()
    weather = on_full_calendar(data, "weather").to_numpy()

    def statistic(shift_days: int) -> float:
        shifted = np.roll(weather, 24 * shift_days)
        valid = ~np.isnan(ratio) & ~np.isnan(shifted)
        return _kruskal_by_weather(ratio[valid], shifted[valid])

    observed = statistic(0)
    n_days = len(ratio) // 24
    null = np.array([statistic(day) for day in range(7, n_days - 6)])
    n = len(df)
    return {
        "kruskal_h": observed,
        "epsilon_squared": observed / (n - 1),
        "p_naive": stats.chi2.sf(observed, df=2),
        "p_shift": (1 + (null >= observed).sum()) / (1 + len(null)),
        "shifts": len(null),
        "null_h_95th_percentile": np.percentile(null, 95),
        "chi2_h_95th_percentile": stats.chi2.ppf(0.95, df=2),
        "lag1_autocorrelation": on_full_calendar(data, "ratio").autocorr(1),
    }


def weather_effects(df: pd.DataFrame, repeats: int = 5000) -> pd.DataFrame:
    """Average relative demand in each weather class, with week-block intervals."""
    data = df.assign(ratio=relative_demand(df), week=df["timestamp"].dt.to_period("W-SUN"))
    grouped = data.groupby(["week", "weather"])["ratio"].agg(["sum", "size"])
    sums = grouped["sum"].unstack(fill_value=0).to_numpy()
    sizes = grouped["size"].unstack(fill_value=0).to_numpy()

    # Resample whole weeks, so hours from the same storm stay together.
    rng = np.random.default_rng(config.SEED)
    draws = rng.integers(0, len(sums), size=(repeats, len(sums)))
    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)

    clear = data.loc[data["weather"] == 1, "ratio"]
    rows = []
    for i, level in enumerate((1, 2, 3)):
        values = data.loc[data["weather"] == level, "ratio"]
        low, high = np.percentile(boot[:, i], [2.5, 97.5])
        versus_clear = 100 * (boot[:, i] / boot[:, 0] - 1)
        rows.append({
            "weather": config.WEATHER[level],
            "hours": len(values),
            "mean_relative_demand": values.mean(),
            "ci_low": low,
            "ci_high": high,
            "change_vs_clear_pct": 100 * (values.mean() / clear.mean() - 1),
            "change_ci_low_pct": np.percentile(versus_clear, 2.5),
            "change_ci_high_pct": np.percentile(versus_clear, 97.5),
            "rank_biserial_vs_clear": rank_biserial(values, clear) if level > 1 else 0.0,
        })
    return pd.DataFrame(rows)
