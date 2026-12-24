"""Reproduce the whole project: python run_all.py

Steps: download -> clean -> statistics -> models -> figures -> notebook -> PDF.
"""

import argparse
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from data.download import download
from src import config, data, features, modelling, plots, stats


def save_table(table: pd.DataFrame, name: str) -> None:
    path = config.TABLES / f"{name}.csv"
    table.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")


def save_figure(figure, name: str) -> None:
    figure.savefig(config.FIGURES / f"{name}.png")
    plt.close(figure)


def prepare_data() -> pd.DataFrame:
    download()
    raw = data.load_raw()
    save_table(data.quality_report(raw), "data_quality")
    clean = data.clean(raw)
    clean.to_csv(config.PROCESSED_CSV, index=False, lineterminator="\n")
    return clean


def explore(df: pd.DataFrame) -> None:
    for column in ["hour", "season_name", "weather_name", "workingday", "year"]:
        save_table(stats.demand_summary(df, column), f"demand_by_{column}")
    save_table(stats.user_type_summary(df), "user_types")

    demand = stats.on_full_calendar(df, "cnt")
    relative = stats.on_full_calendar(df.assign(ratio=stats.relative_demand(df)), "ratio")
    acf_raw, acf_relative = stats.autocorrelation(demand), stats.autocorrelation(relative)
    save_table(
        acf_raw.rename(columns={"acf": "raw"}).assign(relative=acf_relative["acf"]),
        "autocorrelation",
    )

    save_table(stats.working_day_test(df), "test_working_day")
    effects = stats.weather_effects(df)
    save_table(effects, "weather_effects")
    weather_test = stats.weather_shift_test(df)
    weather_test["effective_n_ar1"] = stats.effective_sample_size(
        len(df), weather_test["lag1_autocorrelation"]
    )
    save_table(pd.DataFrame([weather_test]), "test_weather")

    save_figure(plots.daily_demand(df), "01_daily_demand")
    save_figure(plots.hour_by_weekday(df), "02_hour_by_weekday")
    save_figure(plots.season_by_year(df), "03_season_by_year")
    save_figure(plots.weather_effect(effects), "04_weather_effect")
    temperature = stats.temperature_response(df)
    save_table(temperature, "temperature_response")
    save_table(stats.hourly_profiles(df), "hourly_profiles")
    save_figure(plots.temperature_by_user(temperature), "05_temperature_by_user")
    save_figure(plots.user_profiles(df), "06_user_profiles")
    save_figure(plots.autocorrelation(acf_raw, acf_relative), "07_autocorrelation")


def model(df: pd.DataFrame) -> None:
    train, test = modelling.split(features.build_features(df))
    save_table(pd.DataFrame([
        {"part": part, "hours": len(rows), "first": rows["timestamp"].min(),
         "last": rows["timestamp"].max(), "max_demand": rows["cnt"].max()}
        for part, rows in [("train", train), ("test", test)]
    ]), "split")

    # 1. Tune and compare using the training period only.
    fitted, settings = modelling.tune(train)
    save_table(settings, "tuning")
    folds, cv_scores, out_of_fold = [], {}, {}
    for name in [modelling.BASELINE, *fitted]:
        out_of_fold[name] = modelling.cross_validate(fitted.get(name), name, train)
        folds.append(modelling.fold_table(name, out_of_fold[name]))
        cv_scores[name] = modelling.scores(out_of_fold[name]["cnt"], out_of_fold[name]["predicted"])
    save_table(pd.concat(folds), "cv_folds")
    best = min(cv_scores, key=lambda name: cv_scores[name]["RMSE"])
    save_table(modelling.ablation(fitted[best], best, train), "cv_ablation")

    # 2. Score the test period once. The best model was already chosen above.
    for name in cv_scores:
        test[name] = modelling.predict(fitted.get(name), name, test)
    comparison = pd.DataFrame([
        {"model": name, "chosen": name == best,
         **{f"CV_{k}": v for k, v in cv_scores[name].items()},
         **{f"test_{k}": v for k, v in modelling.scores(test["cnt"], test[name]).items()}}
        for name in cv_scores
    ])
    save_table(comparison, "model_comparison")
    save_table(
        pd.DataFrame([modelling.mae_gap(test, best, n) for n in cv_scores if n != best]),
        "test_mae_gaps",
    )
    test[["timestamp", "cnt", *cv_scores]].to_csv(
        config.PROCESSED_CSV.with_name("test_predictions.csv"),
        index=False, float_format="%.3f", lineterminator="\n",
    )

    # 3. Explain the models and their errors.
    single = {n: modelling.permutation_importance(m, n, test, modelling.INPUTS)
              for n, m in fitted.items()}
    grouped = {n: modelling.permutation_importance(m, n, test, modelling.INPUT_GROUPS)
               for n, m in fitted.items()}
    save_table(pd.concat(single.values()), "importance_single")
    save_table(pd.concat(grouped.values()), "importance_grouped")

    errors = {}
    for column in ["hour", "season_name", "weather_name", "workingday"]:
        errors[column] = modelling.error_table(test, column, best)
        save_table(errors[column], f"error_by_{column}")
    # Spring is absent from the test period, so show it with cross-validated errors.
    save_table(modelling.error_table(out_of_fold[best], "season_name", "predicted"),
               "cv_error_by_season_name")
    save_table(modelling.worst_days(test, best), "worst_days")
    save_table(modelling.error_by_weekly_change(test, best), "error_by_weekly_change")
    save_table(modelling.error_overview(test, list(cv_scores)), "error_overview")

    save_figure(plots.importance(single[best], grouped[best]), "08_importance")
    save_figure(plots.error_breakdown(errors["hour"], errors["season_name"],
                                      errors["weather_name"]), "09_errors")
    save_figure(plots.forecast_weeks(test, best, {
        "Ordinary week": "2012-09-10",
        "Hurricane Sandy week": "2012-10-29",
        "The week after Hurricane Sandy": "2012-11-05",
    }), "10_forecast_weeks")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-docs", action="store_true", help="skip the notebook and the PDF")
    options = parser.parse_args()

    for folder in (config.FIGURES, config.TABLES, config.PROCESSED_CSV.parent):
        folder.mkdir(parents=True, exist_ok=True)
    plots.set_style()

    print("1/4 Downloading and cleaning data", flush=True)
    df = prepare_data()
    print("2/4 Exploring data and testing hypotheses", flush=True)
    explore(df)
    print("3/4 Tuning, comparing and explaining models (about a minute)", flush=True)
    model(df)
    print(pd.read_csv(config.TABLES / "model_comparison.csv").round(3).to_string(index=False))
    if not options.no_docs:
        print("4/4 Running the notebook and building the PDF", flush=True)
        for script in ["notebooks/execute.py", "reports/build_pdf.py"]:
            subprocess.run([sys.executable, script], cwd=config.ROOT, check=True)
    print("Done. Results are in reports/.")


if __name__ == "__main__":
    main()
