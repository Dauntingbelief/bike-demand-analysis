# What drives hourly bike-share demand, and how well can it be predicted?

An end-to-end data science project using 17,379 hourly records from the Capital Bikeshare system in Washington, D.C. (2011-2012). It covers data cleaning, exploratory analysis, hypothesis tests that allow for autocorrelation, and a 24-hour-ahead forecasting comparison.

**Read the report:** [PDF](reports/report.pdf) or [Markdown](reports/report.md). **See the working:** [notebook](notebooks/bike_demand_analysis.ipynb).

## Key findings

- **The type of day changes the shape of demand.** Working days have commuting peaks at 08:00 and 17:00. Weekends and holidays have one broad afternoon peak.
- **Casual and registered users behave very differently.** Within the same week, registered demand is 34% higher on working days, while casual demand is 56% lower.
- **Rain or snow goes with about 41% less demand** than clear weather, after allowing for month, day type and hour.
- **Demand can be predicted 24 hours ahead with an MAE of 48 rentals per hour**, 25% better than repeating last week. This assumes an accurate weather forecast.
- **The model fails after unusual days.** It leans on last week's demand, so it repeats last week's storm or holiday.

![Hourly demand for registered and casual users](reports/figures/06_user_profiles.png)

![Predicted and actual demand in three weeks](reports/figures/10_forecast_weeks.png)

## Model comparison

Errors are in rentals per hour. The test period is July to December 2012 and was scored once.

| Model | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
|:---|---:|---:|---:|---:|---:|---:|
| Seasonal naive | 52.1 | 89.2 | 0.717 | 64.3 | 110.6 | 0.747 |
| **Ridge regression (chosen)** | 40.7 | 62.8 | 0.860 | 48.2 | 74.6 | 0.885 |
| Random forest | 41.9 | 68.4 | 0.834 | 45.4 | 72.6 | 0.891 |
| Gradient boosting | 41.9 | 66.2 | 0.845 | 46.8 | 72.5 | 0.891 |

Ridge regression was chosen by cross-validation before the test set was opened. The tree models then scored slightly better on the test period. The report discusses why.

## Setup

You need Python 3.12, and Chrome, Edge or Chromium to build the PDF.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
```

Reproduce everything, from the download to the figures, notebook and PDF (a few minutes at most):

```bash
python run_all.py
```

Run the tests:

```bash
python -m pytest
```

Add `--no-docs` to `run_all.py` to skip the notebook and PDF.

## Structure

```
├── run_all.py            One command that reproduces everything
├── data/
│   ├── download.py       Downloads the dataset and verifies its checksum
│   ├── raw/              hour.csv, exactly as published
│   └── processed/        Clean data and test-set predictions
├── src/
│   ├── config.py         Paths, seeds, dates and labels
│   ├── data.py           Quality checks and cleaning
│   ├── stats.py          Summaries and hypothesis tests
│   ├── features.py       Calendar, weather and lag features
│   ├── modelling.py      Models, validation, importance and error analysis
│   └── plots.py          Every chart
├── notebooks/            Narrative notebook, and a script that executes it
├── tests/                Tests, including two leakage checks
└── reports/              Report, figures and result tables
```

`reports/report.md` is written by hand. If a rerun changes the model results, a test fails until the table in the report is updated.

## Data and licence

Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `data/processed/` contains a modified version, and the changes are described in section 2 of the report.

## Acknowledgement

Built with assistance from [Claude Code](https://claude.com/claude-code).
