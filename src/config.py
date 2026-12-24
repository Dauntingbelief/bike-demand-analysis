"""Settings shared by every module: paths, seeds, dates and labels."""

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "hour.csv"
PROCESSED_CSV = ROOT / "data" / "processed" / "hourly_clean.csv"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"

SEED = 42
N_JOBS = max(1, (os.cpu_count() or 2) // 2)  # leave half the machine free

# Forecast horizon: the demand in hour t is predicted 24 hours earlier.
HORIZON = 24

# Final six months are the test set. Everything before is for training and tuning.
TEST_START = pd.Timestamp("2012-07-01 00:00")

SEASONS = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Autumn"}
WEATHER = {1: "Clear", 2: "Mist/cloud", 3: "Rain/snow"}
