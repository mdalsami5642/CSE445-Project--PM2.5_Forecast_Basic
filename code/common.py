"""
common.py
=========
Shared settings and small helper functions used by every other script.

Why have this file?
-------------------
Several scripts need the same things: the folder paths, the list of feature
columns, the AQI category boundaries, and the rule for splitting the data
into train / validation / test periods. If each script defined these on its
own, a small change in one place could silently make the scripts disagree.
Keeping them here means there is exactly ONE definition of each.

Nothing in this file trains a model. It only defines constants and helpers.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Folder paths
# ---------------------------------------------------------------------------
# Path(__file__) is the location of THIS file (code/common.py).
# .resolve().parent gives the "code" folder, and one more .parent gives the
# project folder (the folder that contains the raw CSV, plan.md, etc.).
# Building paths this way means the scripts work on any computer (Windows,
# Mac, Linux) no matter where the project folder is stored.
PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_CSV = PROJECT_DIR / "Bangladesh_64_District_Hourly_2023_2026_RAW.csv"
PROCESSED_DIR = PROJECT_DIR / "data_processed"
DAILY_CSV = PROCESSED_DIR / "daily_district_data.csv"

FIGURES_DIR = PROJECT_DIR / "outputs" / "figures"
TABLES_DIR = PROJECT_DIR / "outputs" / "tables"

# Create the output folders if they do not exist yet (exist_ok=True means
# "don't complain if the folder is already there").
for folder in [PROCESSED_DIR, FIGURES_DIR, TABLES_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. Features (the inputs the models are allowed to see)
# ---------------------------------------------------------------------------
# All features describe "today" (day t). The models use them to predict
# PM2.5 on a FUTURE day (t + horizon). Nothing from the future is used.

# Today's weather (daily averages / totals computed in script 02)
WEATHER_FEATURES = [
    "temperature",   # mean air temperature at 2 m (degrees C)
    "humidity",      # mean relative humidity (%)
    "pressure",      # mean surface pressure (hPa)
    "rain",          # total precipitation over the day (mm)
    "cloud",         # mean cloud cover (%)
    "wind_speed",    # mean wind speed at 10 m (km/h)
    "wind_u",        # mean east-west wind component (km/h, + = blowing toward east)
    "wind_v",        # mean north-south wind component (km/h, + = blowing toward north)
]

# Where and when: season (as a smooth circle) and location
SEASON_LOCATION_FEATURES = [
    "season_sin",    # sin of day-of-year angle  } together they place the day
    "season_cos",    # cos of day-of-year angle  } on a circle (see explanation.md)
    "latitude",      # district centre latitude
    "longitude",     # district centre longitude
]

# Today's pollution (daily means)
POLLUTION_FEATURES = [
    "pm2_5",         # fine particulate matter (ug/m3)  <- also our target variable
    "pm10",          # coarse + fine particulate matter (ug/m3)
    "co",            # carbon monoxide (ug/m3)
    "no2",           # nitrogen dioxide (ug/m3)
    "so2",           # sulphur dioxide (ug/m3)
    "o3",            # ozone (ug/m3)
]

# The full feature set used in the main experiments
ALL_FEATURES = WEATHER_FEATURES + SEASON_LOCATION_FEATURES + POLLUTION_FEATURES

# A reduced set used in the "what if we did not know today's pollution?" test
NO_POLLUTION_FEATURES = WEATHER_FEATURES + SEASON_LOCATION_FEATURES


# ---------------------------------------------------------------------------
# 3. AQI categories (US EPA, 2024 revision, based on 24-hour mean PM2.5)
# ---------------------------------------------------------------------------
# A 24-hour mean PM2.5 value falls into one category:
#   Good                              0.0  -   9.0
#   Moderate                          9.1  -  35.4
#   Unhealthy for Sensitive Groups   35.5  -  55.4
#   Unhealthy                        55.5  - 125.4
#   Very Unhealthy                  125.5  - 225.4
#   Hazardous                       225.5  and above
#
# "Hazardous" days almost never happen in this data (2 district-days out of
# ~85,000), so a model could never learn them. We merge them into
# "Very Unhealthy" and call the class "Very Unhealthy+".
AQI_BIN_EDGES = [-np.inf, 9.0, 35.4, 55.4, 125.4, np.inf]
AQI_LABELS = ["Good", "Moderate", "Unhealthy for\nSensitive Groups",
              "Unhealthy", "Very\nUnhealthy+"]
AQI_SHORT_LABELS = ["Good", "Moderate", "USG", "Unhealthy", "Very Unhealthy+"]


def pm25_to_category(pm25_values):
    """
    Convert PM2.5 numbers into AQI category numbers 0..4.

    0 = Good, 1 = Moderate, 2 = USG, 3 = Unhealthy, 4 = Very Unhealthy+

    pd.cut puts each value into the interval it belongs to. With the
    default right=True, an interval like (9.0, 35.4] includes 35.4 but
    not 9.0, which matches the EPA table above.
    labels=False makes pd.cut return the interval number (0, 1, 2, ...)
    instead of a text label, which is what scikit-learn needs.
    """
    return pd.cut(pm25_values, bins=AQI_BIN_EDGES, labels=False).astype(int)


# ---------------------------------------------------------------------------
# 4. Time periods for train / validation / test
# ---------------------------------------------------------------------------
# We split by the date we are PREDICTING (the "target date"), not randomly.
# Reason: tomorrow's air is very similar to today's. A random split would put
# almost-identical days in both train and test, so the test score would look
# far better than the model really is (this is called "leakage").
#
# Validation and test are each exactly ONE full year, so both contain every
# season (clean monsoon months AND polluted winter months).
TRAIN_END = "2024-08-20"    # train:      target dates 2023-01-02 .. 2024-08-20
VAL_END = "2025-08-20"      # validation: target dates 2024-08-21 .. 2025-08-20
                            # test:       target dates 2025-08-21 .. 2026-08-20

# The forecast horizons (in days) studied in script 06
HORIZONS = [1, 3, 7]

# A fixed random seed so decision trees give identical results on every run
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# 5. Helper functions
# ---------------------------------------------------------------------------
def load_daily_data():
    """Read the daily table created by script 02 and parse the date column."""
    if not DAILY_CSV.exists():
        raise FileNotFoundError(
            f"{DAILY_CSV} not found. Run 02_build_daily_dataset.py first."
        )
    daily = pd.read_csv(DAILY_CSV, parse_dates=["date"])
    return daily


def add_targets(daily, horizon=1):
    """
    Add the two things we want to predict, `horizon` days into the future.

    For each district separately, we look `horizon` rows ahead:
      target_pm25      = mean PM2.5 on day (t + horizon)   -> regression target
      target_category  = AQI category of that value        -> classification target
      target_date      = the date being predicted          -> used for splitting

    We also add two simple "baseline" predictions that need no learning:
      persistence_pm25 = today's PM2.5     ("the future will look like today")
      (the seasonal-average baseline is added later, because it must be
       computed from the training years only)
    """
    # Work on a copy so the original table is not changed by accident.
    df = daily.copy()

    # Rows must be in time order inside each district before shifting.
    df = df.sort_values(["district", "date"]).reset_index(drop=True)

    # groupby("district") makes sure we never shift one district's values
    # into another district's rows. shift(-horizon) moves values UP by
    # `horizon` rows, so row t receives the value from row t + horizon.
    df["target_pm25"] = df.groupby("district")["pm2_5"].shift(-horizon)
    df["target_date"] = df["date"] + pd.Timedelta(days=horizon)

    # The last `horizon` days of each district have no future value -> NaN.
    # We cannot learn from (or test on) them, so we drop them.
    df = df.dropna(subset=["target_pm25"]).reset_index(drop=True)

    df["target_category"] = pm25_to_category(df["target_pm25"])

    # Baseline 1: persistence (predict that the future equals today)
    df["persistence_pm25"] = df["pm2_5"]
    df["persistence_category"] = pm25_to_category(df["pm2_5"])

    return df


def split_by_time(df):
    """
    Split rows into train / validation / test by their TARGET date.

    Returns three DataFrames.
    """
    train = df[df["target_date"] <= TRAIN_END]
    val = df[(df["target_date"] > TRAIN_END) & (df["target_date"] <= VAL_END)]
    test = df[df["target_date"] > VAL_END]
    return train, val, test


def add_seasonal_average_baseline(train, *other_sets):
    """
    Baseline 2: the "seasonal average" (also called climatology).

    For every (district, month) pair we compute the average target PM2.5 in
    the TRAINING rows only. The prediction for any later row is simply the
    average for its district and the month of its target date.
    Example: "Dhaka in January is usually about X ug/m3, so predict X."

    It uses no information about today at all, only the calendar and place.
    Computing it from training rows only keeps the test set untouched.
    """
    train = train.copy()
    train["target_month"] = train["target_date"].dt.month

    # One average per (district, month): a small lookup table
    lookup = (train.groupby(["district", "target_month"])["target_pm25"]
                   .mean()
                   .rename("seasonal_pm25")
                   .reset_index())

    results = []
    for df in (train,) + other_sets:
        df = df.copy()
        df["target_month"] = df["target_date"].dt.month
        # merge = "look up" each row's (district, month) in the table.
        # how="left" keeps every row of df, in its original order.
        df = df.merge(lookup, on=["district", "target_month"], how="left")
        df["seasonal_category"] = pm25_to_category(df["seasonal_pm25"])
        results.append(df)
    return results


# ---------------------------------------------------------------------------
# 6. Plot styling (used by all scripts so figures look consistent)
# ---------------------------------------------------------------------------
# One fixed colour per model, so a model has the same colour in every figure.
# The two baselines are drawn in greys because they are reference lines,
# not competitors.
MODEL_COLORS = {
    "Linear Regression": "#257de0",     # blue
    "Logistic Regression": "#257de0",   # blue (same family: linear model)
    "Decision Tree": "#f47230",         # orange
    "k-Nearest Neighbours": "#00b894",  # aqua
    "Persistence": "#555555",           # dark grey
    "Seasonal average": "#9a9a9a",      # light grey
}


def set_plot_style():
    """Apply one simple, clean style to every matplotlib/seaborn figure."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams["figure.dpi"] = 110      # on-screen size
    plt.rcParams["savefig.dpi"] = 200     # sharp enough for a LaTeX report
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
