"""
01_inspect_raw_data.py
======================
STEP 1: Look at the raw hourly data before changing anything.

Goal: answer basic questions BEFORE any modelling.
  - How many rows and columns? What does each column contain?
  - Are there missing values or duplicate rows?
  - Does every district cover the same hours, with no gaps?
  - Are the values in sensible physical ranges?
  - What does a typical day look like hour by hour?

Outputs:
  outputs/tables/raw_summary_statistics.csv
  outputs/figures/01_hourly_cycle_pm25.png

Run from the project folder with:   python code/01_inspect_raw_data.py
"""

import matplotlib.pyplot as plt
import pandas as pd

from common import RAW_CSV, FIGURES_DIR, TABLES_DIR, set_plot_style

set_plot_style()

# ---------------------------------------------------------------------------
# 1. Load the raw CSV
# ---------------------------------------------------------------------------
print("Loading raw data (about 300 MB, this can take ~20 seconds)...")
raw = pd.read_csv(RAW_CSV)

print("\n=== Shape ===")
print(f"{raw.shape[0]:,} rows x {raw.shape[1]} columns")

print("\n=== Column names and data types ===")
print(raw.dtypes.to_string())

print("\n=== First 3 rows ===")
print(raw.head(3).T.to_string())   # .T (transpose) makes wide rows readable

# ---------------------------------------------------------------------------
# 2. Missing values and duplicates
# ---------------------------------------------------------------------------
print("\n=== Missing values per column ===")
missing = raw.isna().sum()
print(missing.to_string())
print(f"Total missing cells: {missing.sum()}")

# A duplicate here would mean the same district appears twice for one hour.
n_duplicates = raw.duplicated(subset=["district", "datetime"]).sum()
print(f"\nDuplicate (district, datetime) rows: {n_duplicates}")

# ---------------------------------------------------------------------------
# 3. Time coverage
# ---------------------------------------------------------------------------
# The timestamps end with "Z", which means UTC (Coordinated Universal Time).
# Bangladesh is 6 hours ahead of UTC, so we also show local time.
raw["datetime_utc"] = pd.to_datetime(raw["datetime"])
raw["datetime_local"] = raw["datetime_utc"].dt.tz_convert("Asia/Dhaka")

print("\n=== Time range ===")
print("UTC   :", raw["datetime_utc"].min(), "->", raw["datetime_utc"].max())
print("Local :", raw["datetime_local"].min(), "->", raw["datetime_local"].max())

print("\n=== Districts ===")
rows_per_district = raw.groupby("district").size()
print(f"Number of districts: {rows_per_district.size}")
print(f"Rows per district: min={rows_per_district.min()}, "
      f"max={rows_per_district.max()}  (same number = equal coverage)")
print(f"That is {rows_per_district.min() / 24:.0f} days of hourly data each.")

# Check for gaps: inside each district, consecutive timestamps should be
# exactly 1 hour apart.
raw = raw.sort_values(["district", "datetime_utc"])
time_steps = raw.groupby("district")["datetime_utc"].diff().dropna()
print("\nTime step between consecutive rows (should all be 1 hour):")
print(time_steps.value_counts().to_string())

# ---------------------------------------------------------------------------
# 4. Value ranges
# ---------------------------------------------------------------------------
numeric_cols = raw.select_dtypes("number").columns
summary = raw[numeric_cols].describe().T     # count, mean, std, min, quartiles, max
summary.to_csv(TABLES_DIR / "raw_summary_statistics.csv")
print("\n=== Summary statistics (also saved to outputs/tables) ===")
print(summary.round(1).to_string())

# ---------------------------------------------------------------------------
# 5. The daily cycle (why we later average to whole days)
# ---------------------------------------------------------------------------
# PM2.5 changes a lot within a single day (night-time build-up, afternoon
# mixing). We plot the average PM2.5 for each local hour of the day,
# separately for a winter month and a monsoon month.
raw["hour_local"] = raw["datetime_local"].dt.hour
raw["month"] = raw["datetime_local"].dt.month

fig, ax = plt.subplots(figsize=(7, 4))
for month, name, color in [(1, "January (dry winter)", "#f47230"),
                           (7, "July (monsoon)", "#257de0")]:
    subset = raw[raw["month"] == month]
    hourly_mean = subset.groupby("hour_local")["pm2_5"].mean()
    ax.plot(hourly_mean.index, hourly_mean.values, marker="o",
            markersize=4, linewidth=2, color=color, label=name)

ax.set_xlabel("Hour of day (Bangladesh local time)")
ax.set_ylabel("Average PM2.5 (µg/m³)")
ax.set_title("PM2.5 rises at night and drops in the afternoon")
ax.set_xticks(range(0, 24, 3))
ax.set_ylim(bottom=0)
ax.legend(frameon=False)
fig.savefig(FIGURES_DIR / "01_hourly_cycle_pm25.png")
plt.close(fig)

print("\nSaved figure: outputs/figures/01_hourly_cycle_pm25.png")
print("Done.")
