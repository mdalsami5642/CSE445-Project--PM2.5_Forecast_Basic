"""
02_build_daily_dataset.py
=========================
STEP 2: Turn ~2 million hourly rows into one row per district per day.

What happens here, in order:
  1. Convert timestamps from UTC to Bangladesh local time (UTC+6), so that
     a "day" means a real Bangladeshi calendar day (midnight to midnight).
  2. Turn wind direction (an angle) into two wind components (u, v),
     because angles cannot be averaged directly (see explanation.md).
  3. Average (or sum, for rain) each variable over the 24 hours of each day.
  4. Add two "season" features (sine and cosine of the day of the year).
  5. Save the result as data_processed/daily_district_data.csv.

Columns we deliberately DROP:
  - dew_point_2m: it is calculated from temperature and humidity, so it
    adds no new information, only repeats it.
  - all us_aqi_* columns: they are calculated from the pollutant columns
    (and are running 24-hour values), so they would only duplicate what
    we already have. We compute our own AQI category later from PM2.5.
  - district_pcode, district_key: just other names for the district.

Output:
  data_processed/daily_district_data.csv   (64 districts x 1,328 days)

Run from the project folder with:   python code/02_build_daily_dataset.py
"""

import numpy as np
import pandas as pd

from common import RAW_CSV, DAILY_CSV

# ---------------------------------------------------------------------------
# 1. Load the raw data and convert time to local Bangladesh time
# ---------------------------------------------------------------------------
print("Loading raw data...")
raw = pd.read_csv(RAW_CSV)

# "2022-12-31T18:00:00Z" in UTC is 2023-01-01 00:00 in Dhaka.
raw["datetime_local"] = (pd.to_datetime(raw["datetime"])     # read as UTC
                           .dt.tz_convert("Asia/Dhaka"))     # shift to UTC+6

# .dt.date keeps only the calendar date (drops the hour).
raw["date"] = pd.to_datetime(raw["datetime_local"].dt.date)

# ---------------------------------------------------------------------------
# 2. Wind direction -> wind components
# ---------------------------------------------------------------------------
# Wind direction is given in degrees, measured as the direction the wind
# comes FROM (0 = from the north, 90 = from the east, ...).
# Problem: the average of 350 deg and 10 deg is 180 deg (south!), even though
# both winds come from roughly north. Angles wrap around, averages don't.
#
# Fix: describe each hourly wind as an arrow with two parts:
#   u = how strongly the air moves toward the EAST  (negative = toward west)
#   v = how strongly the air moves toward the NORTH (negative = toward south)
# These are ordinary numbers and CAN be averaged safely.
# The minus signs convert "coming from" into "blowing toward".
angle_radians = np.deg2rad(raw["wind_direction_10m"])
raw["wind_u"] = -raw["wind_speed_10m"] * np.sin(angle_radians)
raw["wind_v"] = -raw["wind_speed_10m"] * np.cos(angle_radians)

# ---------------------------------------------------------------------------
# 3. Aggregate hours -> days, separately for each district
# ---------------------------------------------------------------------------
# Each entry below reads:  new_column = (raw_column, how_to_combine)
# Most variables use the daily MEAN. Rain uses the daily SUM, because
# "total rain that day" is the meaningful quantity.
# Latitude/longitude never change within a district, so "first" is enough.
print("Aggregating to daily values...")
daily = (raw.groupby(["district", "date"])
            .agg(temperature=("temperature_2m", "mean"),
                 humidity=("relative_humidity_2m", "mean"),
                 pressure=("surface_pressure", "mean"),
                 rain=("precipitation", "sum"),
                 cloud=("cloud_cover", "mean"),
                 wind_speed=("wind_speed_10m", "mean"),
                 wind_u=("wind_u", "mean"),
                 wind_v=("wind_v", "mean"),
                 pm2_5=("pm2_5", "mean"),
                 pm10=("pm10", "mean"),
                 co=("carbon_monoxide", "mean"),
                 no2=("nitrogen_dioxide", "mean"),
                 so2=("sulphur_dioxide", "mean"),
                 o3=("ozone", "mean"),
                 latitude=("latitude", "first"),
                 longitude=("longitude", "first"),
                 hours_in_day=("pm2_5", "size"))   # quality check, should be 24
            .reset_index())

# Quality check: every day must be built from all 24 hours.
incomplete_days = (daily["hours_in_day"] != 24).sum()
print(f"Days with fewer than 24 hours: {incomplete_days}")
daily = daily[daily["hours_in_day"] == 24].drop(columns="hours_in_day")

# ---------------------------------------------------------------------------
# 4. Season features
# ---------------------------------------------------------------------------
# Day of year runs 1, 2, ..., 365 and then jumps back to 1. To a model,
# 31 December (365) and 1 January (1) would look as far apart as possible,
# although they are neighbours with nearly identical weather.
# Fix: place each day on a circle. The angle is 2*pi*day/365.25.
# (sin, cos) of that angle are the coordinates of the point on the circle,
# so 31 Dec and 1 Jan end up right next to each other.
day_of_year = daily["date"].dt.dayofyear
angle = 2 * np.pi * day_of_year / 365.25
daily["season_sin"] = np.sin(angle)
daily["season_cos"] = np.cos(angle)

# Round to keep the CSV file small and readable (no real precision is lost).
number_columns = daily.select_dtypes("number").columns   # skip text/date columns
daily[number_columns] = daily[number_columns].round(4)

# ---------------------------------------------------------------------------
# 5. Save
# ---------------------------------------------------------------------------
daily = daily.sort_values(["district", "date"]).reset_index(drop=True)
daily.to_csv(DAILY_CSV, index=False)

print(f"\nDaily table: {daily.shape[0]:,} rows x {daily.shape[1]} columns")
print(f"Districts: {daily['district'].nunique()}, "
      f"days per district: {daily.groupby('district').size().iloc[0]}")
print(f"Dates: {daily['date'].min().date()} -> {daily['date'].max().date()}")
print(f"Saved: {DAILY_CSV}")
print(daily.head().to_string())
