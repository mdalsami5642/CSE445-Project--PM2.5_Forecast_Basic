"""
03_explore_daily_data.py
========================
STEP 3: Exploratory Data Analysis (EDA) on the daily table.

Every figure here answers one question that later shapes a modelling choice:
  Fig 03a  How does PM2.5 change across the year?        -> season features
  Fig 03b  Which districts are most polluted?            -> location features
  Fig 03c  How common is each AQI category?              -> class imbalance, macro-F1
  Fig 03d  How does PM2.5 relate to the weather?          -> which features may help
  Fig 03e  Which variables move together?                 -> correlation, redundancy
  Fig 03f  How similar is today to the next days?         -> persistence baseline, horizons
  Fig 03g  What do two contrasting districts look like?   -> a feel for the time series

Outputs: outputs/figures/03*.png and a few printed numbers.

Run from the project folder with:   python code/03_explore_daily_data.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import (FIGURES_DIR, TABLES_DIR, AQI_BIN_EDGES, AQI_LABELS,
                    load_daily_data, pm25_to_category, set_plot_style)

set_plot_style()
daily = load_daily_data()
daily["month"] = daily["date"].dt.month
daily["category"] = pm25_to_category(daily["pm2_5"])

print(f"Daily rows: {len(daily):,}")
print("\nDaily mean PM2.5 summary (ug/m3):")
print(daily["pm2_5"].describe().round(1).to_string())

# The EPA category boundaries, drawn as dashed lines on some plots.
BOUNDARIES = [9.0, 35.4, 55.4, 125.4]

# ---------------------------------------------------------------------------
# Fig 03a: PM2.5 by month (seasonality)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4.2))
sns.boxplot(data=daily, x="month", y="pm2_5", color="#9cc3ee",
            fliersize=1, linewidth=0.8, ax=ax)
for b in BOUNDARIES:
    ax.axhline(b, color="#555555", linestyle="--", linewidth=0.8)
# Label each dashed line just OUTSIDE the right edge of the plot, so the
# text never covers the boxes. clip_on=False allows drawing outside the axes.
for b, name in zip(BOUNDARIES, ["Good | Moderate", "Moderate | USG",
                                "USG | Unhealthy", "Unhealthy | Very Unh."]):
    ax.text(11.7, b, name, va="center", ha="left", fontsize=7,
            color="#555555", clip_on=False)
ax.set_xticks(range(12))
ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set_xlabel("")
ax.set_ylabel("Daily mean PM2.5 (µg/m³)")
ax.set_title("Strong seasonal cycle: polluted dry winter, clean monsoon")
fig.savefig(FIGURES_DIR / "03a_pm25_by_month.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig 03b: average PM2.5 per district, drawn at its map position
# ---------------------------------------------------------------------------
district_mean = (daily.groupby("district")
                      .agg(pm2_5=("pm2_5", "mean"),
                           latitude=("latitude", "first"),
                           longitude=("longitude", "first"))
                      .reset_index())
print("\nCleanest 3 districts:")
print(district_mean.nsmallest(3, "pm2_5")[["district", "pm2_5"]].round(1).to_string(index=False))
print("Most polluted 3 districts:")
print(district_mean.nlargest(3, "pm2_5")[["district", "pm2_5"]].round(1).to_string(index=False))

fig, ax = plt.subplots(figsize=(5.5, 6.5))
points = ax.scatter(district_mean["longitude"], district_mean["latitude"],
                    c=district_mean["pm2_5"], cmap="Oranges", s=110,
                    edgecolor="#555555", linewidth=0.5)
fig.colorbar(points, ax=ax, label="Average daily PM2.5 (µg/m³)", shrink=0.7)
# Name a few districts so the reader can orient themselves
for name in ["Dhaka", "Rajshahi", "Chattogram", "Sylhet", "Khulna",
             "Bandarban", "Cox's Bazar", "Rangpur", "Barishal"]:
    row = district_mean[district_mean["district"] == name]
    if len(row) == 1:
        # Districts on the far east edge get their label on the LEFT side,
        # so the text does not run into the colour bar.
        on_east_edge = row["longitude"].iloc[0] > 91.8
        ax.annotate(name, (row["longitude"].iloc[0], row["latitude"].iloc[0]),
                    xytext=(-8 if on_east_edge else 6, 4),
                    ha="right" if on_east_edge else "left",
                    textcoords="offset points", fontsize=8)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("The north-west is the most polluted,\nthe south-east hills the cleanest")
ax.set_aspect("equal")
fig.savefig(FIGURES_DIR / "03b_pm25_by_district_map.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig 03c: how common is each AQI category?
# ---------------------------------------------------------------------------
counts = daily["category"].value_counts().sort_index()
shares = counts / counts.sum() * 100
print("\nAQI category shares (% of district-days):")
for label, share in zip(AQI_LABELS, shares):
    print(f"  {label.replace(chr(10), ' '):32s} {share:5.1f}%")

fig, ax = plt.subplots(figsize=(7, 3.8))
bars = ax.bar(range(len(counts)), shares.values, color="#257de0", width=0.6)
for bar, share in zip(bars, shares.values):
    ax.text(bar.get_x() + bar.get_width() / 2, share + 0.8, f"{share:.1f}%",
            ha="center", fontsize=9)
ax.set_xticks(range(len(counts)))
ax.set_xticklabels(AQI_LABELS, fontsize=9)
ax.set_ylabel("Share of district-days (%)")
ax.set_title("Imbalanced classes: 'Good' and 'Very Unhealthy+' are rare")
fig.savefig(FIGURES_DIR / "03c_aqi_category_shares.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig 03d: PM2.5 against four weather variables (hexbin = 2D histogram)
# ---------------------------------------------------------------------------
# With 85,000 points a normal scatter plot becomes a solid blob. A hexbin
# counts how many points fall into each small hexagon and colours it.
weather_vars = [("temperature", "Temperature (°C)"),
                ("humidity", "Relative humidity (%)"),
                ("wind_speed", "Wind speed (km/h)"),
                ("rain", "Daily rain (mm, log scale)")]
fig, axes = plt.subplots(2, 2, figsize=(9, 7))
for ax, (col, label) in zip(axes.ravel(), weather_vars):
    x = daily[col]
    xscale = "linear"
    if col == "rain":
        x = daily[col] + 0.1      # +0.1 so dry days (0 mm) can be shown on a log axis
        xscale = "log"
    ax.hexbin(x, daily["pm2_5"], gridsize=40, cmap="Blues", mincnt=1,
              bins="log", xscale=xscale)
    ax.set_xlabel(label)
    ax.set_ylabel("PM2.5 (µg/m³)")
    corr = daily[col].corr(daily["pm2_5"])
    ax.set_title(f"correlation r = {corr:+.2f}", fontsize=10)
fig.suptitle("Cold, dry, calm days are the polluted ones", y=1.0)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "03d_pm25_vs_weather.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig 03e: correlation heatmap
# ---------------------------------------------------------------------------
# Add "tomorrow's PM2.5" so we can see which of today's variables relate to it.
daily = daily.sort_values(["district", "date"])
daily["pm2_5_tomorrow"] = daily.groupby("district")["pm2_5"].shift(-1)

cols = ["pm2_5_tomorrow", "pm2_5", "pm10", "co", "no2", "so2", "o3",
        "temperature", "humidity", "pressure", "rain", "cloud",
        "wind_speed", "wind_u", "wind_v", "season_sin", "season_cos",
        "latitude", "longitude"]
corr_matrix = daily[cols].corr()
corr_matrix.round(3).to_csv(TABLES_DIR / "correlation_matrix.csv")

fig, ax = plt.subplots(figsize=(10, 8.5))
sns.heatmap(corr_matrix, cmap="vlag", vmin=-1, vmax=1, center=0,
            annot=True, fmt=".1f", annot_kws={"size": 7},
            square=True, cbar_kws={"shrink": 0.7, "label": "Pearson r"}, ax=ax)
ax.set_title("Correlations between today's variables and tomorrow's PM2.5")
fig.savefig(FIGURES_DIR / "03e_correlation_heatmap.png")
plt.close(fig)

print("\nCorrelation of each variable with TOMORROW's PM2.5:")
print(corr_matrix["pm2_5_tomorrow"].drop("pm2_5_tomorrow")
      .sort_values(key=abs, ascending=False).round(2).to_string())

# ---------------------------------------------------------------------------
# Fig 03f: how quickly does "memory" fade? (autocorrelation)
# ---------------------------------------------------------------------------
# For lag h, correlate PM2.5 today with PM2.5 h days later (same district).
# High correlation = today is a good guess for that future day.
lags = range(1, 15)
autocorr = []
for h in lags:
    future = daily.groupby("district")["pm2_5"].shift(-h)
    autocorr.append(daily["pm2_5"].corr(future))
print("\nCorrelation between today and h days later:")
for h, r in zip(lags, autocorr):
    print(f"  h={h:2d}: r={r:.3f}")

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(list(lags), autocorr, marker="o", color="#257de0", linewidth=2)
for h in [1, 3, 7]:
    ax.annotate(f"{autocorr[h - 1]:.2f}", (h, autocorr[h - 1]),
                xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
ax.set_xlabel("Days ahead (h)")
ax.set_ylabel("Correlation of PM2.5 today\nwith PM2.5 h days later")
ax.set_title("Today says a lot about tomorrow, less about next week")
ax.set_xticks(list(lags))
ax.set_ylim(0.5, 1.0)
fig.savefig(FIGURES_DIR / "03f_autocorrelation.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Fig 03g: two contrasting districts over time
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 3.8))
for name, color in [("Dhaka", "#f47230"), ("Bandarban", "#257de0")]:
    d = daily[daily["district"] == name]
    ax.plot(d["date"], d["pm2_5"], color=color, linewidth=0.8, label=name)
for b in BOUNDARIES:
    ax.axhline(b, color="#999999", linestyle="--", linewidth=0.6)
ax.set_ylabel("Daily mean PM2.5 (µg/m³)")
ax.set_title("Every winter the same pattern: high and jumpy; every monsoon: low and calm")
ax.legend(frameon=False, loc="upper right")
fig.savefig(FIGURES_DIR / "03g_timeseries_two_districts.png")
plt.close(fig)

print("\nSaved all EDA figures to outputs/figures/")
