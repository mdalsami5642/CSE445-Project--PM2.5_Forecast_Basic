"""
08_report_extra_figures.py
==========================
Three extra figures used in the LaTeX report.

  08a  The "memory vs season" theory (explanation.md section 11.7):
       left  - how fast today's ANOMALY (deviation from the district-month
               normal) is forgotten, compared with the raw PM2.5;
       right - the error each forecast rule should make according to the
               theory, as a function of the horizon.
  08b  The time split: national daily mean PM2.5 with the train /
       validation / test periods shaded.
  08c  Next steps: best baseline vs best course model vs gradient boosting
       vs gradient boosting with target-day weather (needs scripts 06, 07).

Run from the project folder with:   python code/08_report_extra_figures.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (FIGURES_DIR, TABLES_DIR, TRAIN_END, VAL_END,
                    load_daily_data, set_plot_style)

set_plot_style()
daily = load_daily_data().sort_values(["district", "date"])

# ---------------------------------------------------------------------------
# 08a: memory vs season
# ---------------------------------------------------------------------------
# Anomaly = PM2.5 minus that district's average for that calendar month.
daily["month"] = daily["date"].dt.month
normal = daily.groupby(["district", "month"])["pm2_5"].transform("mean")
daily["anomaly"] = daily["pm2_5"] - normal

lags = np.arange(1, 15)
raw_corr, anomaly_corr = [], []
for h in lags:
    raw_future = daily.groupby("district")["pm2_5"].shift(-h)
    anomaly_future = daily.groupby("district")["anomaly"].shift(-h)
    raw_corr.append(daily["pm2_5"].corr(raw_future))
    anomaly_corr.append(daily["anomaly"].corr(anomaly_future))
anomaly_corr = np.array(anomaly_corr)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

ax = axes[0]
ax.plot(lags, raw_corr, marker="o", color="#9a9a9a", linewidth=2,
        label="raw PM2.5 (memory + season)")
ax.plot(lags, anomaly_corr, marker="o", color="#257de0", linewidth=2,
        label="anomaly (memory only)")
ax.axhline(0.5, color="#f47230", linestyle="--", linewidth=1.2)
ax.text(14, 0.52, "0.5 = break-even point", ha="right", fontsize=8,
        color="#f47230")
ax.set_xlabel("Days ahead (h)")
ax.set_ylabel("Correlation with day t + h")
ax.set_title("Removing the season reveals how fast memory fades")
ax.set_xticks(lags)
ax.set_ylim(-0.05, 1.0)
ax.legend(frameon=False, fontsize=8)

# Theory: errors relative to the anomaly variance sigma^2, using the
# measured anomaly correlations r_h in place of rho^h.
ax = axes[1]
persistence = 2 * (1 - anomaly_corr)
seasonal = np.ones_like(anomaly_corr)
ideal = 1 - anomaly_corr ** 2
ax.plot(lags, persistence, "--", marker="o", color="#555555", linewidth=2,
        label="Persistence: 2(1 - r_h)")
ax.plot(lags, seasonal, "--", color="#9a9a9a", linewidth=2,
        label="Seasonal average: 1")
ax.plot(lags, ideal, marker="o", color="#00b894", linewidth=2,
        label="Ideal blend: 1 - r_h²")
ax.fill_between(lags, ideal, np.minimum(persistence, seasonal),
                color="#00b894", alpha=0.12, label="room for a learned model")
ax.set_xlabel("Days ahead (h)")
ax.set_ylabel("Expected squared error / σ²")
ax.set_title("Theory: the best rule changes with the horizon")
ax.set_xticks(lags)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "08a_memory_vs_season_theory.png")
plt.close(fig)
print("Anomaly correlation by lag:", dict(zip(lags.tolist(), anomaly_corr.round(3))))

# ---------------------------------------------------------------------------
# 08b: the train / validation / test split on a timeline
# ---------------------------------------------------------------------------
national = daily.groupby("date")["pm2_5"].mean()
fig, ax = plt.subplots(figsize=(11, 3.6))
periods = [("2023-01-02", TRAIN_END, "#257de0", "Train"),
           (TRAIN_END, VAL_END, "#f47230", "Validation"),
           (VAL_END, "2026-08-20", "#00b894", "Test")]
for start, end, color, name in periods:
    ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=color, alpha=0.12)
    middle = pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2
    ax.text(middle, 168, name, ha="center", fontsize=10, color=color,
            fontweight="bold")
ax.plot(national.index, national.values, color="#333333", linewidth=0.8)
ax.set_ylim(0, 185)
ax.set_ylabel("National mean PM2.5 (µg/m³)")
ax.set_title("Chronological split: validation and test each span one full seasonal cycle")
fig.savefig(FIGURES_DIR / "08b_time_split.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 08c: next steps summary
# ---------------------------------------------------------------------------
horizon_results = pd.read_csv(TABLES_DIR / "horizon_experiment_results.csv")
next_steps = pd.read_csv(TABLES_DIR / "next_steps_results.csv")
reg = horizon_results[(horizon_results["task"] == "regression")
                      & (horizon_results["features"] == "all features")]

rows = []
for h in [1, 3, 7]:
    part = reg[reg["horizon"] == h]
    baselines = part[part["model"].isin(["Persistence", "Seasonal average"])]
    learned = part[~part["model"].isin(["Persistence", "Seasonal average"])]
    ns = next_steps[next_steps["horizon"] == h].set_index("model")["MAE"]
    rows.append({"h": h,
                 "Best baseline": baselines["score"].min(),
                 "Best course model": learned["score"].min(),
                 "Gradient boosting (tuned)": min(ns["Gradient Boosting (level)"],
                                                  ns["Gradient Boosting (anomaly)"]),
                 "Gradient boosting + target-day weather":
                     ns["Gradient Boosting + target-day weather"]})
summary = pd.DataFrame(rows).set_index("h")
print(summary.round(2))

colors = ["#9a9a9a", "#257de0", "#f47230", "#00b894"]
fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.arange(len(summary))
width = 0.2
for i, (column, color) in enumerate(zip(summary.columns, colors)):
    bars = ax.bar(x + (i - 1.5) * width, summary[column], width=width,
                  color=color, label=column)
    for bar, value in zip(bars, summary[column]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.15, f"{value:.1f}",
                ha="center", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels([f"{h} day{'s' if h > 1 else ''} ahead" for h in summary.index])
ax.set_ylabel("Test MAE (µg/m³, lower is better)")
ax.set_ylim(0, 16)
ax.set_title("Better information helps more than a better model alone")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
fig.savefig(FIGURES_DIR / "08c_next_steps_summary.png")
plt.close(fig)

print("Saved 08a, 08b, 08c figures.")
