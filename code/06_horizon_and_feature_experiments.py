"""
06_horizon_and_feature_experiments.py
=====================================
STEP 6: The two research questions that make this more than a model list.

Question 1 (forecast horizon):
  How does the ranking of models and baselines change when we forecast
  1, 3 or 7 days ahead instead of only tomorrow?

Question 2 (feature ablation):
  How much do the models depend on knowing TODAY's pollution?
  We repeat everything with the pollution features removed
  (weather + season + location only).

For every (horizon, feature set) combination we repeat the full honest
procedure from scripts 04 and 05: tune on validation, re-train on
train + validation, evaluate once on test.

Because we split by TARGET date, every horizon is tested on exactly the
same days (the test year), so the comparison across horizons is fair.

Outputs:
  outputs/tables/horizon_experiment_results.csv
  outputs/figures/06a_horizon_regression.png
  outputs/figures/06b_horizon_classification.png
  outputs/figures/06c_feature_ablation.png

Run from the project folder with:   python code/06_horizon_and_feature_experiments.py
(takes a few minutes: k-NN is re-tuned 12 times)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from common import (ALL_FEATURES, FIGURES_DIR, HORIZONS, MODEL_COLORS,
                    NO_POLLUTION_FEATURES, RANDOM_STATE, TABLES_DIR,
                    add_seasonal_average_baseline, add_targets,
                    load_daily_data, set_plot_style, split_by_time)

set_plot_style()

# Slightly smaller grids than scripts 04/05 to keep the run time reasonable.
TREE_DEPTHS = [4, 6, 8, 10, 12, 15]
KNN_KS = [10, 25, 50, 100]
CLASSES = [0, 1, 2, 3, 4]


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", labels=CLASSES,
                    zero_division=0)


def pick_best_setting(make_model, settings, X_tr, y_tr, X_va, y_va, score_fn,
                      higher_is_better):
    """
    Try each setting, score it on validation, return the best one.

    make_model : a small function that builds a fresh model for one setting
    score_fn   : mean_absolute_error (lower is better) or macro_f1 (higher)
    """
    scores = []
    for s in settings:
        model = make_model(s)
        model.fit(X_tr, y_tr)
        scores.append(score_fn(y_va, model.predict(X_va)))
    best_index = int(np.argmax(scores)) if higher_is_better else int(np.argmin(scores))
    return settings[best_index]


def run_one_experiment(daily, horizon, features, feature_set_name):
    """Run regression AND classification for one horizon and feature set."""
    data = add_targets(daily, horizon=horizon)
    train, val, test = split_by_time(data)

    # Final training set = train + validation; baselines from it only.
    train_full = pd.concat([train, val], ignore_index=True)
    train_full, test = add_seasonal_average_baseline(train_full, test)

    rows = []

    # ---- Baselines (no learning, so they do not depend on the feature set)
    rows.append({"task": "regression", "model": "Persistence",
                 "score": mean_absolute_error(test["target_pm25"], test["persistence_pm25"])})
    rows.append({"task": "regression", "model": "Seasonal average",
                 "score": mean_absolute_error(test["target_pm25"], test["seasonal_pm25"])})
    rows.append({"task": "classification", "model": "Persistence",
                 "score": macro_f1(test["target_category"], test["persistence_category"])})
    rows.append({"task": "classification", "model": "Seasonal average",
                 "score": macro_f1(test["target_category"], test["seasonal_category"])})

    # ---- Regression models
    Xtr, ytr = train[features], train["target_pm25"]
    Xva, yva = val[features], val["target_pm25"]
    depth = pick_best_setting(
        lambda d: DecisionTreeRegressor(max_depth=d, random_state=RANDOM_STATE),
        TREE_DEPTHS, Xtr, ytr, Xva, yva, mean_absolute_error, higher_is_better=False)
    k = pick_best_setting(
        lambda k: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k)),
        KNN_KS, Xtr, ytr, Xva, yva, mean_absolute_error, higher_is_better=False)
    regressors = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Decision Tree": DecisionTreeRegressor(max_depth=depth, random_state=RANDOM_STATE),
        "k-Nearest Neighbours": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k)),
    }
    for name, model in regressors.items():
        model.fit(train_full[features], train_full["target_pm25"])
        mae = mean_absolute_error(test["target_pm25"], model.predict(test[features]))
        rows.append({"task": "regression", "model": name, "score": mae})

    # ---- Classification models
    ytr_c, yva_c = train["target_category"], val["target_category"]
    depth_c = pick_best_setting(
        lambda d: DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE),
        TREE_DEPTHS, Xtr, ytr_c, Xva, yva_c, macro_f1, higher_is_better=True)
    k_c = pick_best_setting(
        lambda k: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)),
        KNN_KS, Xtr, ytr_c, Xva, yva_c, macro_f1, higher_is_better=True)
    classifiers = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=depth_c, random_state=RANDOM_STATE),
        "k-Nearest Neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k_c)),
    }
    for name, model in classifiers.items():
        model.fit(train_full[features], train_full["target_category"])
        f1 = macro_f1(test["target_category"], model.predict(test[features]))
        rows.append({"task": "classification", "model": name, "score": f1})

    print(f"  horizon={horizon}, features={feature_set_name}: "
          f"tree depth (reg/clf)={depth}/{depth_c}, k (reg/clf)={k}/{k_c}")

    for r in rows:
        r["horizon"] = horizon
        r["features"] = feature_set_name
        r["metric"] = "MAE" if r["task"] == "regression" else "macro_F1"
    return rows


# ---------------------------------------------------------------------------
# Run all combinations
# ---------------------------------------------------------------------------
daily = load_daily_data()
all_rows = []
for horizon in HORIZONS:
    for features, name in [(ALL_FEATURES, "all features"),
                           (NO_POLLUTION_FEATURES, "no pollution features")]:
        all_rows += run_one_experiment(daily, horizon, features, name)

results = pd.DataFrame(all_rows)[["task", "metric", "horizon", "features",
                                  "model", "score"]]
results.round(4).to_csv(TABLES_DIR / "horizon_experiment_results.csv", index=False)

# Pretty print: one small table per task
for task in ["regression", "classification"]:
    table = (results[(results["task"] == task) & (results["features"] == "all features")]
             .pivot(index="model", columns="horizon", values="score"))
    metric = "MAE (lower is better)" if task == "regression" else "macro-F1 (higher is better)"
    print(f"\n=== {task.upper()}, all features, test year, {metric} ===")
    print(table.round(3).to_string())

# ---------------------------------------------------------------------------
# Figures 06a / 06b: score vs horizon (all features)
# ---------------------------------------------------------------------------
def plot_horizon(task, learned_models, ylabel, title, filename):
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    subset = results[(results["task"] == task) & (results["features"] == "all features")]
    for name in ["Persistence", "Seasonal average"] + learned_models:
        line = subset[subset["model"] == name].sort_values("horizon")
        style = "--" if name in ("Persistence", "Seasonal average") else "-"
        ax.plot(line["horizon"], line["score"], style, marker="o", linewidth=2,
                markersize=6, color=MODEL_COLORS[name], label=name)
    ax.set_xticks(HORIZONS)
    ax.set_xlabel("Forecast horizon (days ahead)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(FIGURES_DIR / filename)
    plt.close(fig)


plot_horizon("regression",
             ["Linear Regression", "Decision Tree", "k-Nearest Neighbours"],
             "Test MAE (µg/m³, lower is better)",
             "Regression: who wins depends on how far ahead",
             "06a_horizon_regression.png")
plot_horizon("classification",
             ["Logistic Regression", "Decision Tree", "k-Nearest Neighbours"],
             "Test macro-F1 (higher is better)",
             "Classification: who wins depends on how far ahead",
             "06b_horizon_classification.png")

# ---------------------------------------------------------------------------
# Figure 06c: feature ablation (regression MAE), all features vs no pollution
# ---------------------------------------------------------------------------
learned = ["Linear Regression", "Decision Tree", "k-Nearest Neighbours"]
reg = results[(results["task"] == "regression") & (results["model"].isin(learned))]

fig, axes = plt.subplots(1, len(HORIZONS), figsize=(11, 3.9), sharey=True)
for ax, horizon in zip(axes, HORIZONS):
    part = reg[reg["horizon"] == horizon]
    x = np.arange(len(learned))
    with_p = [part[(part["model"] == m) & (part["features"] == "all features")]["score"].iloc[0]
              for m in learned]
    without_p = [part[(part["model"] == m) & (part["features"] == "no pollution features")]["score"].iloc[0]
                 for m in learned]
    ax.bar(x - 0.18, with_p, width=0.36, color="#257de0", label="all features")
    ax.bar(x + 0.18, without_p, width=0.36, color="#9cc3ee",
           label="weather + season + location only")
    # The persistence baseline as a reference line
    persist = results[(results["task"] == "regression") & (results["horizon"] == horizon)
                      & (results["model"] == "Persistence")]["score"].iloc[0]
    ax.axhline(persist, color="#555555", linestyle="--", linewidth=1,
               label="Persistence baseline")
    ax.set_xticks(x)
    ax.set_xticklabels(["Linear", "Tree", "k-NN"])
    ax.set_title(f"{horizon} day(s) ahead")
axes[0].set_ylabel("Test MAE (µg/m³)")
axes[0].legend(frameon=False, fontsize=7, loc="upper left")
fig.suptitle("Knowing today's pollution matters most for short horizons", y=1.02)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "06c_feature_ablation.png")
plt.close(fig)

print("\nSaved table and figures. Done.")
