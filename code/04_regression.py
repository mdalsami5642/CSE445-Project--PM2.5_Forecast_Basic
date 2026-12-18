"""
04_regression.py
================
STEP 4: REGRESSION. Predict tomorrow's daily mean PM2.5 (a number, ug/m3).

Models compared:
  Baseline A  Persistence          tomorrow = today            (no learning)
  Baseline B  Seasonal average     average for district+month  (no learning)
  Model 1     Linear Regression    (needs feature scaling only for fair coefficients)
  Model 2     Decision Tree        (hyper-parameter: max_depth)
  Model 3     k-Nearest Neighbours (hyper-parameter: k; needs feature scaling)

Procedure (the standard, honest way):
  1. Split by time:  train (2023-01 .. 2024-08) | validation (1 year) | test (1 year)
  2. Choose hyper-parameters using TRAIN -> VALIDATION only.
  3. Re-train each chosen model on TRAIN + VALIDATION.
  4. Evaluate ONCE on TEST. The test year is never used for any decision.

Outputs:
  outputs/tables/regression_validation_tuning.csv
  outputs/tables/regression_test_results.csv
  outputs/figures/04a_regression_tree_depth.png
  outputs/figures/04b_regression_knn_k.png
  outputs/figures/04c_regression_predicted_vs_actual.png
  outputs/figures/04d_regression_error_by_month.png
  outputs/figures/04e_regression_linear_coefficients.png
  outputs/figures/04f_regression_tree_importance.png

Run from the project folder with:   python code/04_regression.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import (ALL_FEATURES, FIGURES_DIR, MODEL_COLORS, RANDOM_STATE,
                    TABLES_DIR, add_seasonal_average_baseline, add_targets,
                    load_daily_data, set_plot_style, split_by_time)

set_plot_style()

# Hyper-parameter values we will try (chosen on the validation year)
TREE_DEPTHS = [2, 4, 6, 8, 10, 12, 15, 20, 25]
KNN_KS = [1, 3, 5, 10, 25, 50, 100, 200]


def regression_scores(y_true, y_pred):
    """Return the three regression metrics we report (see explanation.md)."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),            # average size of error
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),   # punishes big errors more
        "R2": r2_score(y_true, y_pred),                        # share of variance explained
    }


# ---------------------------------------------------------------------------
# 1. Data: targets one day ahead, split by time
# ---------------------------------------------------------------------------
daily = load_daily_data()
data = add_targets(daily, horizon=1)
train, val, test = split_by_time(data)

# The seasonal-average baseline is learned from the training rows only.
train, val = add_seasonal_average_baseline(train, val)

print(f"Rows  train: {len(train):,}  validation: {len(val):,}  test: {len(test):,}")

X_train, y_train = train[ALL_FEATURES], train["target_pm25"]
X_val, y_val = val[ALL_FEATURES], val["target_pm25"]

# ---------------------------------------------------------------------------
# 2. Validation phase: baselines, linear regression, and tuning
# ---------------------------------------------------------------------------
print("\n=== Validation year (used only for choosing settings) ===")
print("Persistence      :", {k: round(v, 3) for k, v in
                             regression_scores(y_val, val["persistence_pm25"]).items()})
print("Seasonal average :", {k: round(v, 3) for k, v in
                             regression_scores(y_val, val["seasonal_pm25"]).items()})

# Linear regression has no hyper-parameter to tune.
# make_pipeline(StandardScaler(), LinearRegression()) means:
#   when fitting:    learn each feature's mean and std from the TRAINING data,
#                    rescale the features, then fit the regression
#   when predicting: rescale new data with those SAME training mean/std
# Scaling does not change linear regression's predictions, but it makes the
# coefficients comparable (each one = effect of a 1-std change in a feature).
linear = make_pipeline(StandardScaler(), LinearRegression())
linear.fit(X_train, y_train)
print("Linear Regression:", {k: round(v, 3) for k, v in
                             regression_scores(y_val, linear.predict(X_val)).items()})

tuning_rows = []   # we collect every tuning result here, then save as a table

# --- Decision tree: try several max_depth values ---
# Trees do not need scaling: they only ask questions like "is humidity > 70?",
# which give the same answer whatever the units are.
print("\nTuning Decision Tree max_depth...")
for depth in TREE_DEPTHS:
    tree = DecisionTreeRegressor(max_depth=depth, random_state=RANDOM_STATE)
    tree.fit(X_train, y_train)
    train_mae = mean_absolute_error(y_train, tree.predict(X_train))
    val_mae = mean_absolute_error(y_val, tree.predict(X_val))
    tuning_rows.append({"model": "Decision Tree", "setting": "max_depth",
                        "value": depth, "train_MAE": train_mae, "val_MAE": val_mae})
    print(f"  depth={depth:2d}  train MAE={train_mae:6.2f}  validation MAE={val_mae:6.2f}")

# --- k-NN: try several k values ---
# kNN measures distances between days, so every feature must be on a
# similar scale, otherwise "pressure" (~1000) would drown out "rain" (~0-50).
print("\nTuning k-NN k (each fit+predict takes a few seconds)...")
for k in KNN_KS:
    knn = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k))
    knn.fit(X_train, y_train)
    train_mae = mean_absolute_error(y_train, knn.predict(X_train))
    val_mae = mean_absolute_error(y_val, knn.predict(X_val))
    tuning_rows.append({"model": "k-Nearest Neighbours", "setting": "k",
                        "value": k, "train_MAE": train_mae, "val_MAE": val_mae})
    print(f"  k={k:3d}  train MAE={train_mae:6.2f}  validation MAE={val_mae:6.2f}")

tuning = pd.DataFrame(tuning_rows)
tuning.round(3).to_csv(TABLES_DIR / "regression_validation_tuning.csv", index=False)

# Pick the setting with the LOWEST validation error for each model.
tree_tuning = tuning[tuning["model"] == "Decision Tree"]
knn_tuning = tuning[tuning["model"] == "k-Nearest Neighbours"]
best_depth = int(tree_tuning.loc[tree_tuning["val_MAE"].idxmin(), "value"])
best_k = int(knn_tuning.loc[knn_tuning["val_MAE"].idxmin(), "value"])
print(f"\nChosen: max_depth = {best_depth},  k = {best_k}")


def plot_tuning_curve(rows, xlabel, title, filename, best_value, log_x=False):
    """Plot train and validation error against a hyper-parameter value."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(rows["value"], rows["train_MAE"], marker="o", color="#9a9a9a",
            linewidth=2, label="Training error")
    ax.plot(rows["value"], rows["val_MAE"], marker="o", color="#257de0",
            linewidth=2, label="Validation error")
    ax.axvline(best_value, color="#f47230", linestyle="--", linewidth=1.2,
               label=f"Chosen: {best_value}")
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("MAE (µg/m³)")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.savefig(FIGURES_DIR / filename)
    plt.close(fig)


plot_tuning_curve(tree_tuning, "max_depth (tree size)",
                  "Decision tree: deeper trees memorise the training data",
                  "04a_regression_tree_depth.png", best_depth)
plot_tuning_curve(knn_tuning, "k (number of neighbours, log scale)",
                  "k-NN: small k memorises, large k over-smooths",
                  "04b_regression_knn_k.png", best_k, log_x=True)

# ---------------------------------------------------------------------------
# 3. Final phase: re-train on train + validation, evaluate once on test
# ---------------------------------------------------------------------------
# More (and more recent) data helps, and the settings are already fixed,
# so we can safely merge train and validation now.
train_full = pd.concat([train, val], ignore_index=True)
train_full = train_full.drop(columns=["target_month", "seasonal_pm25",
                                      "seasonal_category"])
train_full, test = add_seasonal_average_baseline(train_full, test)

X_full, y_full = train_full[ALL_FEATURES], train_full["target_pm25"]
X_test, y_test = test[ALL_FEATURES], test["target_pm25"]

final_models = {
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Decision Tree": DecisionTreeRegressor(max_depth=best_depth,
                                           random_state=RANDOM_STATE),
    "k-Nearest Neighbours": make_pipeline(StandardScaler(),
                                          KNeighborsRegressor(n_neighbors=best_k)),
}

# Store every model's test predictions in one table (useful for plots).
predictions = pd.DataFrame({
    "district": test["district"],
    "target_date": test["target_date"],
    "actual": y_test,
    "Persistence": test["persistence_pm25"],
    "Seasonal average": test["seasonal_pm25"],
})
for name, model in final_models.items():
    model.fit(X_full, y_full)
    predictions[name] = model.predict(X_test)

# Score everything on the test year
result_rows = []
for name in ["Persistence", "Seasonal average", "Linear Regression",
             "Decision Tree", "k-Nearest Neighbours"]:
    scores = regression_scores(predictions["actual"], predictions[name])
    result_rows.append({"model": name, **scores})
results = pd.DataFrame(result_rows)
results.round(3).to_csv(TABLES_DIR / "regression_test_results.csv", index=False)

print("\n=== TEST year results (1 day ahead) ===")
print(results.round(3).to_string(index=False))

# ---------------------------------------------------------------------------
# 4. Figures on the test year
# ---------------------------------------------------------------------------
# Fig 04c: predicted vs actual (hexbin), persistence next to the best model
learned = results[results["model"].isin(final_models.keys())]
best_model_name = learned.loc[learned["MAE"].idxmin(), "model"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
for ax, name in zip(axes, ["Persistence", best_model_name]):
    ax.hexbin(predictions["actual"], predictions[name], gridsize=50,
              cmap="Blues", mincnt=1, bins="log")
    upper = predictions["actual"].max()
    ax.plot([0, upper], [0, upper], color="#f47230", linewidth=1.2,
            label="perfect prediction")
    mae = mean_absolute_error(predictions["actual"], predictions[name])
    ax.set_title(f"{name}  (MAE = {mae:.2f})")
    ax.set_xlabel("Actual PM2.5 (µg/m³)")
    ax.legend(frameon=False, loc="upper left")
axes[0].set_ylabel("Predicted PM2.5 (µg/m³)")
fig.suptitle("Test year: predictions vs reality, 1 day ahead")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "04c_regression_predicted_vs_actual.png")
plt.close(fig)

# Fig 04d: error by month (where in the year are models good or bad?)
predictions["month"] = predictions["target_date"].dt.month
fig, ax = plt.subplots(figsize=(8, 4.2))
for name in ["Persistence", "Seasonal average", "Linear Regression",
             "Decision Tree", "k-Nearest Neighbours"]:
    abs_error = (predictions[name] - predictions["actual"]).abs()
    monthly_mae = abs_error.groupby(predictions["month"]).mean()
    style = "--" if name in ("Persistence", "Seasonal average") else "-"
    ax.plot(monthly_mae.index, monthly_mae.values, style, marker="o",
            markersize=4, linewidth=2, color=MODEL_COLORS[name], label=name)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set_ylabel("MAE (µg/m³)")
ax.set_title("Errors are largest in the polluted winter months")
ax.legend(frameon=False, fontsize=8)
fig.savefig(FIGURES_DIR / "04d_regression_error_by_month.png")
plt.close(fig)

# Fig 04e: linear regression coefficients (on standardised features)
linear_final = final_models["Linear Regression"]
coefs = pd.Series(linear_final[-1].coef_, index=ALL_FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(6.5, 5.5))
colors = ["#f47230" if c > 0 else "#257de0" for c in coefs.values]
ax.barh(coefs.index, coefs.values, color=colors)
ax.axvline(0, color="#555555", linewidth=0.8)
ax.set_xlabel("Change in predicted PM2.5 (µg/m³)\nper +1 standard deviation of the feature")
ax.set_title("Linear regression coefficients")
fig.savefig(FIGURES_DIR / "04e_regression_linear_coefficients.png")
plt.close(fig)

# Fig 04f: decision tree feature importance
tree_final = final_models["Decision Tree"]
importance = pd.Series(tree_final.feature_importances_,
                       index=ALL_FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.barh(importance.index, importance.values, color="#f47230")
ax.set_xlabel("Share of total error reduction (importance)")
ax.set_title(f"Decision tree (depth {best_depth}) feature importance")
fig.savefig(FIGURES_DIR / "04f_regression_tree_importance.png")
plt.close(fig)

print("\nLinear regression coefficients (standardised features):")
print(coefs.sort_values(key=abs, ascending=False).round(2).to_string())
print("\nTree feature importances:")
print(importance.sort_values(ascending=False).round(3).to_string())
print("\nSaved tables and figures. Done.")
