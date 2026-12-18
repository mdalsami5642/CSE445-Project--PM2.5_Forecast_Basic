"""
05_classification.py
====================
STEP 5: CLASSIFICATION. Predict tomorrow's AQI category (one of 5 classes).

Classes (from tomorrow's 24-hour mean PM2.5, US EPA 2024 breakpoints):
  0 Good | 1 Moderate | 2 Unhealthy for Sensitive Groups | 3 Unhealthy | 4 Very Unhealthy+

Models compared:
  Baseline A  Persistence        tomorrow's category = today's category
  Baseline B  Seasonal average   category of the district+month average
  Model 1     Logistic Regression (multinomial; needs feature scaling)
  Model 2     Decision Tree       (hyper-parameter: max_depth)
  Model 3     k-Nearest Neighbours(hyper-parameter: k; needs feature scaling)
  Extra       Linear Regression -> category
              (predict the PM2.5 number, then look up its category; this
               tests whether a dedicated classifier is even needed)

Same honest procedure as script 04: tune on validation, re-train on
train + validation, evaluate once on test.

Main metric: macro-F1 (the plain average of the five per-class F1 scores),
because accuracy hides failures on the rare classes (see explanation.md).

Outputs:
  outputs/tables/classification_validation_tuning.csv
  outputs/tables/classification_test_results.csv
  outputs/tables/classification_test_per_class_f1.csv
  outputs/figures/05a_classification_tree_depth.png
  outputs/figures/05b_classification_knn_k.png
  outputs/figures/05c_confusion_matrices.png
  outputs/figures/05d_per_class_f1.png

Run from the project folder with:   python code/05_classification.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import (ALL_FEATURES, AQI_LABELS, AQI_SHORT_LABELS, FIGURES_DIR,
                    MODEL_COLORS, RANDOM_STATE, TABLES_DIR,
                    add_seasonal_average_baseline, add_targets,
                    load_daily_data, pm25_to_category, set_plot_style,
                    split_by_time)

set_plot_style()

TREE_DEPTHS = [2, 4, 6, 8, 10, 12, 15, 20, 25]
KNN_KS = [1, 3, 5, 10, 25, 50, 100, 200]
CLASSES = [0, 1, 2, 3, 4]


def classification_scores(y_true, y_pred):
    """Accuracy and macro-F1 (see explanation.md for both)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        # labels=CLASSES makes sure all five classes are counted, even if a
        # model never predicts one of them (that class then gets F1 = 0).
        # zero_division=0 silences a warning in exactly that situation.
        "macro_F1": f1_score(y_true, y_pred, average="macro",
                             labels=CLASSES, zero_division=0),
    }


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
daily = load_daily_data()
data = add_targets(daily, horizon=1)
train, val, test = split_by_time(data)
train, val = add_seasonal_average_baseline(train, val)

X_train, y_train = train[ALL_FEATURES], train["target_category"]
X_val, y_val = val[ALL_FEATURES], val["target_category"]

print("Class counts in the training rows:")
print(y_train.value_counts().sort_index().rename(
    index=dict(enumerate(AQI_SHORT_LABELS))).to_string())

# ---------------------------------------------------------------------------
# 2. Validation phase
# ---------------------------------------------------------------------------
print("\n=== Validation year ===")
print("Persistence      :", {k: round(v, 3) for k, v in
                             classification_scores(y_val, val["persistence_category"]).items()})
print("Seasonal average :", {k: round(v, 3) for k, v in
                             classification_scores(y_val, val["seasonal_category"]).items()})

# Logistic regression: we keep scikit-learn's default regularisation (C=1.0).
# With ~38,000 rows and only 18 features, regularisation barely matters here.
# max_iter is raised so the optimiser has enough steps to converge.
logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
logistic.fit(X_train, y_train)
print("Logistic Regression:", {k: round(v, 3) for k, v in
                               classification_scores(y_val, logistic.predict(X_val)).items()})

tuning_rows = []

print("\nTuning Decision Tree max_depth (scored by macro-F1, higher is better)...")
for depth in TREE_DEPTHS:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
    tree.fit(X_train, y_train)
    train_f1 = classification_scores(y_train, tree.predict(X_train))["macro_F1"]
    val_f1 = classification_scores(y_val, tree.predict(X_val))["macro_F1"]
    tuning_rows.append({"model": "Decision Tree", "setting": "max_depth",
                        "value": depth, "train_macro_F1": train_f1,
                        "val_macro_F1": val_f1})
    print(f"  depth={depth:2d}  train F1={train_f1:.3f}  validation F1={val_f1:.3f}")

print("\nTuning k-NN k...")
for k in KNN_KS:
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    knn.fit(X_train, y_train)
    train_f1 = classification_scores(y_train, knn.predict(X_train))["macro_F1"]
    val_f1 = classification_scores(y_val, knn.predict(X_val))["macro_F1"]
    tuning_rows.append({"model": "k-Nearest Neighbours", "setting": "k",
                        "value": k, "train_macro_F1": train_f1,
                        "val_macro_F1": val_f1})
    print(f"  k={k:3d}  train F1={train_f1:.3f}  validation F1={val_f1:.3f}")

tuning = pd.DataFrame(tuning_rows)
tuning.round(4).to_csv(TABLES_DIR / "classification_validation_tuning.csv", index=False)

# Highest validation macro-F1 wins (idxmax, because higher is better here).
tree_tuning = tuning[tuning["model"] == "Decision Tree"]
knn_tuning = tuning[tuning["model"] == "k-Nearest Neighbours"]
best_depth = int(tree_tuning.loc[tree_tuning["val_macro_F1"].idxmax(), "value"])
best_k = int(knn_tuning.loc[knn_tuning["val_macro_F1"].idxmax(), "value"])
print(f"\nChosen: max_depth = {best_depth},  k = {best_k}")


def plot_tuning_curve(rows, xlabel, title, filename, best_value, log_x=False):
    """Plot train and validation macro-F1 against a hyper-parameter value."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(rows["value"], rows["train_macro_F1"], marker="o", color="#9a9a9a",
            linewidth=2, label="Training macro-F1")
    ax.plot(rows["value"], rows["val_macro_F1"], marker="o", color="#257de0",
            linewidth=2, label="Validation macro-F1")
    ax.axvline(best_value, color="#f47230", linestyle="--", linewidth=1.2,
               label=f"Chosen: {best_value}")
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Macro-F1 (higher is better)")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.savefig(FIGURES_DIR / filename)
    plt.close(fig)


plot_tuning_curve(tree_tuning, "max_depth (tree size)",
                  "Decision tree classifier: depth vs macro-F1",
                  "05a_classification_tree_depth.png", best_depth)
plot_tuning_curve(knn_tuning, "k (number of neighbours, log scale)",
                  "k-NN classifier: k vs macro-F1",
                  "05b_classification_knn_k.png", best_k, log_x=True)

# ---------------------------------------------------------------------------
# 3. Final phase: re-train on train + validation, evaluate once on test
# ---------------------------------------------------------------------------
train_full = pd.concat([train, val], ignore_index=True)
train_full = train_full.drop(columns=["target_month", "seasonal_pm25",
                                      "seasonal_category"])
train_full, test = add_seasonal_average_baseline(train_full, test)

X_full = train_full[ALL_FEATURES]
X_test, y_test = test[ALL_FEATURES], test["target_category"]

final_models = {
    "Logistic Regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=2000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=best_depth,
                                            random_state=RANDOM_STATE),
    "k-Nearest Neighbours": make_pipeline(StandardScaler(),
                                          KNeighborsClassifier(n_neighbors=best_k)),
}

predictions = pd.DataFrame({
    "actual": y_test,
    "Persistence": test["persistence_category"],
    "Seasonal average": test["seasonal_category"],
})
for name, model in final_models.items():
    model.fit(X_full, train_full["target_category"])
    predictions[name] = model.predict(X_test)

# Extra: regression first, then convert the predicted number to a category.
linear = make_pipeline(StandardScaler(), LinearRegression())
linear.fit(X_full, train_full["target_pm25"])
predictions["Linear Regression -> category"] = pm25_to_category(
    pd.Series(linear.predict(X_test), index=X_test.index))

model_order = ["Persistence", "Seasonal average", "Logistic Regression",
               "Decision Tree", "k-Nearest Neighbours",
               "Linear Regression -> category"]

result_rows, per_class_rows = [], []
for name in model_order:
    result_rows.append({"model": name,
                        **classification_scores(predictions["actual"], predictions[name])})
    # average=None returns one F1 score per class instead of their mean
    f1_each = f1_score(predictions["actual"], predictions[name], average=None,
                       labels=CLASSES, zero_division=0)
    per_class_rows.append({"model": name, **dict(zip(AQI_SHORT_LABELS, f1_each))})

results = pd.DataFrame(result_rows)
per_class = pd.DataFrame(per_class_rows)
results.round(4).to_csv(TABLES_DIR / "classification_test_results.csv", index=False)
per_class.round(4).to_csv(TABLES_DIR / "classification_test_per_class_f1.csv", index=False)

print("\n=== TEST year results (1 day ahead) ===")
print(results.round(3).to_string(index=False))
print("\nPer-class F1 on the test year:")
print(per_class.round(3).to_string(index=False))

# ---------------------------------------------------------------------------
# 4. Figures
# ---------------------------------------------------------------------------
# Fig 05c: confusion matrices, persistence vs the best learned classifier.
learned = results[results["model"].isin(final_models.keys())]
best_name = learned.loc[learned["macro_F1"].idxmax(), "model"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, name in zip(axes, ["Persistence", best_name]):
    # normalize="true": each ROW sums to 1, so a cell shows
    # "of all days that were really class i, what share was predicted as j"
    cm = confusion_matrix(predictions["actual"], predictions[name],
                          labels=CLASSES, normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=AQI_LABELS, yticklabels=AQI_LABELS,
                cbar=False, ax=ax, annot_kws={"size": 9})
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")
    f1 = results.loc[results["model"] == name, "macro_F1"].iloc[0]
    ax.set_title(f"{name}  (macro-F1 = {f1:.3f})")
    ax.tick_params(labelsize=8)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
fig.suptitle("Test year: most mistakes are into the NEIGHBOURING category")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "05c_confusion_matrices.png")
plt.close(fig)

# Fig 05d: per-class F1, grouped bars
plot_models = ["Persistence", "Seasonal average", "Logistic Regression",
               "Decision Tree", "k-Nearest Neighbours"]
fig, ax = plt.subplots(figsize=(9, 4.2))
bar_width = 0.16
x_positions = np.arange(len(AQI_SHORT_LABELS))
for i, name in enumerate(plot_models):
    values = per_class.loc[per_class["model"] == name, AQI_SHORT_LABELS].iloc[0]
    ax.bar(x_positions + (i - 2) * bar_width, values.values, width=bar_width,
           color=MODEL_COLORS[name], label=name)
ax.set_xticks(x_positions)
ax.set_xticklabels(AQI_SHORT_LABELS)
ax.set_ylabel("F1 score on test year")
ax.set_ylim(0, 1.15)          # head-room above the bars for the legend
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_title("Rare classes are the hardest for every model")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
fig.savefig(FIGURES_DIR / "05d_per_class_f1.png")
plt.close(fig)

print("\nSaved tables and figures. Done.")
