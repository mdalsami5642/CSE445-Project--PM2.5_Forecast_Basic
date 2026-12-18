"""
09_classification_details.py
============================
Detailed classification metrics for the 1-day-ahead task (used in the
short report): per-class PRECISION, RECALL, F1 and support for every
method, plus a confusion matrix with raw counts for the best model.

It re-fits exactly the same final models as script 05 (same features,
same split, same chosen hyper-parameters: tree depth 4, k = 50).

  precision(c) = of the days we PREDICTED as class c, the share that truly were c
  recall(c)    = of the days that truly WERE class c, the share we predicted as c
  F1(c)        = harmonic mean of the two

Outputs:
  outputs/tables/classification_precision_recall_f1.csv
  outputs/tables/confusion_matrix_logistic_counts.csv
  outputs/figures/09a_confusion_matrix_logistic_counts.png
  outputs/figures/09b_precision_recall_by_class.png

Run from the project folder with:   python code/09_classification_details.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import (ALL_FEATURES, AQI_LABELS, AQI_SHORT_LABELS, FIGURES_DIR,
                    MODEL_COLORS, RANDOM_STATE, TABLES_DIR,
                    add_seasonal_average_baseline, add_targets,
                    load_daily_data, set_plot_style, split_by_time)

set_plot_style()
CLASSES = [0, 1, 2, 3, 4]
BEST_DEPTH, BEST_K = 4, 50      # chosen on the validation year by script 05

# ---------------------------------------------------------------------------
# 1. Same data and final training set as script 05
# ---------------------------------------------------------------------------
data = add_targets(load_daily_data(), horizon=1)
train, val, test = split_by_time(data)
train_full = pd.concat([train, val], ignore_index=True)
train_full, test = add_seasonal_average_baseline(train_full, test)
X_full, y_full = train_full[ALL_FEATURES], train_full["target_category"]
X_test, y_test = test[ALL_FEATURES], test["target_category"]

models = {
    "Logistic Regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=2000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=BEST_DEPTH,
                                            random_state=RANDOM_STATE),
    "k-Nearest Neighbours": make_pipeline(StandardScaler(),
                                          KNeighborsClassifier(n_neighbors=BEST_K)),
}
predictions = {"Persistence": test["persistence_category"].values,
               "Seasonal average": test["seasonal_category"].values}
for name, model in models.items():
    model.fit(X_full, y_full)
    predictions[name] = model.predict(X_test)

# ---------------------------------------------------------------------------
# 2. Precision, recall, F1 per class (and macro / weighted averages)
# ---------------------------------------------------------------------------
rows = []
for name, pred in predictions.items():
    p, r, f, support = precision_recall_fscore_support(
        y_test, pred, labels=CLASSES, zero_division=0)
    for c in CLASSES:
        rows.append({"model": name, "class": AQI_SHORT_LABELS[c],
                     "precision": p[c], "recall": r[c], "f1": f[c],
                     "support": support[c]})
    # macro = plain average over classes; weighted = average weighted by support
    for avg in ["macro", "weighted"]:
        p_a, r_a, f_a, _ = precision_recall_fscore_support(
            y_test, pred, labels=CLASSES, average=avg, zero_division=0)
        rows.append({"model": name, "class": f"{avg} avg", "precision": p_a,
                     "recall": r_a, "f1": f_a, "support": len(y_test)})
table = pd.DataFrame(rows)
table.round(4).to_csv(TABLES_DIR / "classification_precision_recall_f1.csv", index=False)
print(table.round(3).to_string(index=False))

# ---------------------------------------------------------------------------
# 3. Confusion matrix (raw counts) for logistic regression
# ---------------------------------------------------------------------------
cm = confusion_matrix(y_test, predictions["Logistic Regression"], labels=CLASSES)
pd.DataFrame(cm, index=[f"true {l}" for l in AQI_SHORT_LABELS],
             columns=[f"pred {l}" for l in AQI_SHORT_LABELS]).to_csv(
    TABLES_DIR / "confusion_matrix_logistic_counts.csv")
print("\nConfusion matrix (rows = true, columns = predicted):\n", cm)

# Annotate each cell with the count and, below it, the share of its row
row_share = cm / cm.sum(axis=1, keepdims=True)
labels = np.array([[f"{cm[i, j]:,}\n({row_share[i, j]:.0%})" for j in CLASSES]
                   for i in CLASSES])
fig, ax = plt.subplots(figsize=(7.2, 5.6))
sns.heatmap(row_share, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1,
            xticklabels=AQI_LABELS, yticklabels=AQI_LABELS, cbar=False,
            annot_kws={"size": 9}, ax=ax)
ax.set_xlabel("Predicted category")
ax.set_ylabel("Actual category")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=8)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
ax.set_title("Logistic regression, 1 day ahead, test year\n"
             "count (share of the actual category)")
fig.savefig(FIGURES_DIR / "09a_confusion_matrix_logistic_counts.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 4. Precision and recall per class: persistence vs logistic regression
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, metric in zip(axes, ["precision", "recall"]):
    x = np.arange(len(CLASSES))
    for i, name in enumerate(["Persistence", "Logistic Regression"]):
        values = table[(table["model"] == name)
                       & (table["class"].isin(AQI_SHORT_LABELS))][metric].values
        ax.bar(x + (i - 0.5) * 0.38, values, width=0.38,
               color=MODEL_COLORS[name], label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(AQI_SHORT_LABELS, fontsize=8)
    ax.set_title(metric.capitalize())
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axes[0].set_ylabel("Score on test year")
axes[0].legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
fig.suptitle("Very Unhealthy+ days: high precision, low recall (the models under-warn)")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "09b_precision_recall_by_class.png")
plt.close(fig)
print("\nSaved tables and figures. Done.")
