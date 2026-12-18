"""
07_next_steps_gradient_boosting.py   (OPTIONAL, beyond the course models)
========================================================================
A quick look at "what would a more advanced setup gain?" It is NOT part of
the main results; it supports the "next steps" section of
simplified_explanations.md.

Three ideas are tested, each on the same test year as before:

  Idea 1  Give every model one extra feature: the seasonal average itself
          (the district + month average from the training rows).
  Idea 2  Use a stronger model: gradient-boosted trees
          (scikit-learn's HistGradientBoostingRegressor), tuned on the
          validation year. Two versions:
            - predict the PM2.5 level directly
            - predict the ANOMALY (target minus seasonal average), then add
              the seasonal average back
  Idea 3  Give the models the WEATHER OF THE DAY BEING PREDICTED.
          In real life this would come from a weather forecast. Here we use
          the actual weather, so this is an UPPER BOUND (a perfect weather
          forecast). Real forecasts are less accurate, so real gains would
          be smaller.

Output: outputs/tables/next_steps_results.csv
Run from the project folder with:  python code/07_next_steps_gradient_boosting.py
(takes about 2 minutes)
"""

import itertools

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (ALL_FEATURES, HORIZONS, RANDOM_STATE, TABLES_DIR,
                    WEATHER_FEATURES, add_seasonal_average_baseline,
                    add_targets, load_daily_data, split_by_time)

# Today's features + the seasonal average as one extra feature (Idea 1)
FEATURES = ALL_FEATURES + ["seasonal_pm25"]
# ... + the weather of the target day (Idea 3)
FUTURE_WEATHER = ["future_" + w for w in WEATHER_FEATURES]

# Small grid of gradient-boosting settings (Idea 2).
#   learning_rate    : how big a correction each new tree may make
#   max_leaf_nodes   : how complex each small tree may be
#   min_samples_leaf : how many days a leaf must contain (bigger = smoother)
#   max_iter         : how many trees are added in total
GBT_GRID = [
    dict(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=min_leaf,
         max_iter=n_trees, early_stopping=False, random_state=RANDOM_STATE)
    for lr, leaves, min_leaf, n_trees in itertools.product(
        [0.03, 0.1], [7, 31], [100, 500], [100, 300])
]
# A fixed, conservative setting for Idea 3 (similar to what tuning chose)
GBT_FIXED = dict(learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=500,
                 max_iter=300, early_stopping=False, random_state=RANDOM_STATE)


def linear_model():
    return make_pipeline(StandardScaler(), LinearRegression())


def fit_predict_gbt(params, train_df, test_df, features, predict_anomaly):
    """Fit gradient boosting and return predictions of the PM2.5 level."""
    y = train_df["target_pm25"]
    if predict_anomaly:
        # learn only "how far from normal" the target day will be
        y = y - train_df["seasonal_pm25"]
    model = HistGradientBoostingRegressor(**params).fit(train_df[features], y)
    prediction = model.predict(test_df[features])
    if predict_anomaly:
        prediction = prediction + test_df["seasonal_pm25"]   # add "normal" back
    return prediction


daily = load_daily_data()

# Table of the target day's weather, renamed future_*, joined on target date
future_weather = daily[["district", "date"] + WEATHER_FEATURES].rename(
    columns={"date": "target_date",
             **{w: "future_" + w for w in WEATHER_FEATURES}})

rows = []
for horizon in HORIZONS:
    data = add_targets(daily, horizon=horizon)
    data = data.merge(future_weather, on=["district", "target_date"], how="left")
    train, val, test = split_by_time(data)

    # --- tuning phase: seasonal feature from TRAIN rows only
    train_t, val_t = add_seasonal_average_baseline(train, val)

    # --- final phase: seasonal feature from TRAIN + VALIDATION rows
    full = pd.concat([train, val], ignore_index=True)
    full, test_f = add_seasonal_average_baseline(full, test)
    y_test = test_f["target_pm25"]

    def record(name, prediction):
        rows.append({"horizon": horizon, "model": name,
                     "MAE": mean_absolute_error(y_test, prediction)})

    # Idea 1: linear regression with the seasonal feature
    lin = linear_model().fit(full[FEATURES], full["target_pm25"])
    record("Linear Regression + seasonal feature", lin.predict(test_f[FEATURES]))

    # Idea 2: tuned gradient boosting (choose settings on validation)
    for predict_anomaly, name in [(False, "Gradient Boosting (level)"),
                                  (True, "Gradient Boosting (anomaly)")]:
        best_params, best_mae = None, None
        for params in GBT_GRID:
            pred = fit_predict_gbt(params, train_t, val_t, FEATURES, predict_anomaly)
            mae = mean_absolute_error(val_t["target_pm25"], pred)
            if best_mae is None or mae < best_mae:
                best_params, best_mae = params, mae
        record(name, fit_predict_gbt(best_params, full, test_f, FEATURES,
                                     predict_anomaly))

    # Idea 3: + weather of the target day (upper bound, "perfect forecast")
    lin = linear_model().fit(full[FEATURES + FUTURE_WEATHER], full["target_pm25"])
    record("Linear Regression + target-day weather",
           lin.predict(test_f[FEATURES + FUTURE_WEATHER]))
    record("Gradient Boosting + target-day weather",
           fit_predict_gbt(GBT_FIXED, full, test_f, FEATURES + FUTURE_WEATHER,
                           predict_anomaly=False))
    print(f"horizon {horizon} done")

results = pd.DataFrame(rows)
results.round(3).to_csv(TABLES_DIR / "next_steps_results.csv", index=False)
print("\nTest-year MAE (ug/m3, lower is better):")
print(results.pivot(index="model", columns="horizon", values="MAE").round(2).to_string())
