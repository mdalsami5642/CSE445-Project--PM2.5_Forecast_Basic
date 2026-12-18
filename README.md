**Course:** CSE445 (Machine Learning), NSU
**Dataset:** *Bangladesh 64-District Hourly Air Quality and Weather Dataset (2023–2026)*, Mendeley Data. It holds hourly CAMS Global air-quality data and ERA5-Land weather data, 2,039,808 rows × 27 columns.


<b>The project in one paragraph</b>

We forecast the daily mean PM2.5 concentration of each Bangladeshi district several days ahead. We do it two ways: as a number (**regression**) and as one of five US-EPA AQI health categories (**classification**). Each task gets the three models from our course: **Linear/Logistic Regression**, **Decision Tree** and **k-Nearest Neighbours**. All of them are compared against two "no-learning" baselines: **persistence** ("the future will look like today") and the **seasonal average** ("this district in this month is usually like this"). We then ask two research questions. First, how does the ranking change when we forecast **1, 3 or 7 days ahead**? Second, how much do the models rely on **knowing today's pollution**?

## 2. Research questions

| # | Question | Where answered |
|---|---|---|
| RQ1 | Can simple ML models beat simple baselines at forecasting tomorrow's PM2.5 (regression) and AQI category (classification)? | `04_regression.py`, `05_classification.py` |
| RQ2 | How does the answer to RQ1 change with the forecast horizon (1, 3, 7 days)? | `06_horizon_and_feature_experiments.py` |
| RQ3 | How much predictive power comes from today's pollution vs weather/season/location? | `06_horizon_and_feature_experiments.py`


**How to run** (from the project folder, in a terminal):

```bash
pip install -r requirements.txt
python code/01_inspect_raw_data.py
python code/02_build_daily_dataset.py
python code/03_explore_daily_data.py
python code/04_regression.py
python code/05_classification.py
python code/06_horizon_and_feature_experiments.py
python code/07_next_steps_gradient_boosting.py      # optional, about 2 min
python code/08_report_extra_figures.py              # figures used only in the report
