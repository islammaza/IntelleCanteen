from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # submission/
_PROJECT_ROOT = ROOT.parent
# Prefer the canonical Data/ stage file, then keep older fallbacks.
_DATA_CANDIDATES = [
    _PROJECT_ROOT / "Data" / "2-second stage after external data integration" / "model_second_stage_clean.csv",
    _PROJECT_ROOT / "model_second_stage_clean.csv",
    ROOT / "data" / "model_second_stage_clean.csv",
]
DATA_PATH = next((p for p in _DATA_CANDIDATES if p.exists()), _DATA_CANDIDATES[0])
ARTIFACTS_DIR = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"

MEAL_TYPES = ("breakfast", "lunch", "dinner")
HORIZONS = tuple(range(1, 8))
QUANTILES = (0.1, 0.5, 0.9)

# Conformal calibration levels on validation (slightly conservative for test shift)
CALIB_Q10_LEVEL = 0.10
CALIB_Q90_LEVEL_BY_MEAL = {
    "breakfast": 0.90,
    "lunch": 0.92,
    "dinner": 0.94,
}

# Temporal split: train / val / test (inclusive ranges on date)
TEST_START = "2026-01-01"
VAL_START = "2025-10-01"
TRAIN_END = "2025-09-30"

# LightGBM defaults (tune on validation)
LGB_PARAMS = {
    "objective": "regression",
    "metric": "mae",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 80,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "n_estimators": 2000,
    "early_stopping_rounds": 100,
}

# Columns known at forecast day (menu + calendar + weather)
FORECAST_DAY_COLS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_max",
    "precipitation_sum",
    "windspeed_10m_max",
    "sunshine_duration",
    "humidity_2m",
    "weather_code",
    "is_clear",
    "is_cloudy",
    "is_rainy",
    "is_snowing",
    "is_thunderstorm",
    "dew_point",
    "heat_index",
    "temp_seasonal_deviation",
    "temp_zone_normalized",
    "humidity_discomfort",
    "weather_severity",
    "temperature_2m_mean_rolling_3d",
    "temperature_2m_mean_rolling_7d",
    "precipitation_sum_rolling_3d",
    "precipitation_sum_rolling_7d",
    "humidity_2m_rolling_3d",
    "humidity_2m_rolling_7d",
    "day_of_week",
    "is_weekend",
    "day_of_year",
    "month",
    "quarter",
    "temp_humidity_interaction",
    "temp_rainy_interaction",
    "humidity_rainy_interaction",
    "temp_weekend_interaction",
    "rainy_summer_indicator",
    "is_holiday",
    "is_religion_holiday",
    "is_national_holiday",
    "is_international_holiday",
    "is_day_off",
    "is_vacation",
    "is_ramadan",
    "is_exam_period",
    "is_midterm_period",
    "is_final_period",
    "is_week_before_ramadan",
    "is_semester_start",
    "academic_pressure_level",
    "has_menu",
    "n_raw_menu_items",
    "n_bread_items",
    "n_protein_items",
    "n_main_dish_items",
    "n_side_dish_items",
    "n_soup_items",
    "n_dessert_items",
    "n_drink_items",
    "n_spread_items",
]

# Added in enrich.py; use in training after retrain (optional for old models)
DERIVED_FORECAST_COLS = ["fc_is_january", "fc_is_february", "fc_is_march"]

# Recency sample weights (training)
RECENCY_HALF_LIFE_DAYS = 120
RECENCY_WEIGHT_MIN = 0.25
HORIZON_RECENCY_BOOST = {6: 1.15, 7: 1.35}  # extra weight on recent rows for long horizons

# Wilaya bias correction: apply only if |bias| >= this (meals)
WILAYA_BIAS_MIN_ABS = 8.0
WILAYA_BIAS_CLIP = 120.0
CORRECTIONS_PATH = ARTIFACTS_DIR / "forecast_corrections.json"

# Menu popularity experiment showed <1% val MAE gain — disabled in production
USE_MENU_POPULARITY = False

# Known at anchor day (history)
ANCHOR_COLS = [
    "lag_1d",
    "lag_7d",
    "lag_14d",
    "lag_28d",
    "lag_30d",
    "rolling_mean_7d",
    "rolling_mean_14d",
    "rolling_mean_30d",
    "rolling_std_7d",
    "rolling_std_30d",
    "rolling_max_7d",
    "rolling_min_7d",
    "dou_code_num",
    "wilaya_num",
]

MENU_ITEM_COLS = [c for c in [
    "bread_items_ar", "protein_items_ar", "main_dish_items_ar",
    "side_dish_items_ar", "soup_items_ar", "dessert_items_ar",
    "drink_items_ar", "spread_items_ar",
]]

