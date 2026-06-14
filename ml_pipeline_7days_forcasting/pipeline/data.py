from __future__ import annotations

import pandas as pd

from pipeline.config import ANCHOR_COLS, DATA_PATH, DERIVED_FORECAST_COLS, FORECAST_DAY_COLS, HORIZONS


def load_raw_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["canteen_id", "meal_type", "date"]).reset_index(drop=True)
    return df


def split_sets(df: pd.DataFrame, train_end: str, val_start: str, test_start: str):
    train = df[df["date"] <= train_end].copy()
    val = df[(df["date"] >= val_start) & (df["date"] < test_start)].copy()
    test = df[df["date"] >= test_start].copy()
    return train, val, test


def build_horizon_frame(
    df: pd.DataFrame,
    horizon: int,
    *,
    forecast_day_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
  One row per (canteen, meal, anchor_date):
    - anchor lags / ids from date t
    - calendar, weather, menu counts from forecast day t+h
    - target y = demand at t+h
    """
    forecast_day_cols = forecast_day_cols or FORECAST_DAY_COLS
    keys = ["canteen_id", "meal_type"]
    base = df.copy()
    base["anchor_date"] = base["date"]

    base["y"] = base.groupby(keys, observed=True)["demand_count"].shift(-horizon)
    base["_forecast_date"] = base["date"] + pd.Timedelta(days=horizon)

    fut_cols = [c for c in forecast_day_cols if c in df.columns]
    fut = df[keys + ["date"] + fut_cols].copy()
    rename = {c: f"fc_{c}" for c in fut_cols}
    fut = fut.rename(columns={"date": "forecast_date", **rename})

    merged = base.merge(
        fut,
        left_on=keys + ["_forecast_date"],
        right_on=keys + ["forecast_date"],
        how="inner",
    )
    merged = merged.drop(columns=["_forecast_date", "forecast_date"], errors="ignore")
    merged["horizon"] = horizon
    merged = merged.dropna(subset=["y"])
    return merged


def feature_columns(include_menu_pop: bool, *, include_derived: bool = False) -> list[str]:
    anchor = [c for c in ANCHOR_COLS]
    forecast = [f"fc_{c}" for c in FORECAST_DAY_COLS]
    if include_derived:
        forecast += [c for c in DERIVED_FORECAST_COLS]
    extra = ["horizon", "dou_code", "meal_type_id", "canteen_id"]
    if include_menu_pop:
        extra += ["menu_pop_max", "menu_pop_mean", "menu_pop_sum", "menu_pop_n_scored"]
    return anchor + forecast + extra


def prepare_xy(
    df: pd.DataFrame,
    *,
    include_menu_pop: bool,
    include_derived: bool = False,
    feature_names: list[str] | None = None,
    categorical: list[str] | None = None,
):
    categorical = categorical or ["canteen_id"]
    cols = feature_names or feature_columns(include_menu_pop, include_derived=include_derived)
    cols = [c for c in cols if c in df.columns]
    X = df[cols].copy()
    for cat in categorical:
        if cat in X.columns:
            X[cat] = X[cat].astype("category")
    y = df["y"].astype(float) if "y" in df.columns else None
    return X, y
