"""7-day forecast for one canteen / meal from an anchor date."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.post_corrections import predict_full
from pipeline.config import HORIZONS, MEAL_TYPES, USE_MENU_POPULARITY
from pipeline.paths import LEGACY_LAYOUT, PipelineLayout
from pipeline.data import load_raw_data, prepare_xy
from pipeline.enrich import enrich_horizon_frame


def forecast_7d(
    canteen_id: str,
    meal_type: str,
    anchor_date: str | pd.Timestamp,
    *,
    history_df: pd.DataFrame | None = None,
    layout: PipelineLayout = LEGACY_LAYOUT,
    apply_calibration: bool = True,
) -> pd.DataFrame:
    """
    Returns one row per horizon with q10, q50, q90 (calibrated if calibration file exists).
    """
    if meal_type not in MEAL_TYPES:
        raise ValueError(f"meal_type must be one of {MEAL_TYPES}")

    raw = history_df if history_df is not None else load_raw_data()
    anchor_date = pd.Timestamp(anchor_date)
    hist = raw[
        (raw["canteen_id"] == canteen_id)
        & (raw["meal_type"] == meal_type)
        & (raw["date"] <= anchor_date)
    ].sort_values("date")
    if hist.empty:
        raise ValueError("No history for this canteen / meal")

    anchor_row = hist.iloc[-1]
    rows = []

    for h in HORIZONS:
        fc_date = anchor_date + pd.Timedelta(days=h)
        fc_row = raw[
            (raw["canteen_id"] == canteen_id)
            & (raw["meal_type"] == meal_type)
            & (raw["date"] == fc_date)
        ]
        if fc_row.empty:
            fc_row = anchor_row
        else:
            fc_row = fc_row.iloc[0]

        from pipeline.config import ANCHOR_COLS, FORECAST_DAY_COLS

        feat = {}
        for c in ANCHOR_COLS:
            feat[c] = anchor_row.get(c, np.nan)
        for c in FORECAST_DAY_COLS:
            feat[f"fc_{c}"] = fc_row.get(c, np.nan)
        feat["horizon"] = h
        feat["dou_code"] = anchor_row.get("dou_code", np.nan)
        feat["meal_type_id"] = anchor_row.get("meal_type_id", np.nan)
        feat["canteen_id"] = canteen_id
        meta = enrich_horizon_frame(pd.DataFrame([feat]))
        meta["canteen_id"] = meta["canteen_id"].astype("category")
        X_full, _ = prepare_xy(meta, include_menu_pop=USE_MENU_POPULARITY, include_derived=True)
        q10, q50, q90 = predict_full(
            X_full,
            meta,
            meal_type,
            h,
            layout=layout,
            apply_cal=apply_calibration,
            apply_corrections=True,
        )

        rows.append(
            {
                "forecast_date": fc_date,
                "horizon": h,
                "q10": float(q10[0]),
                "q50": float(q50[0]),
                "q90": float(q90[0]),
            }
        )

    return pd.DataFrame(rows)
