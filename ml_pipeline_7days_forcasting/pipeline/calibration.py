"""
Conformal-style calibration for Q10/Q90 on validation, applied at inference.
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pipeline.config import (
    CALIB_Q10_LEVEL,
    CALIB_Q90_LEVEL_BY_MEAL,
    HORIZONS,
    MEAL_TYPES,
    TEST_START,
    TRAIN_END,
    USE_MENU_POPULARITY,
    VAL_START,
)
from pipeline.paths import LEGACY_LAYOUT, PipelineLayout
from pipeline.data import load_raw_data, prepare_xy, split_sets
from pipeline.horizon_inference import load_quantile_models, prepare_horizon_frame
from pipeline.menu_popularity import load_popularity_table
from pipeline.metrics import apply_calibration, enforce_quantile_order, interval_metrics

def _conformal_shift(scores: np.ndarray, level: float) -> float:
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    if scores.size == 0:
        return 0.0
    n = scores.size
    adj_level = min(1.0, np.ceil((n + 1) * level) / n)
    return float(np.quantile(scores, adj_level))


def load_calibration(path: Path | None = None) -> dict | None:
    path = path or LEGACY_LAYOUT.calibration_path
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_shifts(calibration: dict | None, meal: str, horizon: int) -> dict:
    if not calibration:
        return {"shift_q10": 0.0, "shift_q90": 0.0}
    meal_block = calibration.get("meals", {}).get(meal, {})
    return meal_block.get(f"h{horizon}", meal_block.get("default", {"shift_q10": 0.0, "shift_q90": 0.0}))


def _align_X(X: pd.DataFrame, booster: lgb.Booster) -> pd.DataFrame:
    """Match training feature order; missing columns (e.g. dropped menu_pop) filled with 0."""
    names = booster.feature_name()
    out = pd.DataFrame(index=X.index)
    for c in names:
        out[c] = X[c].values if c in X.columns else 0.0
    return out


def predict_quantiles(
    X: pd.DataFrame,
    meal: str,
    horizon: int,
    *,
    models_dir: Path | None = None,
    calibration: dict | None = None,
    calibration_path: Path | None = None,
    apply_cal: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    models_dir = models_dir or LEGACY_LAYOUT.models_dir
    boosters = load_quantile_models(meal, horizon, models_dir)
    Xp = _align_X(X, boosters["q50"])
    q10 = np.maximum(boosters["q10"].predict(_align_X(X, boosters["q10"])), 0.0)
    q50 = np.maximum(boosters["q50"].predict(Xp), 0.0)
    q90 = np.maximum(boosters["q90"].predict(_align_X(X, boosters["q90"])), 0.0)
    if apply_cal:
        cal = calibration if calibration is not None else load_calibration(calibration_path)
        shifts = get_shifts(cal, meal, horizon)
        q10, q50, q90 = apply_calibration(q10, q50, q90, shifts)
    else:
        q10, q50, q90 = enforce_quantile_order(q10, q50, q90)
    return q10, q50, q90


def fit_calibration(
    *,
    layout: PipelineLayout = LEGACY_LAYOUT,
    include_menu_pop: bool | None = None,
) -> dict:
    include_menu_pop = USE_MENU_POPULARITY if include_menu_pop is None else include_menu_pop
    models_dir = layout.models_dir
    out_path = layout.calibration_path
    raw = load_raw_data()
    _, val_raw, _ = split_sets(raw, TRAIN_END, VAL_START, TEST_START)
    hist_source = raw[raw["date"] < TEST_START]

    payload: dict = {
        "version": 1,
        "pipeline": layout.name,
        "fitted_on": "validation",
        "val_start": VAL_START,
        "test_start": TEST_START,
        "targets": {"coverage_q10_q90_pct": 80.0, "actual_le_q90_pct": 90.0},
        "meals": {},
    }

    print("\nFitting quantile calibration on validation...")
    print(f"{'Meal':<10} {'h':>2} {'n':>6} {'shift_q10':>10} {'shift_q90':>10}  "
          f"{'Cover%':>7} {'<=Q90%':>7} (after cal)")
    print("-" * 75)

    for meal in MEAL_TYPES:
        payload["meals"][meal] = {}
        te_m = val_raw[val_raw["meal_type"] == meal].copy()
        pop_path = layout.artifacts_dir / f"menu_popularity_{meal}.csv"
        pop_table = load_popularity_table(pop_path) if pop_path.exists() else None
        hist_meal = pd.concat([hist_source[hist_source["meal_type"] == meal], te_m])

        for h in HORIZONS:
            frame = prepare_horizon_frame(te_m, hist_meal, pop_table, h)
            y = frame["y"].astype(float)
            mask = y.notna()
            y_eval = y[mask].to_numpy()
            X, _ = prepare_xy(frame.loc[mask], include_menu_pop=include_menu_pop)

            boosters = load_quantile_models(meal, h, models_dir)
            q10_raw = np.maximum(boosters["q10"].predict(X), 0.0)
            q50 = np.maximum(boosters["q50"].predict(X), 0.0)
            q90_raw = np.maximum(boosters["q90"].predict(X), 0.0)

            q10_level = CALIB_Q10_LEVEL
            q90_level = CALIB_Q90_LEVEL_BY_MEAL.get(meal, 0.90)
            shift_q10 = _conformal_shift(y_eval - q10_raw, q10_level)
            shift_q90 = _conformal_shift(y_eval - q90_raw, q90_level)
            shifts = {"shift_q10": shift_q10, "shift_q90": shift_q90, "n_val": int(mask.sum())}

            q10, q50, q90 = apply_calibration(q10_raw, q50, q90_raw, shifts)
            m = interval_metrics(y_eval, q10, q50, q90)

            payload["meals"][meal][f"h{h}"] = {
                **shifts,
                "val_coverage_pct": round(m["coverage_q10_q90_pct"], 2),
                "val_actual_le_q90_pct": round(m["actual_le_q90_pct"], 2),
            }
            print(
                f"{meal:<10} {h:>2} {shifts['n_val']:>6} {shift_q10:>10.2f} {shift_q90:>10.2f}  "
                f"{m['coverage_q10_q90_pct']:>7.1f} {m['actual_le_q90_pct']:>7.1f}"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved calibration: {out_path}")
    return payload
