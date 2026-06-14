"""
Post-model corrections: holidays, wilaya bias, January, horizon-7 (fit on validation).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.config import (
    HORIZONS,
    MEAL_TYPES,
    TEST_START,
    TRAIN_END,
    USE_MENU_POPULARITY,
    VAL_START,
    WILAYA_BIAS_CLIP,
    WILAYA_BIAS_MIN_ABS,
)
from pipeline.paths import LEGACY_LAYOUT, PipelineLayout
from pipeline.data import load_raw_data, prepare_xy, split_sets
from pipeline.calibration import load_calibration, predict_quantiles
from pipeline.horizon_inference import prepare_horizon_frame
from pipeline.menu_popularity import load_popularity_table
from pipeline.metrics import enforce_quantile_order, mae


def load_corrections(path: Path | None = None) -> dict | None:
    path = path or LEGACY_LAYOUT.corrections_path
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _holiday_floor(train_meal: pd.DataFrame, quantile: float = 0.75) -> tuple[float, dict[str, float]]:
    """P75 holiday demand from training (more conservative than median for safety)."""
    hol = train_meal[train_meal["is_holiday"] == 1]
    global_floor = float(hol["demand_count"].quantile(quantile)) if len(hol) else 0.0
    by_w: dict[str, float] = {}
    if len(hol) and "wilaya_num" in hol.columns:
        g = hol.groupby("wilaya_num")["demand_count"].quantile(quantile)
        by_w = {str(int(k)): float(v) for k, v in g.items()}
    return global_floor, by_w


def apply_post_corrections(
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    meta: pd.DataFrame,
    meal: str,
    horizon: int,
    corrections: dict | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not corrections:
        return enforce_quantile_order(q10, q50, q90)

    block = corrections.get("meals", {}).get(meal, {})
    q10 = np.asarray(q10, dtype=float).copy()
    q50 = np.asarray(q50, dtype=float).copy()
    q90 = np.asarray(q90, dtype=float).copy()

    wilaya_bias = block.get("wilaya_bias", {})
    if wilaya_bias and "wilaya_num" in meta.columns:
        for i, w in enumerate(meta["wilaya_num"].values):
            if pd.isna(w):
                continue
            key = str(int(w))
            if key in wilaya_bias:
                b = float(wilaya_bias[key])
                q50[i] += b
                q10[i] += b * 0.5
                q90[i] += b

    if horizon == 7 and block.get("h7_bias"):
        b7 = float(block["h7_bias"])
        q50 += b7
        q10 += b7 * 0.5
        q90 += b7

    if block.get("january_bias") and "fc_is_january" in meta.columns:
        jan = meta["fc_is_january"].to_numpy().astype(bool)
        bj = float(block["january_bias"])
        q50[jan] += bj
        q10[jan] += bj * 0.5
        q90[jan] += bj

    if "fc_is_holiday" in meta.columns:
        hol_mask = meta["fc_is_holiday"].to_numpy().astype(bool)
        if hol_mask.any():
            boost = max(float(block.get("holiday_boost", 0)), 0.0)
            floor_g = float(block.get("holiday_floor_global", 0))
            floors = block.get("holiday_floor_by_wilaya", {})
            for i in np.where(hol_mask)[0]:
                w = meta.iloc[i].get("wilaya_num")
                floor = floors.get(str(int(w)), floor_g) if pd.notna(w) else floor_g
                if floor > 0:
                    q50[i] = max(q50[i] + boost, floor)
                    q90[i] = max(q90[i] + boost, floor * 1.1)
                else:
                    q50[i] += boost
                    q90[i] += boost

    q10 = np.maximum(q10, 0.0)
    q50 = np.maximum(q50, 0.0)
    q90 = np.maximum(q90, 0.0)
    return enforce_quantile_order(q10, q50, q90)


def predict_full(
    X: pd.DataFrame,
    meta: pd.DataFrame,
    meal: str,
    horizon: int,
    *,
    layout: PipelineLayout = LEGACY_LAYOUT,
    apply_cal: bool = True,
    apply_corrections: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q10, q50, q90 = predict_quantiles(
        X,
        meal,
        horizon,
        models_dir=layout.models_dir,
        calibration_path=layout.calibration_path,
        apply_cal=apply_cal,
    )
    if apply_corrections:
        corr = load_corrections(layout.corrections_path)
        q10, q50, q90 = apply_post_corrections(q10, q50, q90, meta, meal, horizon, corr)
    return q10, q50, q90


def fit_corrections(
    *,
    layout: PipelineLayout = LEGACY_LAYOUT,
) -> dict:
    models_dir = layout.models_dir
    out_path = layout.corrections_path
    raw = load_raw_data()
    train_raw, val_raw, _ = split_sets(raw, TRAIN_END, VAL_START, TEST_START)
    hist_source = raw[raw["date"] < TEST_START]
    calibration = load_calibration(layout.calibration_path)

    payload: dict = {
        "version": 1,
        "pipeline": layout.name,
        "fitted_on": "validation",
        "meals": {},
    }

    print("\nFitting post-model corrections on validation...")
    print(f"{'Meal':<10} {'h':>2}  {'MAE before':>11} {'MAE after':>11}")
    print("-" * 45)

    for meal in MEAL_TYPES:
        tr_m = train_raw[train_raw["meal_type"] == meal]
        va_m = val_raw[val_raw["meal_type"] == meal]
        pop_path = layout.artifacts_dir / f"menu_popularity_{meal}.csv"
        pop_table = load_popularity_table(pop_path) if pop_path.exists() and USE_MENU_POPULARITY else None
        hist_meal = pd.concat([hist_source[hist_source["meal_type"] == meal], va_m])
        floor_g, floor_w = _holiday_floor(tr_m)

        hol_residuals: list[float] = []
        hol_y: list[float] = []
        hol_wilaya: list[int] = []
        jan_residuals: list[float] = []
        h7_residuals: list[float] = []
        wilaya_residuals: dict[int, list[float]] = {}

        for h in HORIZONS:
            frame = prepare_horizon_frame(va_m, hist_meal, pop_table, h)
            y = frame["y"].astype(float)
            mask = y.notna()
            meta = frame.loc[mask]
            y_eval = y[mask].to_numpy()
            X, _ = prepare_xy(meta, include_menu_pop=USE_MENU_POPULARITY, include_derived=True)

            q10, q50, q90 = predict_quantiles(
                X, meal, h, models_dir=models_dir, calibration=calibration, apply_cal=True
            )
            if h == 7:
                h7_residuals.extend((y_eval - q50).tolist())
            if "fc_is_january" in meta.columns:
                jm = meta["fc_is_january"].to_numpy().astype(bool)
                if jm.any():
                    jan_residuals.extend((y_eval[jm] - q50[jm]).tolist())
            if "fc_is_holiday" in meta.columns:
                hm = meta["fc_is_holiday"].to_numpy().astype(bool)
                if hm.any():
                    hol_residuals.extend((y_eval[hm] - q50[hm]).tolist())
                    hol_y.extend(y_eval[hm].tolist())
                    if "wilaya_num" in meta.columns:
                        hol_wilaya.extend(meta.loc[hm, "wilaya_num"].astype(int).tolist())
            if "wilaya_num" in meta.columns:
                for w in meta["wilaya_num"].dropna().unique():
                    wm = (meta["wilaya_num"] == w).to_numpy()
                    wilaya_residuals.setdefault(int(w), []).extend((y_eval[wm] - q50[wm]).tolist())

        wilaya_bias = {}
        for w, res in wilaya_residuals.items():
            if len(res) < 80:
                continue
            b = float(np.clip(np.median(res), -WILAYA_BIAS_CLIP, WILAYA_BIAS_CLIP))
            if abs(b) >= WILAYA_BIAS_MIN_ABS:
                wilaya_bias[str(w)] = round(b, 2)

        hol_target_g = float(np.quantile(hol_y, 0.55)) if hol_y else floor_g
        hol_target_w: dict[str, float] = {}
        if hol_y and hol_wilaya:
            hdf = pd.DataFrame({"y": hol_y, "wilaya_num": hol_wilaya})
            for w, g in hdf.groupby("wilaya_num")["y"]:
                if len(g) >= 15:
                    hol_target_w[str(int(w))] = float(np.quantile(g, 0.55))
        merged_targets = {k: round(v, 2) for k, v in floor_w.items()}
        for k, v in hol_target_w.items():
            merged_targets[k] = round(max(merged_targets.get(k, 0), v), 2)
        meal_corr = {
            "holiday_boost": round(float(np.median(hol_residuals)) if hol_residuals else 0.0, 2),
            "holiday_floor_global": round(max(floor_g, hol_target_g), 2),
            "holiday_floor_by_wilaya": merged_targets,
            "h7_bias": round(float(np.median(h7_residuals)) if h7_residuals else 0.0, 2),
            "january_bias": round(float(np.median(jan_residuals)) if jan_residuals else 0.0, 2),
            "wilaya_bias": wilaya_bias,
        }
        payload["meals"][meal] = meal_corr
        corr_wrap = {"meals": {meal: meal_corr}}

        before_list, after_list = [], []
        for h in HORIZONS:
            frame = prepare_horizon_frame(va_m, hist_meal, pop_table, h)
            y = frame["y"].astype(float)
            mask = y.notna()
            meta = frame.loc[mask]
            y_eval = y[mask].to_numpy()
            X, _ = prepare_xy(meta, include_menu_pop=USE_MENU_POPULARITY, include_derived=True)
            q10, q50, q90 = predict_quantiles(
                X, meal, h, models_dir=models_dir, calibration=calibration, apply_cal=True
            )
            before_list.append(mae(y_eval, q50))
            q10, q50, q90 = apply_post_corrections(q10, q50, q90, meta, meal, h, corr_wrap)
            after_list.append(mae(y_eval, q50))
            print(f"{meal:<10} {h:>2}  {before_list[-1]:>11.2f} {after_list[-1]:>11.2f}")

        payload["meals"][meal]["val_mae_before_mean_h"] = round(float(np.mean(before_list)), 3)
        payload["meals"][meal]["val_mae_after_mean_h"] = round(float(np.mean(after_list)), 3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved: {out_path}")
    return payload
