"""
Interval evaluation: coverage (Q10-Q90) and safety (actual <= Q90).
Uses conformal calibration by default when artifacts/quantile_calibration.json exists.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.post_corrections import predict_full
from pipeline.config import (
    ARTIFACTS_DIR,
    HORIZONS,
    MEAL_TYPES,
    MODELS_DIR,
    REPORTS_DIR,
    TEST_START,
    TRAIN_END,
    USE_MENU_POPULARITY,
    VAL_START,
)
from pipeline.data import load_raw_data, prepare_xy, split_sets
from pipeline.horizon_inference import prepare_horizon_frame
from pipeline.menu_popularity import load_popularity_table
from pipeline.metrics import interval_metrics


def _safety_verdict(actual_le_q90_pct: float, target: float = 90.0, tol: float = 5.0) -> str:
    diff = actual_le_q90_pct - target
    if abs(diff) <= tol:
        return f"On target (~{target:.0f}% actual <= Q90)"
    if diff < -tol:
        return f"Under-safe: only {actual_le_q90_pct:.1f}% <= Q90 (target {target:.0f}%)"
    return f"Conservative: {actual_le_q90_pct:.1f}% <= Q90 (target {target:.0f}%)"


def _coverage_verdict(coverage_pct: float, target: float = 80.0, tol: float = 5.0) -> str:
    diff = coverage_pct - target
    if abs(diff) <= tol:
        return f"On target (~{target:.0f}% in [Q10,Q90])"
    if diff < -tol:
        return f"Narrow: {coverage_pct:.1f}% in band (target {target:.0f}%)"
    return f"Wide: {coverage_pct:.1f}% in band (target {target:.0f}%)"


def evaluate_intervals(
    *,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    split: str = "test",
    include_menu_pop: bool = USE_MENU_POPULARITY,
    apply_calibration: bool | None = None,
) -> dict:
    if split not in ("test", "val"):
        raise ValueError("split must be 'test' or 'val'")

    if apply_calibration is None:
        apply_calibration = True

    reports_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw_data()
    _, val_raw, test_raw = split_sets(raw, TRAIN_END, VAL_START, TEST_START)

    if split == "test":
        eval_raw = test_raw
        period_note = TEST_START
    else:
        eval_raw = val_raw
        period_note = VAL_START

    hist_source = raw[raw["date"] < TEST_START]
    cal_label = "calibrated" if apply_calibration else "raw"

    results: dict = {
        "split": split,
        "period_start": period_note,
        "calibrated": apply_calibration,
        "targets": {"coverage_q10_q90_pct": 80.0, "actual_le_q90_pct": 90.0},
        "meals": {},
        "summary": [],
    }

    for meal in MEAL_TYPES:
        results["meals"][meal] = {}
        te_m = eval_raw[eval_raw["meal_type"] == meal].copy()
        pop_path = ARTIFACTS_DIR / f"menu_popularity_{meal}.csv"
        pop_table = load_popularity_table(pop_path) if pop_path.exists() and include_menu_pop else None
        hist_meal = pd.concat([hist_source[hist_source["meal_type"] == meal], te_m])

        coverages = []
        safeties = []
        stockout_rates = []

        for h in HORIZONS:
            frame = prepare_horizon_frame(te_m, hist_meal, pop_table, h, use_menu_pop=include_menu_pop)
            y = frame["y"].astype(float)
            mask = y.notna()
            y_eval = y[mask].to_numpy()
            X, _ = prepare_xy(frame.loc[mask], include_menu_pop=include_menu_pop)

            q10, q50, q90 = predict_full(
                X,
                frame.loc[mask],
                meal,
                h,
                apply_cal=apply_calibration,
                apply_corrections=True,
            )

            metrics = interval_metrics(y_eval, q10, q50, q90)
            row = {
                "horizon": h,
                "n_rows": int(mask.sum()),
                **{k: round(v, 4) for k, v in metrics.items()},
                "coverage_verdict": _coverage_verdict(metrics["coverage_q10_q90_pct"]),
                "safety_verdict": _safety_verdict(metrics["actual_le_q90_pct"]),
            }
            results["meals"][meal][f"h{h}"] = row
            coverages.append(metrics["coverage_q10_q90_pct"])
            safeties.append(metrics["actual_le_q90_pct"])
            stockout_rates.append(metrics["above_q90_pct"])

        results["summary"].append(
            {
                "meal": meal,
                "mean_coverage_q10_q90_pct": round(float(np.mean(coverages)), 2),
                "mean_actual_le_q90_pct": round(float(np.mean(safeties)), 2),
                "mean_above_q90_pct": round(float(np.mean(stockout_rates)), 2),
                "h1_actual_le_q90_pct": results["meals"][meal]["h1"]["actual_le_q90_pct"],
                "h7_actual_le_q90_pct": results["meals"][meal]["h7"]["actual_le_q90_pct"],
            }
        )

    out_path = reports_dir / f"interval_evaluation_{split}_{cal_label}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    _print_report(results, out_path, cal_label)
    return results


def _print_report(results: dict, out_path: Path, cal_label: str) -> None:
    split = results["split"]
    start = results["period_start"]
    print(f"\nInterval evaluation ({split} >= {start}, {cal_label})")
    print("=" * 105)
    print(
        f"{'Meal':<10} {'h':>2} {'Cover%':>7} {'<=Q90%':>7} {'>Q90%':>7} "
        f"{'<Q10%':>7} {'Width':>7} {'Q50 MAE':>8}  Safety"
    )
    print("-" * 105)

    for meal in MEAL_TYPES:
        for h in HORIZONS:
            r = results["meals"][meal][f"h{h}"]
            safety_short = r["safety_verdict"].split(":")[0]
            print(
                f"{meal:<10} {h:>2} {r['coverage_q10_q90_pct']:>7.1f} {r['actual_le_q90_pct']:>7.1f} "
                f"{r['above_q90_pct']:>7.1f} {r['below_q10_pct']:>7.1f} {r['mean_interval_width']:>7.1f} "
                f"{r['q50_mae']:>8.2f}  {safety_short}"
            )
        print()

    print("Targets: ~80% in [Q10,Q90], ~90% actual <= Q90 when staff cook for Q90")
    print("Meal averages (h1-h7):")
    for s in results["summary"]:
        print(
            f"  {s['meal']}: coverage {s['mean_coverage_q10_q90_pct']:.1f}% | "
            f"actual<=Q90 {s['mean_actual_le_q90_pct']:.1f}% | "
            f"would run out (>Q90) {s['mean_above_q90_pct']:.1f}%"
        )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Q10/Q50/Q90 interval metrics")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--raw", action="store_true", help="Skip calibration even if file exists")
    args = parser.parse_args()
    evaluate_intervals(split=args.split, apply_calibration=False if args.raw else None)
