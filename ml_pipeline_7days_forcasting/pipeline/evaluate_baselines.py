"""
Compare ML Q50 vs baselines (lag_7d, rolling_mean_7d) on identical test horizon rows.
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pipeline.config import (
    ARTIFACTS_DIR,
    HORIZONS,
    MEAL_TYPES,
    MODELS_DIR,
    REPORTS_DIR,
    TEST_START,
    TRAIN_END,
    VAL_START,
)
from pipeline.data import build_horizon_frame, load_raw_data, prepare_xy, split_sets
from pipeline.metrics import mae
from pipeline.train import _menu_rows_for_forecast
from pipeline.menu_popularity import attach_menu_popularity_features, load_popularity_table

BASELINES = ("lag_7d", "rolling_mean_7d")


def _verdict(ml_mae: float, best_baseline_mae: float, *, threshold: float = 5.0) -> str:
    delta = ml_mae - best_baseline_mae
    if delta < -threshold:
        return f"ML improves by {abs(delta):.2f} meals vs best baseline"
    if delta > threshold:
        return f"ML trails best baseline by {delta:.2f} meals — review features/leakage"
    return f"ML within {abs(delta):.2f} meals of best baseline (tie band ±{threshold:.0f})"


def _load_ml_q50_mae_from_report(report_path: Path) -> dict[str, dict[str, float]] | None:
    if not report_path.exists():
        return None
    with open(report_path, encoding="utf-8") as f:
        data = json.load(f)
    out: dict[str, dict[str, float]] = {}
    for meal in MEAL_TYPES:
        out[meal] = {}
        for h in HORIZONS:
            key = f"h{h}"
            out[meal][key] = data["meals"][meal][key]["quantiles"]["q50"]["test_mae"]
    return out


def evaluate_baselines(
    *,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    use_saved_report_for_ml: bool = False,
    include_menu_pop: bool = True,
) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "training_report.json"
    cached_ml = _load_ml_q50_mae_from_report(report_path) if use_saved_report_for_ml else None

    raw = load_raw_data()
    _, _, test_raw = split_sets(raw, TRAIN_END, VAL_START, TEST_START)
    hist = raw[raw["date"] < TEST_START]

    results: dict = {"test_start": TEST_START, "baselines": list(BASELINES), "meals": {}, "summary": []}

    for meal in MEAL_TYPES:
        results["meals"][meal] = {}
        te_m = test_raw[test_raw["meal_type"] == meal].copy()
        pop_table = load_popularity_table(ARTIFACTS_DIR / f"menu_popularity_{meal}.csv")

        for h in HORIZONS:
            frame = build_horizon_frame(te_m, h)
            menu_part = _menu_rows_for_forecast(frame, pd.concat([hist, te_m]), h)
            scored = attach_menu_popularity_features(menu_part, pop_table)
            for col in ["menu_pop_max", "menu_pop_mean", "menu_pop_sum", "menu_pop_n_scored"]:
                frame[col] = scored[col].values

            y = frame["y"].astype(float)
            mask = y.notna()
            for col in BASELINES:
                mask &= frame[col].notna()

            y_eval = y[mask]
            n_rows = int(mask.sum())
            n_dropped = int(len(frame) - n_rows)

            baseline_maes = {}
            for col in BASELINES:
                baseline_maes[col] = mae(y_eval, frame.loc[mask, col])

            best_name = min(baseline_maes, key=baseline_maes.get)
            best_mae = baseline_maes[best_name]

            if cached_ml is not None:
                ml_mae_val = cached_ml[meal][f"h{h}"]
            else:
                model_path = models_dir / meal / f"horizon_{h}" / "q50.txt"
                if not model_path.exists():
                    raise FileNotFoundError(f"Missing model: {model_path}")
                booster = lgb.Booster(model_file=str(model_path))
                X, _ = prepare_xy(frame.loc[mask], include_menu_pop=include_menu_pop)
                ml_pred = booster.predict(X)
                ml_mae_val = mae(y_eval, ml_pred)

            delta = ml_mae_val - best_mae
            row = {
                "horizon": h,
                "n_rows": n_rows,
                "n_rows_dropped_missing_baseline": n_dropped,
                "ml_q50_mae": round(ml_mae_val, 4),
                "lag_7d_mae": round(baseline_maes["lag_7d"], 4),
                "rolling_mean_7d_mae": round(baseline_maes["rolling_mean_7d"], 4),
                "best_baseline": best_name,
                "best_baseline_mae": round(best_mae, 4),
                "ml_minus_best_baseline": round(delta, 4),
                "ml_improvement_vs_best": round(best_mae - ml_mae_val, 4),
                "verdict": _verdict(ml_mae_val, best_mae),
            }
            results["meals"][meal][f"h{h}"] = row

        # meal-level summary at h=1 and mean over horizons
        h1 = results["meals"][meal]["h1"]
        horizons_ml = [results["meals"][meal][f"h{hi}"]["ml_q50_mae"] for hi in HORIZONS]
        horizons_best = [results["meals"][meal][f"h{hi}"]["best_baseline_mae"] for hi in HORIZONS]
        meal_summary = {
            "meal": meal,
            "h1_ml_mae": h1["ml_q50_mae"],
            "h1_best_baseline": h1["best_baseline"],
            "h1_best_baseline_mae": h1["best_baseline_mae"],
            "h1_ml_improvement": h1["ml_improvement_vs_best"],
            "h1_verdict": h1["verdict"],
            "mean_ml_mae_h1_h7": round(float(np.mean(horizons_ml)), 4),
            "mean_best_baseline_mae_h1_h7": round(float(np.mean(horizons_best)), 4),
            "mean_ml_improvement_h1_h7": round(float(np.mean(horizons_best)) - float(np.mean(horizons_ml)), 4),
        }
        results["summary"].append(meal_summary)

    out_path = reports_dir / "baseline_comparison.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    _print_report(results, out_path)
    return results


def _print_report(results: dict, out_path: Path) -> None:
    print(f"\nBaseline comparison (test >= {results['test_start']}, same rows as ML)")
    print("=" * 88)
    print(f"{'Meal':<10} {'h':>2} {'ML Q50':>8} {'lag_7d':>8} {'roll7d':>8} {'Best':>8} {'ML gain':>8}  Verdict")
    print("-" * 88)

    for meal in MEAL_TYPES:
        for h in HORIZONS:
            r = results["meals"][meal][f"h{h}"]
            gain = r["ml_improvement_vs_best"]
            gain_s = f"{gain:+.2f}" if gain != 0 else " 0.00"
            print(
                f"{meal:<10} {h:>2} {r['ml_q50_mae']:>8.2f} {r['lag_7d_mae']:>8.2f} "
                f"{r['rolling_mean_7d_mae']:>8.2f} {r['best_baseline_mae']:>8.2f} {gain_s:>8}  "
                f"{r['verdict']}"
            )
        print()

    print("Meal summaries (h=1 and average h1-h7):")
    for s in results["summary"]:
        print(
            f"  {s['meal']}: h1 ML {s['h1_ml_mae']:.2f} vs {s['h1_best_baseline']} {s['h1_best_baseline_mae']:.2f} "
            f"-> {s['h1_verdict']}"
        )
        print(
            f"         mean h1-h7 ML {s['mean_ml_mae_h1_h7']:.2f} vs baselines {s['mean_best_baseline_mae_h1_h7']:.2f} "
            f"(avg gain {s['mean_ml_improvement_h1_h7']:+.2f} meals)"
        )

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ML Q50 vs lag_7d / rolling_mean_7d on test rows")
    parser.add_argument(
        "--use-report-ml",
        action="store_true",
        help="Use test MAE from training_report.json instead of re-running Q50 models",
    )
    args = parser.parse_args()
    evaluate_baselines(use_saved_report_for_ml=args.use_report_ml)
