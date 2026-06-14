"""
Breakfast hurdle evaluation: open/closed classification + volume on open days.

Metrics on test (or val):
  - F1, precision, recall, accuracy for predicting demand > 0
  - MAE on days where actual > 0 (volume given open)
  - Combined hurdle forecast: P(open) * E[volume|open] approximated via q50 threshold
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, precision_score, recall_score

from pipeline.config import ARTIFACTS_DIR, HORIZONS, REPORTS_DIR, TEST_START, TRAIN_END, VAL_START
from pipeline.data import load_raw_data, prepare_xy, split_sets
from pipeline.horizon_inference import prepare_horizon_frame
from pipeline.menu_popularity import load_popularity_table
from pipeline.post_corrections import predict_full

MEAL = "breakfast"
OPEN_THRESHOLD = 0.5  # q50 above this => predict "open"


def evaluate_breakfast_hurdle(*, split: str = "test") -> dict:
    raw = load_raw_data()
    train_raw, val_raw, test_raw = split_sets(raw, TRAIN_END, VAL_START, TEST_START)
    eval_raw = test_raw if split == "test" else val_raw
    hist = raw[raw["date"] < TEST_START]
    be = eval_raw[eval_raw["meal_type"] == MEAL]
    hist_be = pd.concat([hist[hist["meal_type"] == MEAL], be])
    pop = load_popularity_table(ARTIFACTS_DIR / f"menu_popularity_{MEAL}.csv") if (
        (ARTIFACTS_DIR / f"menu_popularity_{MEAL}.csv").exists()
    ) else None

    from pipeline.config import USE_MENU_POPULARITY

    rows = []
    for h in HORIZONS:
        frame = prepare_horizon_frame(be, hist_be, pop, h, use_menu_pop=USE_MENU_POPULARITY)
        y = frame["y"].astype(float)
        mask = y.notna()
        meta = frame.loc[mask]
        y_true = y[mask].to_numpy()
        actual_open = (y_true > 0).astype(int)

        X, _ = prepare_xy(meta, include_menu_pop=USE_MENU_POPULARITY, include_derived=True)
        _, q50, _ = predict_full(X, meta, MEAL, h)

        pred_open = (q50 >= OPEN_THRESHOLD).astype(int)
        vol_mask = actual_open == 1
        pos_mae = float(mean_absolute_error(y_true[vol_mask], q50[vol_mask])) if vol_mask.any() else None

        rows.append(
            {
                "horizon": h,
                "n": int(mask.sum()),
                "n_actual_open": int(vol_mask.sum()),
                "n_actual_closed": int((~vol_mask).sum()),
                "accuracy_open": round(float(accuracy_score(actual_open, pred_open)), 4),
                "f1_open": round(float(f1_score(actual_open, pred_open, zero_division=0)), 4),
                "precision_open": round(float(precision_score(actual_open, pred_open, zero_division=0)), 4),
                "recall_open": round(float(recall_score(actual_open, pred_open, zero_division=0)), 4),
                "mae_all_days": round(float(mean_absolute_error(y_true, q50)), 4),
                "mae_open_days_only": round(pos_mae, 4) if pos_mae is not None else None,
                "mae_closed_days_only": round(
                    float(mean_absolute_error(y_true[~vol_mask], q50[~vol_mask])), 4
                )
                if (~vol_mask).any()
                else None,
            }
        )

    report = {
        "meal": MEAL,
        "split": split,
        "open_threshold_q50": OPEN_THRESHOLD,
        "horizons": {f"h{r['horizon']}": r for r in rows},
        "mean_f1_open": round(float(np.mean([r["f1_open"] for r in rows])), 4),
        "mean_mae_open_days": round(
            float(np.mean([r["mae_open_days_only"] for r in rows if r["mae_open_days_only"] is not None])), 4
        ),
    }

    out = REPORTS_DIR / f"breakfast_hurdle_{split}.json"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nBreakfast hurdle evaluation ({split})")
    print(f"{'h':>2} {'F1':>6} {'Prec':>6} {'Rec':>6} {'MAE all':>8} {'MAE open':>8} {'MAE closed':>10}")
    for r in rows:
        mc = r["mae_closed_days_only"]
        print(
            f"{r['horizon']:>2} {r['f1_open']:>6.3f} {r['precision_open']:>6.3f} {r['recall_open']:>6.3f} "
            f"{r['mae_all_days']:>8.2f} {r['mae_open_days_only']:>8.2f} {mc if mc is not None else 0:>10.2f}"
        )
    print(f"\nMean F1 (open)={report['mean_f1_open']:.3f}  Mean MAE (open days)={report['mean_mae_open_days']:.2f}")
    print(f"Saved: {out}")
    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("test", "val"), default="test")
    evaluate_breakfast_hurdle(split=args.split)
