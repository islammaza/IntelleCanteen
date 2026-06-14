"""
Train IntelliCanteen models:
  - 3 meal types x 7 horizons x 3 quantiles (Q10, Q50, Q90)
  - Menu popularity features + MAE comparison on validation
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from pipeline.config import (
    HORIZONS,
    MEAL_TYPES,
    MENU_ITEM_COLS,
    TEST_START,
    TRAIN_END,
    USE_MENU_POPULARITY,
    VAL_START,
)
from pipeline.paths import LEGACY_LAYOUT, PipelineLayout
from pipeline.metrics import mae, regression_metrics, r2
from pipeline.data import (
    build_horizon_frame,
    feature_columns,
    load_raw_data,
    prepare_xy,
    split_sets,
)
from pipeline.menu_popularity import (
    attach_menu_popularity_features,
    build_popularity_table,
    save_popularity_table,
)
from pipeline.enrich import enrich_horizon_frame
from pipeline.weights import recency_weights


from pipeline.hyperparams import merge_lgb_params


def _quantile_params(alpha: float, meal: str, horizon: int, hyperparams_path) -> dict:
    return merge_lgb_params(meal, horizon, quantile=alpha, hyperparams_path=hyperparams_path)


def train_one(
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    quantile: float,
    categorical_feature: list[str],
    train_weight: np.ndarray | None = None,
    meal: str = "lunch",
    horizon: int = 1,
    hyperparams_path=None,
) -> lgb.Booster:
    params = _quantile_params(quantile, meal, horizon, hyperparams_path)
    rounds = params.pop("n_estimators", 2000)
    early = params.pop("early_stopping_rounds", 100)

    dtrain = lgb.Dataset(
        X_train,
        label=y_train,
        weight=train_weight,
        categorical_feature=categorical_feature,
        free_raw_data=False,
    )
    dval = lgb.Dataset(X_val, label=y_val, categorical_feature=categorical_feature, reference=dtrain, free_raw_data=False)
    return lgb.train(
        params,
        dtrain,
        num_boost_round=rounds,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(early, verbose=False)],
    )


def _menu_rows_for_forecast(
    frame: pd.DataFrame,
    source: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Build rows at forecast date (for popularity scoring)."""
    keys = ["canteen_id", "meal_type"]
    menu_cols = [c for c in MENU_ITEM_COLS if c in source.columns]
    lookup = source[keys + ["date"] + menu_cols].drop_duplicates(subset=keys + ["date"])
    tmp = frame[keys + ["anchor_date"]].copy()
    tmp["_fd"] = tmp["anchor_date"] + pd.Timedelta(days=horizon)
    merged = tmp.merge(
        lookup,
        left_on=keys + ["_fd"],
        right_on=keys + ["date"],
        how="left",
    )
    merged["demand_count"] = 0
    return merged


def run_training(
    *,
    meals: tuple[str, ...] = MEAL_TYPES,
    horizons: tuple[int, ...] = HORIZONS,
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
    use_menu_popularity: bool = USE_MENU_POPULARITY,
    compare_menu_popularity: bool = False,
    max_rows_per_horizon: int | None = None,
    layout: PipelineLayout = LEGACY_LAYOUT,
) -> dict:
    layout.artifacts_dir.mkdir(parents=True, exist_ok=True)
    layout.models_dir.mkdir(parents=True, exist_ok=True)
    layout.reports_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw_data()
    train_raw, val_raw, test_raw = split_sets(raw, TRAIN_END, VAL_START, TEST_START)
    report: dict = {
        "pipeline": layout.name,
        "meals": {},
        "menu_popularity_val_mae_h1_q50": {},
    }

    for meal in meals:
        report["meals"][meal] = {}
        tr_m = train_raw[train_raw["meal_type"] == meal].copy()
        va_m = val_raw[val_raw["meal_type"] == meal].copy()
        te_m = test_raw[test_raw["meal_type"] == meal].copy()
        hist_m = pd.concat([tr_m, va_m, te_m])

        pop_table = None
        if use_menu_popularity:
            pop_table = build_popularity_table(tr_m, meal_type=meal)
            save_popularity_table(pop_table, layout.artifacts_dir / f"menu_popularity_{meal}.csv")

        for h in horizons:
            tr_h = build_horizon_frame(tr_m, h)
            va_h = build_horizon_frame(va_m, h)
            te_h = build_horizon_frame(te_m, h)

            if max_rows_per_horizon:
                tr_h = tr_h.sample(min(len(tr_h), max_rows_per_horizon), random_state=42)
                va_h = va_h.sample(min(len(va_h), max(10_000, max_rows_per_horizon // 5)), random_state=42)

            for label, frame_list, src in [
                ("train", [tr_h], tr_m),
                ("val", [va_h], hist_m),
                ("test", [te_h], hist_m),
            ]:
                frame = frame_list[0]
                if use_menu_popularity and pop_table is not None:
                    menu_part = _menu_rows_for_forecast(frame, src, h)
                    scored = attach_menu_popularity_features(menu_part, pop_table)
                    for col in ["menu_pop_max", "menu_pop_mean", "menu_pop_sum", "menu_pop_n_scored"]:
                        frame[col] = scored[col].values
                frame_list[0] = enrich_horizon_frame(frame)

            cat = ["canteen_id"]
            ref_date = pd.Timestamp(TRAIN_END)
            horizon_report: dict = {"quantiles": {}}

            w_tr = recency_weights(tr_h["anchor_date"], ref_date=ref_date, horizon=h)

            if compare_menu_popularity and h == 1:
                for use_pop, tag in [(False, "without_menu_pop"), (True, "with_menu_pop")]:
                    X_tr, y_tr = prepare_xy(
                        tr_h, include_menu_pop=use_pop, include_derived=True, categorical=cat
                    )
                    X_va, y_va = prepare_xy(
                        va_h, include_menu_pop=use_pop, include_derived=True, categorical=cat
                    )
                    model = train_one(
                        X_tr, y_tr, X_va, y_va,
                        quantile=0.5,
                        categorical_feature=cat,
                        train_weight=w_tr,
                        meal=meal,
                        horizon=h,
                        hyperparams_path=layout.hyperparams_path,
                    )
                    report["menu_popularity_val_mae_h1_q50"][f"{meal}_{tag}"] = mae(
                        y_va, model.predict(X_va)
                    )

            for q in quantiles:
                X_tr, y_tr = prepare_xy(
                    tr_h,
                    include_menu_pop=use_menu_popularity,
                    include_derived=True,
                    categorical=cat,
                )
                X_va, y_va = prepare_xy(
                    va_h, include_menu_pop=use_menu_popularity, include_derived=True, categorical=cat
                )
                X_te, y_te = prepare_xy(
                    te_h, include_menu_pop=use_menu_popularity, include_derived=True, categorical=cat
                )

                model = train_one(
                    X_tr,
                    y_tr,
                    X_va,
                    y_va,
                    quantile=q,
                    categorical_feature=cat,
                    train_weight=w_tr,
                    meal=meal,
                    horizon=h,
                    hyperparams_path=layout.hyperparams_path,
                )
                tag = f"q{int(q * 100)}"
                out = layout.models_dir / meal / f"horizon_{h}" / f"{tag}.txt"
                out.parent.mkdir(parents=True, exist_ok=True)
                model.save_model(str(out))

                pred_va = model.predict(X_va)
                pred_te = model.predict(X_te)
                horizon_report["quantiles"][tag] = {
                    "val_mae": mae(y_va, pred_va),
                    "test_mae": mae(y_te, pred_te),
                    "val_r2": r2(y_va, pred_va),
                    "test_r2": r2(y_te, pred_te),
                    "val_metrics": regression_metrics(y_va, pred_va),
                    "test_metrics": regression_metrics(y_te, pred_te),
                }

            report["meals"][meal][f"h{h}"] = horizon_report
            q50_test = horizon_report["quantiles"]["q50"]["test_mae"]
            print(f"[{meal}] h={h}  Q50 test MAE={q50_test:.2f}")

    report_path = layout.training_report_path
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(layout.feature_columns_path, "w", encoding="utf-8") as f:
        json.dump(feature_columns(use_menu_popularity, include_derived=True), f, indent=2)

    print(f"\nSaved report: {report_path}")
    if report["menu_popularity_val_mae_h1_q50"]:
        print("Menu popularity (val MAE, lunch h=1 Q50 example):")
        for k, v in report["menu_popularity_val_mae_h1_q50"].items():
            print(f"  {k}: {v:.3f}")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train per-meal x 7-horizon quantile models")
    parser.add_argument("--fast", action="store_true", help="Subsample rows for a quick smoke test")
    parser.add_argument("--meal", choices=MEAL_TYPES, default=None, help="Train one meal only")
    args = parser.parse_args()

    meals = (args.meal,) if args.meal else MEAL_TYPES
    run_training(
        meals=meals,
        max_rows_per_horizon=60_000 if args.fast else None,
        compare_menu_popularity=not args.fast,
    )
