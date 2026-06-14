"""Load tuned LightGBM params per meal / horizon."""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.config import ARTIFACTS_DIR, LGB_PARAMS

HYPERPARAMS_PATH = ARTIFACTS_DIR / "hyperparams.json"

# Keys allowed to override from tuning (not objective/metric/alpha)
TUNABLE_KEYS = {
    "num_leaves",
    "learning_rate",
    "min_child_samples",
    "feature_fraction",
    "bagging_fraction",
    "bagging_freq",
    "reg_alpha",
    "reg_lambda",
    "max_depth",
    "min_split_gain",
}


def load_hyperparams(path: Path = HYPERPARAMS_PATH) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_hyperparams(payload: dict, path: Path = HYPERPARAMS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def get_params_for_horizon(meal: str, horizon: int, store: dict | None = None) -> dict:
    """Return LightGBM param overrides for (meal, horizon). h7 uses h7 block if present."""
    store = store if store is not None else load_hyperparams()
    if not store or meal not in store:
        return {}

    meal_block = store[meal]
    if horizon == 7 and "h7" in meal_block:
        block = meal_block["h7"]
    else:
        block = meal_block.get("default", meal_block.get("h1"))

    if not block:
        return {}

    params = block.get("params", {})
    return {k: v for k, v in params.items() if k in TUNABLE_KEYS}


def merge_lgb_params(
    meal: str,
    horizon: int,
    *,
    quantile: float | None = None,
    hyperparams_path: Path | None = None,
) -> dict:
    """Base config + tuned overrides + optional quantile objective."""
    store = load_hyperparams(hyperparams_path or HYPERPARAMS_PATH)
    p = {**LGB_PARAMS}
    p.update(get_params_for_horizon(meal, horizon, store=store))
    if quantile is not None:
        p["objective"] = "quantile"
        p["alpha"] = quantile
        p["metric"] = "quantile"
    return p
