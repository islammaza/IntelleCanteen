"""Shared helpers: horizon frames and quantile model loading."""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import pandas as pd

from pipeline.config import MODELS_DIR, QUANTILES
from pipeline.config import USE_MENU_POPULARITY
from pipeline.data import build_horizon_frame
from pipeline.enrich import enrich_horizon_frame
from pipeline.menu_popularity import attach_menu_popularity_features
from pipeline.train import _menu_rows_for_forecast

QUANTILE_TAGS = {0.1: "q10", 0.5: "q50", 0.9: "q90"}


def prepare_horizon_frame(
    te_m: pd.DataFrame,
    hist_source: pd.DataFrame,
    pop_table: pd.DataFrame | None,
    horizon: int,
    *,
    use_menu_pop: bool | None = None,
) -> pd.DataFrame:
    use_menu_pop = USE_MENU_POPULARITY if use_menu_pop is None else use_menu_pop
    frame = build_horizon_frame(te_m, horizon)
    if use_menu_pop and pop_table is not None:
        menu_part = _menu_rows_for_forecast(frame, hist_source, horizon)
        scored = attach_menu_popularity_features(menu_part, pop_table)
        for col in ["menu_pop_max", "menu_pop_mean", "menu_pop_sum", "menu_pop_n_scored"]:
            frame[col] = scored[col].values
    return enrich_horizon_frame(frame)


def load_quantile_models(meal: str, horizon: int, models_dir: Path = MODELS_DIR) -> dict[str, lgb.Booster]:
    boosters = {}
    for q in QUANTILES:
        tag = QUANTILE_TAGS[q]
        path = models_dir / meal / f"horizon_{horizon}" / f"{tag}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Missing model: {path}")
        boosters[tag] = lgb.Booster(model_file=str(path))
    return boosters
