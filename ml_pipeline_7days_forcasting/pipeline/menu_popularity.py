"""Historical popularity scores per canonical menu item (Arabic name)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.config import MENU_ITEM_COLS


def canonical_item(name: str) -> str:
    return " ".join(str(name).strip().split())


def split_menu_items(cell) -> list[str]:
    if pd.isna(cell):
        return []
    return [canonical_item(p) for p in str(cell).split("|") if p.strip()]


def row_menu_items(row: pd.Series) -> list[str]:
    items: list[str] = []
    for col in MENU_ITEM_COLS:
        items.extend(split_menu_items(row.get(col)))
    # preserve order, drop duplicates
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


def build_popularity_table(
    df: pd.DataFrame,
    *,
    meal_type: str | None = None,
    min_count: int = 5,
) -> pd.DataFrame:
    """
    Fit on training rows only.

    Scores per (meal_type, item):
      - appearance_count: how often the item appears on menus
      - demand_score: mean demand_count on days when the item is served
      - popularity: log1p(count) * (demand_score / global_mean_demand)
    """
    work = df
    if meal_type is not None:
        work = work[work["meal_type"] == meal_type]

    global_mean = work["demand_count"].mean()
    if global_mean <= 0:
        global_mean = 1.0

    counts: dict[str, int] = defaultdict(int)
    demand_sum: dict[str, float] = defaultdict(float)

    for _, row in work.iterrows():
        demand = float(row["demand_count"])
        for item in row_menu_items(row):
            counts[item] += 1
            demand_sum[item] += demand

    rows = []
    for item, cnt in counts.items():
        if cnt < min_count:
            continue
        demand_score = demand_sum[item] / cnt
        popularity = np.log1p(cnt) * (demand_score / global_mean)
        rows.append(
            {
                "item": item,
                "appearance_count": cnt,
                "demand_score": demand_score,
                "popularity": float(popularity),
            }
        )

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values("popularity", ascending=False).reset_index(drop=True)


def attach_menu_popularity_features(
    df: pd.DataFrame,
    popularity: pd.DataFrame,
) -> pd.DataFrame:
    """Add menu_pop_max, menu_pop_mean, menu_pop_sum from item-level scores."""
    if popularity.empty:
        out = df.copy()
        out["menu_pop_max"] = 0.0
        out["menu_pop_mean"] = 0.0
        out["menu_pop_sum"] = 0.0
        out["menu_pop_n_scored"] = 0
        return out

    score_map = popularity.set_index("item")["popularity"].to_dict()
    max_vals = []
    mean_vals = []
    sum_vals = []
    n_scored = []

    for _, row in df.iterrows():
        items = row_menu_items(row)
        scores = [score_map[it] for it in items if it in score_map]
        if not scores:
            max_vals.append(0.0)
            mean_vals.append(0.0)
            sum_vals.append(0.0)
            n_scored.append(0)
        else:
            max_vals.append(float(np.max(scores)))
            mean_vals.append(float(np.mean(scores)))
            sum_vals.append(float(np.sum(scores)))
            n_scored.append(len(scores))

    out = df.copy()
    out["menu_pop_max"] = max_vals
    out["menu_pop_mean"] = mean_vals
    out["menu_pop_sum"] = sum_vals
    out["menu_pop_n_scored"] = n_scored
    return out


def save_popularity_table(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8-sig")


def load_popularity_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")
