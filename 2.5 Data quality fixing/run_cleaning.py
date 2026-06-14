"""
Data Quality Fixing - Menu Items
Hybrid deduplication of pipe-separated menu arrays in model_second_stage.csv.
Run this script directly: python run_cleaning.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "Data" / "2-second stage after external data integration" / "model_second_stage.csv"
OUTPUT_PATH = PROJECT_ROOT / "Data" / "2-second stage after external data integration" / "model_second_stage_clean.csv"

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading data...")
t0 = time.time()
df = pd.read_csv(INPUT_PATH, dtype={"dou_code": "string"}, low_memory=False)
print(
    f"Loaded: {df.shape[0]:,} rows x {df.shape[1]} columns  ({time.time() - t0:.1f}s)"
)

item_cols = [c for c in df.columns if c.endswith("_items_ar")]
cat_prefixes = [c.replace("_items_ar", "") for c in item_cols]
print(f"Categories: {cat_prefixes}")

df_clean = df.copy()
initial_rows = len(df_clean)

# ── Step 1: Drop structural mismatches (vectorized) ───────────────────────────
print("\n[Step 1] Checking array length mismatches...")
mismatch_mask = pd.Series(False, index=df_clean.index)

for cat in cat_prefixes:
    i_col = f"{cat}_items_ar"
    q_col = (
        f"{cat}_quantities"
        if f"{cat}_quantities" in df_clean.columns
        else f"{cat}_quantity"
    )
    u_col = (
        f"{cat}_units_ar"
        if f"{cat}_units_ar" in df_clean.columns
        else f"{cat}_units"
        if f"{cat}_units" in df_clean.columns
        else f"{cat}_unit_ar"
    )

    has_items = df_clean[i_col].notna() & ~df_clean[i_col].isin(["nan", ""])
    n_items = df_clean.loc[has_items, i_col].str.count(r"\|") + 1

    if q_col in df_clean.columns:
        has_qtys = df_clean[q_col].notna() & ~df_clean[q_col].isin(["nan", ""])
        n_qtys = df_clean.loc[has_items & has_qtys, q_col].str.count(r"\|") + 1
        mismatch_mask |= (
            has_items
            & has_qtys
            & (n_items != n_qtys).reindex(df_clean.index, fill_value=False)
        )

    if u_col in df_clean.columns:
        has_units = df_clean[u_col].notna() & ~df_clean[u_col].isin(["nan", ""])
        n_units = df_clean.loc[has_items & has_units, u_col].str.count(r"\|") + 1
        mismatch_mask |= (
            has_items
            & has_units
            & (n_items != n_units).reindex(df_clean.index, fill_value=False)
        )

df_clean = df_clean[~mismatch_mask].copy()
print(f"  Dropped rows due to mismatches: {mismatch_mask.sum():,}")

# ── Step 2: Hybrid deduplication (fully vectorized) ──────────────────────────
# Per category:
#   explode pipe arrays → groupby(row, item, unit).sum(qty) → re-pack to pipes
# The re-pack uses numpy boundary markers instead of groupby().agg() or apply()
# so there is zero Python function call per group.

print("\n[Step 2] Deduplicating menu arrays...")
t1 = time.time()

for cat in cat_prefixes:
    i_col = f"{cat}_items_ar"
    q_col = (
        f"{cat}_quantities"
        if f"{cat}_quantities" in df_clean.columns
        else f"{cat}_quantity"
    )
    u_col = (
        f"{cat}_units_ar"
        if f"{cat}_units_ar" in df_clean.columns
        else f"{cat}_units"
        if f"{cat}_units" in df_clean.columns
        else f"{cat}_unit_ar"
    )

    has_data = df_clean[i_col].notna() & ~df_clean[i_col].astype(str).isin(["nan", ""])
    if not has_data.any():
        print(f"  [{cat}] skipped (no data)")
        continue

    # Build sub-table with a clean integer index we can track through explode
    sub = df_clean.loc[has_data, [i_col, q_col, u_col]].copy()
    sub.index.name = "orig_idx"
    sub = sub.reset_index()  # orig_idx is now a plain column

    # Explode all three pipe-arrays in sync
    items_exp = sub[i_col].astype(str).str.split("|").explode()
    qtys_exp = sub[q_col].astype(str).str.split("|").explode()
    units_exp = sub[u_col].astype(str).str.split("|").explode()

    # Build long-format table (items_exp.index maps back to sub row positions)
    long = pd.DataFrame(
        {
            "orig_idx": sub.loc[items_exp.index, "orig_idx"].values,
            "item": items_exp.values,
            "qty": pd.to_numeric(qtys_exp.values, errors="coerce"),
            "unit": units_exp.values,
        }
    )
    long["qty"] = long["qty"].fillna(0.0)

    # Merge duplicate (row, item, unit) → sum quantities
    long_dedup = (
        long.groupby(["orig_idx", "item", "unit"], sort=False)["qty"]
        .sum()
        .reset_index()
    )

    # Format quantity: integer display when whole number (vectorized via numpy)
    long_dedup["qty_str"] = np.where(
        long_dedup["qty"] % 1 == 0,
        long_dedup["qty"].astype(int).astype(str),
        long_dedup["qty"].astype(str),
    )

    # Re-pack to pipe strings using numpy boundary detection (no per-group Python call)
    ld = long_dedup.sort_values("orig_idx").reset_index(drop=True)
    gids = ld["orig_idx"].values
    bounds = np.concatenate(([0], np.where(gids[1:] != gids[:-1])[0] + 1, [len(ld)]))
    uids = gids[bounds[:-1]]

    ia = ld["item"].astype(str).values
    qa = ld["qty_str"].astype(str).values
    ua = ld["unit"].astype(str).values

    item_packed = ["|".join(ia[bounds[i] : bounds[i + 1]]) for i in range(len(uids))]
    qty_packed = ["|".join(qa[bounds[i] : bounds[i + 1]]) for i in range(len(uids))]
    unit_packed = ["|".join(ua[bounds[i] : bounds[i + 1]]) for i in range(len(uids))]

    reagg = pd.DataFrame(
        {
            "orig_idx": uids,
            "item_str": item_packed,
            "qty_str": qty_packed,
            "unit_str": unit_packed,
        }
    ).set_index("orig_idx")

    df_clean.loc[has_data, i_col] = reagg["item_str"].values
    df_clean.loc[has_data, q_col] = reagg["qty_str"].values
    df_clean.loc[has_data, u_col] = reagg["unit_str"].values

    print(f"  [{cat}] done  ({time.time() - t1:.1f}s elapsed)")

# ── Step 3: Recalculate item count columns ────────────────────────────────────
print("\n[Step 3] Recalculating item counts...")


def count_pipe(s):
    s = str(s)
    return len(s.split("|")) if s not in ["nan", ""] else 0


df_clean["n_raw_menu_items"] = sum(
    df_clean[f"{cat}_items_ar"].apply(count_pipe) for cat in cat_prefixes
)

for cat in cat_prefixes:
    n_col = f"n_{cat}_items"
    if n_col in df_clean.columns:
        df_clean[n_col] = df_clean[f"{cat}_items_ar"].apply(count_pipe)

# ── Verification ──────────────────────────────────────────────────────────────
print(
    f"\nDataset shape after cleaning: {df_clean.shape[0]:,} rows (original: {initial_rows:,})"
)

verify = df_clean[(df_clean["dou_code"] == "311") & (df_clean["date"] == "2025-03-01")]
if not verify.empty:
    print("\nWorst offender check (DOU 311, 2025-03-01):")
    cols = [
        "dou_code",
        "meal_type",
        "n_raw_menu_items",
        "main_dish_items_ar",
        "dessert_items_ar",
    ]
    print(verify[cols].to_string(index=False))

still_massive = df_clean[df_clean["n_raw_menu_items"] > 10]
print(f"\nRows still with >10 items after dedup: {len(still_massive):,}")

# ── Save ──────────────────────────────────────────────────────────────────────
print(f"\nSaving to {OUTPUT_PATH} ...")
df_clean.to_csv(OUTPUT_PATH, index=False)
print(f"Done. Final shape: {df_clean.shape[0]:,} rows x {df_clean.shape[1]} columns")
print(f"Total time: {time.time() - t0:.1f}s")
