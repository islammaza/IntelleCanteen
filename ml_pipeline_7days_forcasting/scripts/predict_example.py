"""
Example inference for platform integration.
Run from submission/:  python scripts/predict_example.py
"""
import sys
from pathlib import Path

SUBMISSION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUBMISSION_ROOT))

import pandas as pd

from pipeline.config import DATA_PATH
from pipeline.predict import forecast_7d


def main() -> None:
    raw = pd.read_csv(
        DATA_PATH,
        low_memory=False,
        parse_dates=["date"],
    )
    sample = raw.groupby(["canteen_id", "meal_type"]).tail(1).iloc[0]
    canteen_id = sample["canteen_id"]
    meal_type = sample["meal_type"]
    anchor = sample["date"]

    out = forecast_7d(
        canteen_id=canteen_id,
        meal_type=meal_type,
        anchor_date=anchor,
        history_df=raw,
    )
    print(f"canteen_id={canteen_id} meal={meal_type} anchor={anchor.date()}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
