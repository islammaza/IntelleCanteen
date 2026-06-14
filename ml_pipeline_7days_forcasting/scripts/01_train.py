"""Train 63 LightGBM quantile models (3 meals x 7 horizons x Q10/Q50/Q90)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from pipeline.config import MEAL_TYPES
from pipeline.train import run_training

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fast", action="store_true", help="Subsample rows for smoke test")
    p.add_argument("--meal", choices=MEAL_TYPES, default=None)
    args = p.parse_args()
    meals = (args.meal,) if args.meal else MEAL_TYPES
    run_training(
        meals=meals,
        max_rows_per_horizon=60_000 if args.fast else None,
        compare_menu_popularity=False,
    )
