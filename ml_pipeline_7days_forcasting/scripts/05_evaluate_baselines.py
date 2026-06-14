import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from pipeline.evaluate_baselines import run_baseline_comparison

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--use-report-ml", action="store_true", help="Use ML MAE from training_report.json")
    args = p.parse_args()
    run_baseline_comparison(use_report_ml=args.use_report_ml)
