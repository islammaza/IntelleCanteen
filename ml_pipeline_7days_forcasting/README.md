# IntelliCanteen — ML submission package

Production pipeline for **7-day meal demand forecasting** (breakfast, lunch, dinner) with **Q10 / Q50 / Q90** quantiles for 534 university canteens.

## Contents

| Path | Description |
|------|-------------|
| `pipeline/` | Training, calibration, corrections, inference |
| `artifacts/models/` | 63 trained LightGBM models (frozen) |
| `artifacts/*.json` | Calibration, corrections, features, hyperparams |
| `artifacts/reports/` | Evaluation metrics (JSON) |
| `scripts/` | Numbered pipeline runners + `predict_example.py` |
| `report/` | LaTeX technical report source |
| `docs/` | Metrics summary, API contract, architecture |
| `data/README_DATA.md` | Where to place the CSV |

## Data

The dataset is **not** bundled. Place `model_second_stage_clean.csv` at:

- `../model_second_stage_clean.csv` (parent folder), or  
- `data/model_second_stage_clean.csv`

See `data/README_DATA.md`.

## Setup

```powershell
cd submission
pip install -r requirements.txt
```

## Reproduce pipeline (optional)

Frozen models are already in `artifacts/`. To retrain from scratch:

```powershell
cd submission
python scripts/01_train.py
python scripts/02_fit_calibration.py
python scripts/03_fit_corrections.py
python scripts/04_evaluate_intervals.py
python scripts/05_evaluate_baselines.py --use-report-ml
python scripts/06_evaluate_breakfast_hurdle.py
```

## Inference (platform / backend)

```python
from pipeline.predict import forecast_7d

df = forecast_7d(
    canteen_id="...",
    meal_type="lunch",
    anchor_date="2025-12-15",
    history_df=history,  # optional; loads CSV if omitted
)
# columns: forecast_date, horizon, q10, q50, q90
```

CLI example:

```powershell
python scripts/predict_example.py
```

## Report

- Human-readable metrics: `docs/metrics_summary.md`
- Full write-up (compile PDF): `report/intellicanteen_pipeline_report.tex`

```powershell
cd report
pdflatex intellicanteen_pipeline_report.tex
```

## Splits

| Split | Dates |
|-------|--------|
| Train | ≤ 2025-09-30 |
| Val | 2025-10-01 – 2025-12-31 |
| Test | ≥ 2026-01-01 |

## Model summary

- **63 models:** 3 meals × 7 horizons × (Q10, Q50, Q90)
- **Global** LightGBM per (meal, horizon, quantile); `canteen_id` categorical
- **Post-processing:** conformal calibration + holiday/wilaya/January/h7 corrections
- **Menu popularity:** disabled in production (`USE_MENU_POPULARITY = False`)
