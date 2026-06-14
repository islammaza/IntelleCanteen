# API contract — `forecast_7d`

## Function

```python
from pipeline.predict import forecast_7d

result: pd.DataFrame = forecast_7d(
    canteen_id: str,
    meal_type: str,          # "breakfast" | "lunch" | "dinner"
    anchor_date: str | pd.Timestamp,
    history_df: pd.DataFrame | None = None,
    apply_calibration: bool = True,
)
```

## Input assumptions

- `history_df` (if provided) must contain rows for the canteen/meal with columns used in training (lags, weather, calendar, menu counts).
- If `history_df` is omitted, data is loaded from `model_second_stage_clean.csv` (see `data/README_DATA.md`).
- Forecast-day features (`fc_*`) are read from the row at `anchor_date + h` days when available.

## Output schema

| Column | Type | Description |
|--------|------|-------------|
| `forecast_date` | datetime | Calendar day of the prediction |
| `horizon` | int | 1–7 days ahead from anchor |
| `q10` | float | 10th percentile demand (meals) |
| `q50` | float | Median / expected demand |
| `q90` | float | 90th percentile — recommended prep upper bound |

- All quantiles ≥ 0; ordering enforced: `q10 ≤ q50 ≤ q90`.
- Calibration and post-corrections applied when JSON artifacts exist under `artifacts/`.

## Dashboard mapping

| UI label | Field |
|----------|-------|
| Expected meals | `q50` |
| Safe prep quantity | `q90` |
| Low scenario | `q10` |

## Artifacts required at runtime

```
artifacts/models/{meal}/horizon_{h}/q{10,50,90}.txt
artifacts/quantile_calibration.json
artifacts/forecast_corrections.json
artifacts/feature_columns.json
```
