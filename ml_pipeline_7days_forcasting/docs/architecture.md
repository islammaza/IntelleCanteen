# Pipeline architecture

```text
model_second_stage_clean.csv
        │
        ▼
┌───────────────────┐
│  Temporal split   │  train / val / test
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ build_horizon_frame│  anchor lags @ t + fc_* @ t+h → y @ t+h
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ LightGBM × 63     │  3 meals × 7 h × Q10/Q50/Q90
│ (global +         │  canteen_id categorical
│  canteen_id)      │  recency sample weights
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ Conformal calib.  │  val → shift Q10/Q90
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ Post-corrections  │  wilaya, holidays, January, h7
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ forecast_7d()     │  7 rows per call
└───────────────────┘
```

## Design choices

- **Direct multi-horizon:** separate model per horizon (no recursive error stacking).
- **Global model:** one model per (meal, horizon, quantile); not 534 separate models.
- **Quantile regression:** pinball loss for Q10/Q50/Q90.
- **Safety layer:** calibration targets ~90% actual ≤ Q90 on validation.
