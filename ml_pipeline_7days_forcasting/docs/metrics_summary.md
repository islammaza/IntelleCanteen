# Evaluation metrics summary (test set)

**Test period:** dates ≥ 2026-01-01  
**Source files:** `artifacts/reports/*.json`  
**Production stack:** calibrated quantiles + post-corrections

---

## 1. Point forecast — Q50 MAE (meals)

| Meal | h1 | h2 | h3 | h4 | h5 | h6 | h7 | Mean h1–h7 |
|------|-----|-----|-----|-----|-----|-----|-----|------------|
| Breakfast | 23.6 | 27.2 | 27.7 | 28.1 | 27.0 | 26.1 | 26.1 | **26.6** |
| Lunch | 85.1 | 91.9 | 92.7 | 92.6 | 91.9 | 91.0 | 99.9 | **92.2** |
| Dinner | 69.5 | 81.9 | 79.9 | 79.6 | 76.4 | 76.8 | 78.1 | **77.4** |

---

## 2. Baselines vs ML (Q50 test MAE, h1)

| Meal | ML | Best baseline | Gain (meals) |
|------|-----|---------------|--------------|
| Breakfast | 23.6 | 47.0 (roll 7d) | **+23.4** |
| Lunch | 85.1 | 130.9 (roll 7d) | **+45.8** |
| Dinner | 69.5 | 122.4 (roll 7d) | **+52.9** |

Mean improvement h1–h7: breakfast **+32**, lunch **+56**, dinner **+66** meals vs best baseline.

---

## 3. Interval safety (calibrated test)

Target: **~90%** of actual demand ≤ Q90 when staff prepare for Q90.

| Meal | Coverage [Q10,Q90] | Actual ≤ Q90 | Run short (>Q90) |
|------|-------------------|--------------|------------------|
| Breakfast | 69.0% | **92.7%** | 7.3% |
| Lunch | 77.3% | **91.2%** | 8.8% |
| Dinner | 77.0% | **90.8%** | 9.2% |

All meals meet the **≤ Q90 safety** target on test.

---

## 4. Breakfast open / closed (hurdle, Q50 > 0.5)

| Metric | Value |
|--------|-------|
| Mean F1 (open) | **0.82** |
| Mean MAE (open days only) | **43.1** meals |
| Recall (open) | ~99% |
| Precision (open) | ~65–75% |

---

## 5. Why MAE vs R²

- **MAE (meals):** Primary metric — directly interpretable for kitchen staffing.
- **R²:** Reported in `training_report.json`; useful for model comparison but can be inflated when many zeros (breakfast) or cross-canteen variance dominates.
- **Interval metrics:** Pinball loss and % ≤ Q90 in `interval_evaluation_test_calibrated.json`.

---

## 6. Files reference

| Report | Path |
|--------|------|
| Training MAE / R² | `artifacts/reports/training_report.json` |
| Baselines | `artifacts/reports/baseline_comparison.json` |
| Intervals | `artifacts/reports/interval_evaluation_test_calibrated.json` |
| Breakfast hurdle | `artifacts/reports/breakfast_hurdle_test.json` |
