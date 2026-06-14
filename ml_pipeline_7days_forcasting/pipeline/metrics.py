from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score


def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    return float(mean_absolute_error(y_true, y_pred))


def r2(y_true, y_pred) -> float | None:
    """R² on all rows; None if variance of y is zero."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    if np.var(y_true) < 1e-12:
        return None
    return float(r2_score(y_true, y_pred))


def pinball_loss(y_true, y_pred, alpha: float) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    diff = y_true - y_pred
    return float(np.mean(np.where(diff >= 0, alpha * diff, (alpha - 1) * diff)))


def enforce_quantile_order(q10: np.ndarray, q50: np.ndarray, q90: np.ndarray):
    stacked = np.sort(np.stack([q10, q50, q90], axis=1), axis=1)
    return stacked[:, 0], stacked[:, 1], stacked[:, 2]


def apply_calibration(
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    shifts: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q10 = np.maximum(np.asarray(q10, dtype=float) + shifts.get("shift_q10", 0.0), 0.0)
    q50 = np.maximum(np.asarray(q50, dtype=float), 0.0)
    q90 = np.maximum(np.asarray(q90, dtype=float) + shifts.get("shift_q90", 0.0), 0.0)
    return enforce_quantile_order(q10, q50, q90)


def interval_metrics(y_true, q10, q50, q90) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    q10, q50, q90 = enforce_quantile_order(
        np.maximum(np.asarray(q10, dtype=float), 0.0),
        np.maximum(np.asarray(q50, dtype=float), 0.0),
        np.maximum(np.asarray(q90, dtype=float), 0.0),
    )
    in_band = (y >= q10) & (y <= q90)
    return {
        "coverage_q10_q90_pct": float(in_band.mean() * 100.0),
        "below_q10_pct": float((y < q10).mean() * 100.0),
        "above_q90_pct": float((y > q90).mean() * 100.0),
        "actual_le_q90_pct": float((y <= q90).mean() * 100.0),
        "actual_le_q50_pct": float((y <= q50).mean() * 100.0),
        "mean_interval_width": float(np.mean(q90 - q10)),
        "median_interval_width": float(np.median(q90 - q10)),
        "q50_mae": mae(y, q50),
        "q50_r2": r2(y, q50),
        "pinball_q10": pinball_loss(y, q10, 0.1),
        "pinball_q50": pinball_loss(y, q50, 0.5),
        "pinball_q90": pinball_loss(y, q90, 0.9),
        "ordering_ok_pct": float(
            ((np.asarray(q10) <= np.asarray(q50)) & (np.asarray(q50) <= np.asarray(q90))).mean() * 100.0
        ),
    }


def regression_metrics(y_true, y_pred) -> dict[str, float | None]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    open_mask = y_true > 0
    out: dict[str, float | None] = {
        "n": int(len(y_true)),
        "mae_all": round(mae(y_true, y_pred), 4),
        "r2_all": round(r2(y_true, y_pred), 4) if r2(y_true, y_pred) is not None else None,
        "n_open": int(open_mask.sum()),
        "n_closed": int((~open_mask).sum()),
    }
    if open_mask.any():
        yo, po = y_true[open_mask], y_pred[open_mask]
        out["mae_open"] = round(mae(yo, po), 4)
        r2o = r2(yo, po)
        out["r2_open"] = round(r2o, 4) if r2o is not None else None
    else:
        out["mae_open"] = None
        out["r2_open"] = None
    closed = ~open_mask
    if closed.any():
        out["mae_closed"] = round(mae(y_true[closed], y_pred[closed]), 4)
    else:
        out["mae_closed"] = None
    return out
