"""Recency sample weights for LightGBM training."""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.config import HORIZON_RECENCY_BOOST, RECENCY_HALF_LIFE_DAYS, RECENCY_WEIGHT_MIN


def recency_weights(
    anchor_dates: pd.Series,
    *,
    ref_date: pd.Timestamp,
    horizon: int = 1,
    half_life_days: float = RECENCY_HALF_LIFE_DAYS,
) -> np.ndarray:
    delta = (ref_date - pd.to_datetime(anchor_dates)).dt.days.clip(lower=0)
    w = np.exp(-delta / half_life_days)
    w = np.maximum(w, RECENCY_WEIGHT_MIN)
    boost = HORIZON_RECENCY_BOOST.get(horizon, 1.0)
    recent = delta <= 365
    w = np.where(recent, w * boost, w)
    return w.astype(float)
