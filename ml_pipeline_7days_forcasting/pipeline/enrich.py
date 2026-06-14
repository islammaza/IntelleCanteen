"""Derived forecast-day features for horizon frames."""
from __future__ import annotations

import pandas as pd


def enrich_horizon_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "fc_month" in out.columns:
        out["fc_is_january"] = (out["fc_month"] == 1).astype(int)
        out["fc_is_february"] = (out["fc_month"] == 2).astype(int)
        out["fc_is_march"] = (out["fc_month"] == 3).astype(int)
    else:
        out["fc_is_january"] = 0
        out["fc_is_february"] = 0
        out["fc_is_march"] = 0
    return out
