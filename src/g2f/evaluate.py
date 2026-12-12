"""Shared metrics: RMSE (Mg/ha) and mean within-site Pearson r. Owner: Member D."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def within_env_r(df: pd.DataFrame, target: str = "yield_mg_ha", pred: str = "pred") -> float:
    """Mean Pearson r between prediction and yield inside each env (environments with >2 rows)."""
    rs = []
    for _, g in df.groupby("env"):
        if len(g) > 2 and g[pred].nunique() > 1 and g[target].nunique() > 1:
            rs.append(np.corrcoef(g[pred], g[target])[0, 1])
    return float(np.mean(rs)) if rs else float("nan")


def score_predictions(pred_df: pd.DataFrame, target: str = "yield_mg_ha") -> dict:
    """pred_df has columns env, hybrid, year, <target>, pred. Returns metrics per year and the mean."""
    out = {}
    for year, g in pred_df.groupby("year"):
        out[f"rmse_{year}"] = round(rmse(g[target], g["pred"]), 4)
        out[f"r_within_site_{year}"] = round(within_env_r(g, target), 4)
    val_rmses = [v for k, v in out.items() if k.startswith("rmse_") and k[-4:] in ("2023", "2024")]
    if val_rmses:
        out["rmse_val_mean"] = round(float(np.mean(val_rmses)), 4)
    return out
