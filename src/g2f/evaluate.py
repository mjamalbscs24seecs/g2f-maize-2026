"""Shared metrics. Owner: Member 5.

OFFICIAL competition metric (maizegxeprediction.org, EvalAI challenge 2742): Pearson r between predicted and
observed yield computed separately in each environment, then averaged over environments. Higher is better.
RMSE (Mg/ha) is a secondary diagnostic only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _env_rs(df: pd.DataFrame, target: str, pred: str) -> list[float]:
    """Pearson r of each environment that can be scored: >2 rows, and neither column constant."""
    rs = []
    for _, g in df.groupby("env"):
        if len(g) > 2 and g[pred].nunique() > 1 and g[target].nunique() > 1:
            rs.append(np.corrcoef(g[pred], g[target])[0, 1])
    return rs


def within_env_r(df: pd.DataFrame, target: str = "yield_mg_ha", pred: str = "pred") -> float:
    """Mean Pearson r between prediction and yield inside each env (environments with >2 rows)."""
    rs = _env_rs(df, target, pred)
    return float(np.mean(rs)) if rs else float("nan")


def score_predictions(pred_df: pd.DataFrame, target: str = "yield_mg_ha") -> dict:
    """pred_df has columns env, hybrid, year, <target>, pred. Returns metrics per year and the mean.
    n_env_<year> is the number of environments behind r_within_site_<year>; the others were skipped."""
    out = {}
    for year, g in pred_df.groupby("year"):
        out[f"rmse_{year}"] = round(rmse(g[target], g["pred"]), 4)
        out[f"r_within_site_{year}"] = round(within_env_r(g, target), 4)
        out[f"n_env_{year}"] = len(_env_rs(g, target, "pred"))
    val_r = [out[f"r_within_site_{y}"] for y in (2023, 2024) if f"r_within_site_{y}" in out]
    if val_r:
        out["r_val_mean"] = round(float(np.mean(val_r)), 4)   # primary: the competition metric
    val_rmses = [out[f"rmse_{y}"] for y in (2023, 2024) if f"rmse_{y}" in out]
    if val_rmses:
        out["rmse_val_mean"] = round(float(np.mean(val_rmses)), 4)
    return out
