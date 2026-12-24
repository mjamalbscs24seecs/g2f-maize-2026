"""Blend of LightGBM and the marker ridge score, ranked inside each field. Stage 5.

    fit, test = prepare_split(cfg, fit, test)      # adds geno_gv, the ridge score, from the fit years only
    model = make_model(cfg).fit(fit); model.predict(test)

Config block `blend: {ridge_weight: 0.3}`. Both scores are standardised inside each field (minus the mean, divided by
the standard deviation) and added with weights 1 - ridge_weight and ridge_weight. The result goes back to Mg/ha with
the field's LightGBM mean and spread, which changes no ranking. predict needs all hybrids of a field in one call.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features.genetic import COLUMN as RIDGE_COLUMN
from .features.genetic import genetic_score_enabled
from .models.gbdt import GbdtModel
from .seed_average import SeedAverage


def field_z(values, env) -> np.ndarray:
    """Standard score inside each field. Missing values and fields without spread give 0, the field average."""
    s, env = pd.Series(np.asarray(values, float)), np.asarray(env)
    g = s.groupby(env)
    z = (s - g.transform("mean")) / g.transform("std").where(lambda sd: sd > 1e-12)
    return z.fillna(0.0).to_numpy()


class RidgeBlend:
    def __init__(self, cfg: dict, params: dict | None = None):
        self.weight = float(cfg["blend"]["ridge_weight"])
        if not 0 <= self.weight <= 1:
            raise ValueError(f"blend.ridge_weight must be between 0 and 1, got {self.weight}")
        if not genetic_score_enabled(cfg):
            raise ValueError("the blend needs genetic_score.enabled: true")
        self.gbdt = SeedAverage(cfg, params)

    def fit(self, df: pd.DataFrame) -> RidgeBlend:
        self.gbdt.fit(df)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.combine(df, self.gbdt.predict(df))

    def combine(self, df: pd.DataFrame, gbdt_pred, weight: float | None = None) -> np.ndarray:
        """Blend given LightGBM predictions (Mg/ha) with the ridge score in df. Another weight needs no new fit."""
        w = self.weight if weight is None else weight
        env = df["env"].to_numpy()
        g = pd.Series(np.asarray(gbdt_pred, float)).groupby(env)
        spread = g.transform("std").where(lambda sd: sd > 1e-12, 1.0)
        z = (1 - w) * field_z(gbdt_pred, env) + w * field_z(df[RIDGE_COLUMN], env)
        return (g.transform("mean") + spread * z).to_numpy()


def make_model(cfg: dict, params: dict | None = None):
    """The model a config asks for: blend, average over seeds, or one gradient boosting model."""
    if cfg.get("blend"):
        return RidgeBlend(cfg, params)
    return SeedAverage(cfg, params) if cfg.get("seeds") else GbdtModel(cfg, params)
