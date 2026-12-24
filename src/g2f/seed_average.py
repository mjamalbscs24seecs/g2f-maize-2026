"""Average one gradient boosting recipe over several random seeds. Owner: Member 4 (mc).

    pred_df = validate_seeds(cfg, df)              # like gbdt.validate, ready for log_run
    model = SeedAverage(cfg).fit(fit); model.predict(test)

Seeds come from the config key `seeds` (e.g. [42, 7, 2026]); without it the single `seed` is used.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .evaluate import within_env_r
from .features.genetic import prepare_split
from .models.gbdt import GbdtModel
from .splits import validation_split


class SeedAverage:
    def __init__(self, cfg: dict, params: dict | None = None):
        self.seeds = list(cfg.get("seeds") or [cfg["seed"]])
        self.models = [GbdtModel({**cfg, "seed": s}, params) for s in self.seeds]

    def fit(self, df: pd.DataFrame) -> SeedAverage:
        for m in self.models:
            m.fit(df)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict(df) for m in self.models], axis=0)


def validate_seeds(cfg: dict, df: pd.DataFrame, years=None, verbose: bool = True) -> pd.DataFrame:
    """gbdt.validate with seed-averaged predictions. Per-split features are built once per year."""
    out = []
    for year in years or cfg["split"]["val_years"]:
        fit, val = prepare_split(cfg, *validation_split(df, cfg, year), verbose=verbose)
        t0 = time.time()
        model = SeedAverage(cfg).fit(fit)
        pred = val[["env", "hybrid", "year", cfg["target"]]].assign(pred=model.predict(val))
        if verbose:
            print(f"{cfg['model']} {year}, seeds {model.seeds}: within-env r {within_env_r(pred, cfg['target']):.4f}  "
                  f"({time.time() - t0:.0f}s)")
        out.append(pred)
    return pd.concat(out, ignore_index=True)
