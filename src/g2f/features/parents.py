"""geno_p1_mean, geno_p2_mean: how well each parent's hybrids did in training, computed INSIDE each split.

    fit, val = prepare_split(cfg, fit, val)      # adds both when cfg has parent_effects.enabled: true

A parent's effect is the mean field-centred yield (yield minus the field's mean) of all training rows with
that parent in either position of the name "parent1/parent2". Predicted rows use every fit year. Fit rows use
only the other groups of whole years, as geno_gv does, so a row never sees its own yield. A parent without
training rows, or a name without "/", gives NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..models.genomic import env_deviation

COLUMNS = ["geno_p1_mean", "geno_p2_mean"]


def _parents(hybrids: pd.Series) -> pd.DataFrame:
    return hybrids.astype("string").str.extract(r"^([^/]+)/([^/]+)$").set_axis(COLUMNS, axis=1)


def _effects(parents: pd.DataFrame, dev: np.ndarray) -> pd.Series:
    """Mean deviation per parent over both positions (a self X/X counts once)."""
    p1, p2 = (parents[c] for c in COLUMNS)
    long = pd.DataFrame({"parent": pd.concat([p1, p2.mask((p1 == p2).fillna(False))], ignore_index=True),
                         "dev": np.concatenate([dev, dev])})
    return long.dropna().groupby("parent")["dev"].mean()


def _lookup(parents: pd.DataFrame, effects: pd.Series) -> dict[str, np.ndarray]:
    return {c: parents[c].map(effects).to_numpy(float, na_value=np.nan) for c in COLUMNS}


def add_parent_effects(cfg: dict, fit: pd.DataFrame, *others: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Return (fit, *others) with geno_p1_mean and geno_p2_mean. Uses targets of `fit` only."""
    dev = env_deviation(fit, cfg["target"]).to_numpy(float)
    parents = _parents(fit["hybrid"])
    full = _effects(parents, dev)
    out = [o.assign(**_lookup(_parents(o["hybrid"]), full)) for o in others]

    years = np.sort(fit["year"].unique())
    oof = {c: np.full(len(fit), np.nan) for c in COLUMNS}
    for g in np.array_split(years, min(int(cfg["parent_effects"].get("oof_folds", 5)), len(years))):
        held = fit["year"].isin(g).to_numpy()
        for c, v in _lookup(parents[held], _effects(parents[~held], dev[~held])).items():
            oof[c][held] = v
    return (fit.assign(**oof), *out)
