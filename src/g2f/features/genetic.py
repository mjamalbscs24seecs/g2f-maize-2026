"""geno_gv: the ridge (rrBLUP-style) genetic score, computed INSIDE each split so no target leaks.

    fit, val = prepare_split(cfg, fit, val)      # adds geno_gv when cfg has genetic_score.enabled: true

For the rows being predicted (validation year, 2025 holdout or 2026) the score comes from MarkerRidge
fitted on the `fit` rows only, i.e. years before the predicted year.

For the `fit` rows themselves an in-sample score would be too good (the ridge has seen their own yields),
and the GBDT would learn to trust geno_gv more than it deserves on a new year. So fit rows get an
out-of-fold score: the fit years are split into `oof_folds` groups of whole years, and each group is
scored by a ridge fitted on the other years. That mimics "predict a year the ridge has not seen".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..models.genomic import DEFAULT_ALPHAS, MarkerRidge, env_deviation, load_markers
from .parents import add_parent_effects

COLUMN = "geno_gv"


def genetic_score_enabled(cfg: dict) -> bool:
    return bool(cfg.get("genetic_score", {}).get("enabled", False))


def add_genetic_score(cfg: dict, fit: pd.DataFrame, *others: pd.DataFrame, markers: pd.DataFrame | None = None,
                      verbose: bool = True) -> tuple[pd.DataFrame, ...]:
    """Return (fit, *others) with a geno_gv column. Uses targets of `fit` only."""
    gs = cfg.get("genetic_score", {})
    alphas = gs.get("alphas") or DEFAULT_ALPHAS
    n_folds = int(gs.get("oof_folds", 5))
    target = cfg["target"]
    markers = load_markers() if markers is None else markers

    fit = fit.copy()
    dev = env_deviation(fit, target)

    # 1. Score for the predicted rows: ridge on every fit row; alpha chosen here by LOO-CV.
    full = MarkerRidge(alphas=alphas).fit(markers, fit["hybrid"], dev)
    out = [o.assign(**{COLUMN: full.predict(markers, o["hybrid"])}) for o in others]

    # 2. Out-of-fold score for the fit rows, grouping whole years so a year never scores itself.
    years = np.sort(fit["year"].unique())
    groups = [g for g in np.array_split(years, min(n_folds, len(years))) if len(g)]
    oof = np.full(len(fit), np.nan)
    if len(groups) < 2:
        oof[:] = full.predict(markers, fit["hybrid"])   # one year only: nothing to hold out
    for g in groups if len(groups) >= 2 else []:
        held = fit["year"].isin(g).to_numpy()
        m = MarkerRidge(alpha=full.alpha_).fit(markers, fit.loc[~held, "hybrid"], dev[~held])
        oof[held] = m.predict(markers, fit.loc[held, "hybrid"])
    fit[COLUMN] = oof

    if verbose:
        cover = ", ".join(f"{np.isfinite(o[COLUMN]).mean():.0%}" for o in out)
        print(f"geno_gv: ridge alpha {full.alpha_:g} on {full.n_hybrids_} hybrids "
              f"(fit years {years.min()}-{years.max()}, {len(groups)} OOF folds) | coverage fit "
              f"{np.isfinite(oof).mean():.0%}, predicted {cover}")
    return (fit, *out)


def prepare_split(cfg: dict, fit: pd.DataFrame, *others: pd.DataFrame, verbose: bool = True):
    """Add every per-split feature the config asks for. A no-op without genetic_score and parent_effects."""
    frames = (fit, *others)
    if genetic_score_enabled(cfg):
        frames = add_genetic_score(cfg, *frames, verbose=verbose)
    if cfg.get("parent_effects", {}).get("enabled", False):
        frames = add_parent_effects(cfg, *frames)
    return frames
