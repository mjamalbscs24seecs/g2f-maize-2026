"""Load the processed features with team-standard column names (lowercase snake_case).

Raw names from the data-prep notebook are converted here once:
    Env -> env, Hybrid -> hybrid, Yield_Mg_ha -> yield_mg_ha, gPC7 -> geno_pc_07, soil_pH -> soil_ph ...
Only submission.py turns them back into the template's Env, Hybrid, Yield_Mg_ha.
"""
from __future__ import annotations

import re

import pandas as pd

from .paths import P

NON_FEATURES = {"env", "hybrid", "year", "split", "row_idx", "yield_mg_ha", "n_plots", "plant_date",
                "parent1", "parent2"}


def standard_name(col: str) -> str:
    m = re.fullmatch(r"gPC(\d+)", col)
    if m:
        return f"geno_pc_{int(m.group(1)):02d}"
    return col.lower()


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    new = [standard_name(c) for c in df.columns]
    dupes = sorted({c for c in new if new.count(c) > 1})
    if dupes:
        raise ValueError(f"column names collide after lowercasing: {dupes}")
    return df.set_axis(new, axis=1)


def load_train(cfg: dict) -> pd.DataFrame:
    """All labelled rows 2014-2025 (the split module decides who sees what)."""
    return standardize_columns(pd.read_parquet(P.features(cfg["feature_version"], "train")))


def load_test(cfg: dict) -> pd.DataFrame:
    """The 9,489 rows of 2026, in template order (row_idx)."""
    df = standardize_columns(pd.read_parquet(P.features(cfg["feature_version"], "test")))
    return df.sort_values("row_idx").reset_index(drop=True)


def feature_columns(df: pd.DataFrame, cfg: dict) -> tuple[list[str], list[str]]:
    """(numeric feature names, categorical feature names) present in df. Config key n_geno_pcs: n keeps only
    geno_pc_01 to geno_pc_<n> (missing means all PCs)."""
    cats = [c for c in cfg["cat_cols"] if c in df.columns]
    nums = [c for c in df.columns
            if c not in NON_FEATURES and c not in cats and pd.api.types.is_numeric_dtype(df[c])]
    n_pcs = cfg.get("n_geno_pcs")
    if n_pcs is not None:
        nums = [c for c in nums if not (m := re.fullmatch(r"geno_pc_(\d+)", c)) or int(m.group(1)) <= n_pcs]
    return nums, cats
