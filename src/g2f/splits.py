"""The only way to split years. Everyone uses the same rules so results are comparable.

    fit, val = validation_split(df, cfg, 2024)   # fit on all years < 2024, score on 2024
    fit, hold = holdout_split(df, cfg)           # only after holdout_open: true (18 Dec)
    fit = final_fit_rows(df, cfg)                # 2014-2025, for the 2026 submission
"""
from __future__ import annotations

import pandas as pd


class HoldoutLockedError(RuntimeError):
    pass


def validation_split(df: pd.DataFrame, cfg: dict, val_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if val_year not in cfg["split"]["val_years"]:
        raise ValueError(f"val_year must be one of {cfg['split']['val_years']}, got {val_year}")
    fit = df[df["year"] < val_year]
    val = df[df["year"] == val_year]
    return fit, val


def _check_open(cfg: dict) -> None:
    if not cfg["split"].get("holdout_open", False):
        raise HoldoutLockedError(
            "The 2025 holdout is sealed until the model freeze (18 Dec). "
            "Set split.holdout_open: true in configs/base.yaml only then, via a PR."
        )


def holdout_split(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    _check_open(cfg)
    year = cfg["split"]["holdout_year"]
    return df[df["year"] < year], df[df["year"] == year]


def final_fit_rows(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    _check_open(cfg)
    return df[df["year"] <= cfg["split"]["holdout_year"]]
