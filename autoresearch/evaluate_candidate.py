"""Score a recipe against the incumbent on the search years 2019-2022. Locked after review.

    python autoresearch/evaluate_candidate.py RECIPE.json --incumbent INCUMBENT.json --screen|--full|--repeat
                                              [--shuffle] [--out RESULT.json] [--workers 4] [--jobs 2]

AR_ROOT holds search/ (seasons up to 2022) and static/ (genotypes). The model gets training rows of earlier seasons,
the rows to predict without yield and plot count, and raw plots of earlier seasons. While it runs, G2F_ROOT points
to static/, which has no yields.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "src"), str(HERE.parent / "experiments")]

SEARCH_YEARS, NEW_SEASONS = [2019, 2020, 2021, 2022], [2020, 2022]
SEEDS = {"screen": [42], "full": [42, 7, 2026], "repeat": [1, 2, 3]}
TARGET, TRAIT = "yield_mg_ha", "1_Training_Trait_Data_2014_2025.csv"
LOCKED = HERE / "LOCKED.sha256"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_locked(listing: Path = LOCKED, base: Path = HERE.parent) -> None:
    if not listing.exists():
        print("note: LOCKED.sha256 does not exist yet")
        return
    changed = [n for h, n in (line.split(maxsplit=1) for line in listing.read_text().splitlines() if line)
               if not (base / n).exists() or file_hash(base / n) != h]
    if changed:
        raise SystemExit(f"locked files changed: {', '.join(changed)}")


def shuffled(fit: pd.DataFrame, aux: pd.DataFrame | None, seed: int = 0):
    """Give each hybrid the yield of another hybrid of its field, in the table and in the raw plots alike."""
    rng, fit = np.random.default_rng(seed), fit.reset_index(drop=True)
    pick = np.arange(len(fit))
    for rows in fit.groupby("env").indices.values():
        pick[rows] = rng.permutation(rows)
    out = fit.copy()
    out[[TARGET, "n_plots"]] = fit[[TARGET, "n_plots"]].to_numpy()[pick]
    if aux is not None:
        gets = dict(zip(zip(fit["env"].astype(str).to_numpy()[pick], fit["hybrid"].astype(str).to_numpy()[pick]),
                        fit["hybrid"].astype(str)))
        new = [gets.get(k) for k in zip(aux["Env"].astype(str), aux["Hybrid"].astype(str))]
        aux = aux.assign(Hybrid=new).dropna(subset=["Hybrid"])
    return out, aux


def split_year(root: Path, year: int, jobs: int, shuffle: bool):
    """(fit, rows to predict without yield, plots, config, true rows) of one season."""
    from g2f.config import load_config
    from g2f.data import load_train
    from g2f.splits import validation_split

    os.environ["G2F_ROOT"] = str(root)
    cfg = load_config("lgbm_centred", overrides={"split": {"val_years": [year], "holdout_open": False},
                                                 "params": {"n_jobs": jobs}})
    fit, val = (d.reset_index(drop=True) for d in validation_split(load_train(cfg), cfg, year))
    assert fit["year"].max() < year and set(val["year"]) == {year}
    path, aux = root / "raw" / TRAIT, None
    if path.exists():
        aux = pd.read_csv(path, low_memory=False)
        aux = aux[aux["Year"] < year].reset_index(drop=True)
    if shuffle:
        fit, aux = shuffled(fit, aux)
    return fit, val.drop(columns=[TARGET, "n_plots"]), aux, cfg, val[["env", "hybrid", "year", TARGET]]


def check_scores(p, val: pd.DataFrame) -> np.ndarray:
    p = np.asarray(p, float)
    if p.shape != (len(val),) or not np.isfinite(p).all():
        raise ValueError(f"scores have shape {p.shape} for {len(val)} rows, or are not finite")
    spread = pd.Series(p).groupby(val["env"].to_numpy()).agg(["nunique", "size"])
    flat = spread.index[(spread["size"] > 2) & (spread["nunique"] < 2)]
    if len(flat):
        raise ValueError(f"constant scores in {list(flat)}")
    return p


def season(job) -> pd.DataFrame:
    """Seed-averaged, field-standardised scores of every recipe for one season."""
    root, static, year, recipes, seeds, shuffle, jobs = job
    from autoresearch.candidate import fit_predict
    from g2f.blend import field_z

    fit, val_x, aux, cfg, truth = split_year(Path(root), year, jobs, shuffle)
    os.environ["G2F_ROOT"] = str(static)
    seen, parents = set(fit["hybrid"]), set(fit["parent1"].dropna()) | set(fit["parent2"].dropna())
    both = val_x["parent1"].isin(parents) & val_x["parent2"].isin(parents)
    truth["group"] = np.where(val_x["hybrid"].isin(seen), "seen", np.where(both, "new_known_parents", "new_other"))
    for name, recipe in recipes.items():
        z = [field_z(check_scores(fit_predict(fit.copy(), val_x.copy(), None if aux is None else aux.copy(),
                                              {**cfg, "recipe": recipe}, s), val_x), val_x["env"].to_numpy())
             for s in seeds]
        truth[name] = np.mean(z, axis=0)
    return truth


def compare(root: Path, static: Path, years: list[int], recipes: dict, seeds: list[int], shuffle=False,
            workers=4, jobs=2) -> dict:
    """Scores of recipes['candidate'] and its paired difference with recipes['incumbent']."""
    from stage2_genetics import env_r, paired_interval

    t0 = time.time()
    todo = [(str(root), str(static), y, recipes, seeds, shuffle, jobs) for y in years]
    if workers > 1:
        with ProcessPoolExecutor(min(workers, len(todo))) as pool:
            rows = pd.concat(pool.map(season, todo), ignore_index=True)
    else:
        rows = pd.concat(map(season, todo), ignore_index=True)

    def table(d, name):
        d = d.assign(pred=d[name])
        return pd.concat({y: env_r(g) for y, g in d.groupby("year")}, names=["year", "env"])

    out = {"years": years, "seeds": seeds, "shuffle": shuffle}
    r = {n: table(rows, n) for n in recipes}
    for n in recipes:
        by_year = r[n].groupby("year").mean()
        out[n] = {"r": {int(y): round(float(v), 4) for y, v in by_year.items()}, "mean": round(float(by_year.mean()), 4),
                  "groups": {g: round(float(table(d, n).mean()), 4) for g, d in rows.groupby("group")}}
    if len(recipes) == 2:
        diff = r["candidate"] - r["incumbent"]
        mean, low, high = paired_interval(diff)
        by_year = diff.groupby("year").mean()
        new = [y for y in years if y in NEW_SEASONS]
        out["diff"] = {"mean": round(mean, 5), "low": round(low, 5), "high": round(high, 5), "fields": int(diff.count()),
                       "by_year": {int(y): round(float(v), 5) for y, v in by_year.items()},
                       "new_seasons": round(float(by_year.reindex(new).mean()), 5) if new else None}
    out["minutes"] = round((time.time() - t0) / 60, 2)
    return out


def accepts(d: dict) -> bool:
    """The four rules of the search. d is the `diff` block of compare."""
    return (d["mean"] >= 0.003 and d["low"] > 0 and min(d["by_year"].values()) >= -0.005 and d["new_seasons"] >= 0)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("recipe", type=Path)
    a.add_argument("--incumbent", type=Path)
    mode = a.add_mutually_exclusive_group(required=True)
    for m in SEEDS:
        mode.add_argument(f"--{m}", dest="mode", action="store_const", const=m)
    a.add_argument("--shuffle", action="store_true")
    a.add_argument("--out", type=Path)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--jobs", type=int, default=2)
    args = a.parse_args()
    check_locked()
    root = Path(os.environ["AR_ROOT"])
    last = pd.read_parquet(root / "search/processed/train_features.parquet", columns=["Year"])["Year"].max()
    if last > max(SEARCH_YEARS):
        raise SystemExit(f"the search root holds season {last}")
    recipes = {"candidate": json.loads(args.recipe.read_text())}
    if args.incumbent:
        recipes["incumbent"] = json.loads(args.incumbent.read_text())
    res = compare(root / "search", root / "static", SEARCH_YEARS, recipes, SEEDS[args.mode], args.shuffle,
                  args.workers, args.jobs)
    text = json.dumps(res, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
