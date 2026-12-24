"""Does the genetic model of g2f.models.gxe improve the blend with centred LightGBM?

    python experiments/gxe_blend.py run    --out DIR [--seasons 2014 ...] [--settings today|all]
    python experiments/gxe_blend.py lgbm   --out DIR [--seasons 2014 ...] [--jobs N]
    python experiments/gxe_blend.py report --out DIR [--lgbm DIR]
    python experiments/gxe_blend.py final  --out DIR --first SUBMISSION.csv [--jobs N]

Test seasons, 2025 is never scored:
- 2019-2024: trained on earlier seasons only.
- 2014-2017, rebuilt to look like 2026, which crosses many parents and has few known hybrids: trained on all other
  seasons up to 2024, without the season's own hybrids. Only some of them, a fifth of the season, stay known.

run saves the genetic model and the marker ridge. lgbm saves LightGBM with the centred and with the absolute target,
under the names of stage2_genetics.py, so its files for 2021-2024 can be used as they are (--lgbm). Every command
skips finished files.

report chooses the setting and the share of the genetic model for each season on the other nine seasons, one vote per
season, and applies the rule for the second submission file. final trains on 2014-2025 with the choice made on all ten
seasons and writes that file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from g2f.config import load_config  # noqa: E402
from g2f.data import load_test, load_train, standardize_columns  # noqa: E402
from g2f.features.genetic import prepare_split  # noqa: E402
from g2f.models.gbdt import GbdtModel  # noqa: E402
from g2f.models.genomic import MarkerRidge, env_deviation, load_markers  # noqa: E402
from g2f.models.gxe import GxeModel  # noqa: E402
from g2f.paths import P  # noqa: E402
from g2f.splits import final_fit_rows  # noqa: E402
from g2f.submission import load_template, make_submission  # noqa: E402

Y, KEYS, SEALED_FROM = "yield_mg_ha", ["env", "hybrid"], 2025
REBUILT, FORWARD, NEW_HYBRIDS = [2014, 2015, 2016, 2017], list(range(2019, 2025)), [2020, 2022, 2024]
SEASONS, SEEDS = REBUILT + FORWARD, [42, 7, 2026]
KNOWN_SHARE = 0.2                              # rebuilt seasons: hybrids that stay in the training data
SETTINGS = {f"noise{n}_state{s}_{link}": {"noise": n, "state": s, "link": link}
            for n, s, link in product((6, 3, 12), (0.5, 1), ("state", "distance"))}
TODAY = "noise6_state0.5_state"                # used in the first test; replaced only by a clearly better one
MIN_GAIN, MAX_DROP = 0.005, 0.005
SHARES = [i / 10 for i in range(11)]
OLD_SHARE = 0.3                                # marker ridge in the 70/30 blend
CENTRED, READY = "centred_pc50", "absolute_pc50"
CONFIGS = {CENTRED: "lgbm_centred", READY: "final"}      # READY is the recipe of the submission file that exists


def split(df: pd.DataFrame, season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(training rows, rows to predict) of one test season."""
    if season >= SEALED_FROM:
        raise ValueError("2025 is the holdout and is never scored here")
    df = df[df["year"] < SEALED_FROM]
    new = df[df["year"] == season]
    if season not in REBUILT:
        return df[df["year"] < season], new
    fit = df[df["year"] != season]
    both = np.intersect1d(new["hybrid"].astype(str).unique(), fit["hybrid"].astype(str).unique())
    n_known = int(KNOWN_SHARE * new["hybrid"].nunique())
    removed = np.random.default_rng(season).permutation(both)[n_known:]
    return fit[~fit["hybrid"].isin(removed)], new


def save(path: Path, rows: pd.DataFrame, pred: np.ndarray) -> None:
    rows[[*KEYS, "year", Y]].assign(pred=pred).to_parquet(path.with_suffix(".tmp"), index=False)
    os.replace(path.with_suffix(".tmp"), path)                                # a killed run leaves no half file


def field_r(rows: pd.DataFrame, pred: np.ndarray) -> float:
    return rows.assign(p=pred).groupby("env")[["p", Y]].apply(lambda g: g["p"].corr(g[Y])).mean()


def run(out: Path, seasons: list[int], settings: list[str]) -> None:
    cols = ["Env", "Hybrid", "Year", "Yield_Mg_ha", "lat", "lon"]
    df = standardize_columns(pd.read_parquet(P.features("v1", "train"), columns=cols))
    markers = load_markers()
    for season in seasons:
        fit, new = split(df, season)
        for name in ["ridge", *settings]:
            path, t0 = out / f"{name}__{season}.parquet", time.time()
            if path.exists():
                continue
            if name == "ridge":
                pred = MarkerRidge().fit(markers, fit["hybrid"], env_deviation(fit, Y)).predict(markers, new["hybrid"])
            else:
                pred = GxeModel(**SETTINGS[name]).fit(markers, fit).predict(markers, new)
            save(path, new, pred)
            print(f"{season} {name}: r {field_r(new, pred):.4f}, {fit['hybrid'].nunique()} training hybrids, "
                  f"{np.isnan(pred).mean():.1%} without markers ({time.time() - t0:.0f}s)", flush=True)


def lgbm(out: Path, seasons: list[int], jobs: int) -> None:
    cfgs = {recipe: load_config(name, overrides={"params": {"n_jobs": jobs}}) for recipe, name in CONFIGS.items()}
    df = load_train(cfgs[CENTRED])
    for season in seasons:
        todo = [(r, s, p) for r in CONFIGS for s in SEEDS if not (p := out / f"{r}__{season}__s{s}.parquet").exists()]
        if not todo:
            continue
        fit, new = prepare_split(cfgs[CENTRED], *split(df, season))           # both recipes use the same features
        for recipe, seed, path in todo:
            t0 = time.time()
            pred = GbdtModel({**cfgs[recipe], "seed": seed}).fit(fit).predict(new)
            save(path, new, pred)
            print(f"{season} {recipe} seed {seed}: r {field_r(new, pred):.4f} ({time.time() - t0:.0f}s)", flush=True)


def zscore(env: pd.Series, score: np.ndarray) -> np.ndarray:
    g = pd.Series(np.asarray(score, float)).groupby(env.to_numpy())
    return ((np.asarray(score, float) - g.transform("mean")) / g.transform("std")).to_numpy()


def blend(env: pd.Series, trees: np.ndarray, genetic: np.ndarray, share: float) -> np.ndarray:
    """z-scores inside each field, share = weight of the genetic score. Without markers LightGBM decides alone."""
    trees, genetic = zscore(env, trees), zscore(env, genetic)
    return (1 - share) * trees + share * np.where(np.isnan(genetic), trees, genetic)


def load_season(season: int, out: Path, lgbm_dir: Path, settings: list[str]) -> pd.DataFrame:
    """One row per field and hybrid: yield, seed-averaged LightGBM predictions and all genetic scores."""
    def read(path):
        return pd.read_parquet(path).astype({"env": str, "hybrid": str}).set_index(KEYS)

    d = read(out / f"{TODAY}__{season}.parquet")[[Y]]
    for recipe in CONFIGS:
        paths = [p for s in SEEDS for f in (out, lgbm_dir) if (p := f / f"{recipe}__{season}__s{s}.parquet").exists()]
        if len(set(paths)) != len(SEEDS):
            raise SystemExit(f"{recipe} {season}: found {len(set(paths))} files, expected one per seed")
        d[recipe] = pd.concat([read(p)["pred"] for p in dict.fromkeys(paths)], axis=1).mean(axis=1)
        if d[recipe].isna().any():
            raise SystemExit(f"{recipe} {season}: the files hold other rows than the genetic model")
    for name in ["ridge", *settings]:
        d[name] = read(out / f"{name}__{season}.parquet")["pred"]
    return d.reset_index().assign(season=season)


def choose(r: pd.DataFrame, seasons: list[int]) -> tuple[str, float]:
    """(setting, share) with the best mean r on these seasons. r has one column per (setting, share) and one row per
    season. Today's setting stays unless another one gains more than MIN_GAIN."""
    best = r.loc[seasons].mean().unstack()                                    # settings x shares
    top = best.max(axis=1)
    name = top.idxmax() if top.max() > top[TODAY] + MIN_GAIN else TODAY
    return name, float(best.loc[name].idxmax())


def interval(x: np.ndarray, n: int = 10_000) -> tuple[float, float, float]:
    """Mean over fields and its 95% bootstrap interval."""
    draws = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(axis=1)
    return x.mean(), *np.percentile(draws, [2.5, 97.5])


def report(out: Path, lgbm_dir: Path) -> None:
    settings = [k for k in SETTINGS if all((out / f"{k}__{s}.parquet").exists() for s in SEASONS)]
    if TODAY not in settings:
        raise SystemExit("run the genetic model for all ten seasons first")
    d = pd.concat([load_season(s, out, lgbm_dir, settings) for s in SEASONS], ignore_index=True)
    code, envs = pd.factorize(d["env"])
    season = np.array([int(e[-4:]) for e in envs])
    size = np.bincount(code)

    def centre(x):
        return x - (np.bincount(code, x) / size)[code]

    y = centre(d[Y].to_numpy(float))
    y_size = np.bincount(code, y * y)

    def r_of(score):
        s = centre(np.asarray(score, float))
        return np.bincount(code, s * y) / np.sqrt(np.bincount(code, s * s) * y_size)

    def of_seasons(x, seasons):
        return x[np.isin(season, seasons)]

    trees, ridge = d[CENTRED].to_numpy(), d["ridge"].to_numpy()
    r = {(k, w): r_of(blend(d["env"], trees, d[k].to_numpy(), w)) for k in settings for w in SHARES}
    by_season = pd.DataFrame(r).groupby(season).mean()
    chosen = {s: choose(by_season, [o for o in SEASONS if o != s]) for s in SEASONS}
    new = np.array([r[chosen[s]][i] for i, s in enumerate(season)])
    old = r_of(blend(d["env"], trees, ridge, OLD_SHARE))
    table = {"ready recipe": r_of(d[READY]), "centred LightGBM": r[TODAY, 0.0],
             "marker ridge": r_of(blend(d["env"], trees, ridge, 1.0)), "70/30 blend": old,
             "genetic model alone": r[TODAY, 1.0], "new blend": new}

    print(f"{len(d)} rows, {len(envs)} fields, {len(settings)} settings. Genetic model alone: {TODAY}")
    print("rows without markers:", d[TODAY].isna().groupby(d["season"]).mean().round(3).to_dict())
    groups = {**{str(s): [s] for s in SEASONS}, "14-17": REBUILT, "19-24": FORWARD, "20,22,24": NEW_HYBRIDS}
    print(pd.DataFrame({g: {k: of_seasons(v, s).mean() for k, v in table.items()} for g, s in groups.items()})
          .round(3).to_string())
    print("chosen on the other seasons:", chosen)
    for other in ("70/30 blend", "ready recipe"):
        for name, group in (("2020, 2022, 2024", NEW_HYBRIDS), ("2019-2024", FORWARD), ("2014-2017", REBUILT)):
            gain = of_seasons(new - table[other], group)
            print("new blend minus {}, {}: {:+.4f} [{:+.4f}, {:+.4f}], {} fields".format(
                other, name, *interval(gain), len(gain)))

    change = {s: round(float(of_seasons(new - old, [s]).mean()), 4) for s in SEASONS}
    passed = interval(of_seasons(new - old, NEW_HYBRIDS))[1] > 0 and min(change.values()) >= -MAX_DROP
    print("change per season against 70/30:", change)
    print("RULE:", "PASSED, the new blend is the second file" if passed else "FAILED, the 70/30 blend stays")

    print("\nmean of the ten seasons with the best share, for every setting:")
    for k in settings:
        w = by_season[k].mean().idxmax()
        print(f"  {k:26} share {w}: {by_season[k][w].mean():.4f}, alone {by_season[k][1.0].mean():.4f}")
    name, share = choose(by_season, SEASONS)
    (out / "choice.json").write_text(json.dumps({"setting": name, "share": share, "passed": bool(passed)}))
    print(f"choice for 2026, made on all ten seasons: {name}, share {share}")


def to_yield(env: pd.Series, score: np.ndarray, first: pd.DataFrame) -> np.ndarray:
    """Score to Mg/ha: the average and the spread of every field come from the first submission file."""
    level = first.groupby("Env")["Yield_Mg_ha"].agg(["mean", "std"]).loc[env]
    return level["mean"].to_numpy() + level["std"].to_numpy() * zscore(env, score)


def final(out: Path, first: Path, jobs: int, despite_rule: bool = False) -> None:
    choice = json.loads((out / "choice.json").read_text())
    if not choice["passed"] and not despite_rule:
        raise SystemExit("the new blend failed the rule, so there is no file to make")
    if not choice["passed"]:
        print("NOTE: the new blend failed the rule. This file is an extra one and does not replace the 70/30 blend.")
    cfg = load_config(CONFIGS[CENTRED], overrides={"params": {"n_jobs": jobs}})
    markers, test, fit = load_markers(), load_test(cfg), final_fit_rows(load_train(cfg), cfg)
    genetic = GxeModel(**SETTINGS[choice["setting"]]).fit(markers, fit).predict(markers, test)
    print(f"genetic model: {len(fit)} rows, {fit['year'].min()}-{fit['year'].max()}, {choice}, "
          f"{np.isnan(genetic).sum()} test rows without markers", flush=True)
    fit, new = prepare_split(cfg, fit, test)
    trees = np.mean([GbdtModel({**cfg, "seed": s}).fit(fit).predict(new) for s in SEEDS], axis=0)
    score = blend(test["env"], trees, genetic, choice["share"])
    pred = to_yield(test["env"], score, pd.read_csv(first))
    test[KEYS].assign(trees=trees, genetic=genetic, blend=score, pred=pred).to_parquet(out / "pred_2026.parquet")
    make_submission(test, pred, "gxe", template=load_template())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "lgbm", "report", "final"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lgbm", type=Path, help="report: second folder with LightGBM files, from stage2_genetics.py")
    p.add_argument("--first", type=Path, help="final: submission file that gives each field's average and spread")
    p.add_argument("--seasons", type=int, nargs="+", choices=SEASONS, default=SEASONS)
    p.add_argument("--settings", choices=["today", "all"], default="all")
    p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--despite-rule", action="store_true", help="final: make an extra file although the rule failed")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "run":
        run(a.out, a.seasons, [TODAY] if a.settings == "today" else list(SETTINGS))
    elif a.command == "lgbm":
        lgbm(a.out, a.seasons, a.jobs)
    elif a.command == "report":
        report(a.out, a.lgbm or a.out)
    elif a.first is None:
        p.error("final needs --first")
    else:
        final(a.out, a.first, a.jobs, a.despite_rule)


if __name__ == "__main__":
    main()
