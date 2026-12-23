"""Stage 2 (ma): which genetic recipe ranks hybrids best inside a field?

    python experiments/stage2_genetics.py run --out DIR [--features genetics|full] [--years 2021 2022 2023 2024]
                                              [--seeds 42 7 2026] [--recipes ...] [--jobs N]
    python experiments/stage2_genetics.py report --out DIR

run reads the training table under G2F_ROOT and saves one small parquet per (recipe, year, seed) in DIR. Start it
again after a disconnect: finished fits are skipped. report averages the seeds, chooses the recipe on 2021 and
2022 only, then applies the promotion rule on 2023 and 2024. 2025 is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from g2f.config import load_config  # noqa: E402
from g2f.data import load_train  # noqa: E402
from g2f.features.genetic import prepare_split  # noqa: E402
from g2f.features.parents import COLUMNS as PARENT_COLUMNS  # noqa: E402
from g2f.models.gbdt import GbdtModel  # noqa: E402
from g2f.paths import P  # noqa: E402
from g2f.splits import validation_split  # noqa: E402

ABSOLUTE, CENTRED = "absolute_pc50", "centred_pc50"          # the two references in the report
RECIPES = {                                                  # target_mode, n_geno_pcs, parent effects
    ABSOLUTE: ("absolute", 50, False),
    CENTRED: ("env_centered", 50, False),
    "centred_pc20": ("env_centered", 20, False),
    "centred_pc10": ("env_centered", 10, False),
    "centred_pc0": ("env_centered", 0, False),               # geno_gv only
    "centred_pc50_parents": ("env_centered", 50, True),
}
CHOICE_YEARS, CHECK_YEARS = [2021, 2022], [2023, 2024]
SEALED_FROM = 2025
MAX_YEAR_DROP = 0.005
ENV_COLUMNS = re.compile(r"^(wx|ec_|soil_|has_|lat$|lon$|irrigated$|plant_doy$)")
FILE = re.compile(r"(\w+?)__(\d{4})__s(\d+)\.parquet")


def pred_path(out: Path, recipe: str, year: int, seed: int) -> Path:
    return out / f"{recipe}__{year}__s{seed}.parquet"


def env_r(pred: pd.DataFrame) -> pd.Series:
    """Pearson r per environment, as in evaluate.within_env_r, but undefined environments stay as NaN."""
    def r(g):
        g = g.dropna()
        ok = len(g) > 2 and g["pred"].nunique() > 1 and g["yield_mg_ha"].nunique() > 1
        return np.corrcoef(g["pred"], g["yield_mg_ha"])[0, 1] if ok else np.nan
    return pd.Series({env: r(g) for env, g in pred.groupby("env")[["pred", "yield_mg_ha"]]}, dtype=float)


def data_fingerprint(df: pd.DataFrame) -> dict:
    """Hashes of the table's names and values and of the marker file, so a rebuilt table is never mixed in."""
    h = hashlib.sha256("|".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return {"table": h.hexdigest()[:16], "markers": hashlib.sha256(P.genotype_markers.read_bytes()).hexdigest()[:16]}


def check_settings(out: Path, settings: dict) -> None:
    """One DIR holds one experiment: refuse to add fits made from other data, features or parameters."""
    path = out / "settings.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != settings:
            raise SystemExit(f"{out} was made with other settings, use a new --out.\n  old {old}\n  new {settings}")
    path.write_text(json.dumps(settings, indent=1))


def run(out: Path, features: str, years: list[int], seeds: list[int], recipes: list[str], jobs: int) -> None:
    if max(years) >= SEALED_FROM:
        raise SystemExit(f"years must be before {SEALED_FROM}: the 2025 holdout is never scored here")
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config("lgbm_centred", overrides={"split": {"val_years": years}, "params": {"n_jobs": jobs},
                                                 "genetic_score": {"enabled": True},
                                                 "parent_effects": {"enabled": True}})
    df = load_train(cfg)
    df = df[df["year"] < SEALED_FROM]
    if features == "genetics":
        df = df.drop(columns=[c for c in df.columns if ENV_COLUMNS.match(c)])
    check_settings(out, {"features": features, "rows": len(df), "columns": df.shape[1], **data_fingerprint(df),
                         "recipes": {k: list(v) for k, v in RECIPES.items()},
                         "params": {k: v for k, v in cfg["params"].items() if k != "n_jobs"},
                         "genetic_score": cfg["genetic_score"], "parent_effects": cfg["parent_effects"]})

    total = len(years) * len(recipes) * len(seeds)
    todo = {y: [(r, s) for r in recipes for s in seeds if not pred_path(out, r, y, s).exists()] for y in years}
    done = total - sum(map(len, todo.values()))
    print(f"{total} fits, {done} already done | {features} features, {len(df)} rows, {jobs} threads", flush=True)
    for year in [y for y in years if todo[y]]:
        fit, val = prepare_split(cfg, *validation_split(df, cfg, year))      # genetic features once per year
        for recipe, seed in todo[year]:
            t0 = time.time()
            mode, n_pcs, parents = RECIPES[recipe]
            drop = [] if parents else PARENT_COLUMNS
            c = {**cfg, "target_mode": mode, "n_geno_pcs": n_pcs, "seed": seed}
            p = GbdtModel(c).fit(fit.drop(columns=drop)).predict(val.drop(columns=drop))
            pred = val[["env", "hybrid", "year", cfg["target"]]].assign(pred=p)
            path = pred_path(out, recipe, year, seed)
            pred.to_parquet(path.with_suffix(".tmp"), index=False)
            os.replace(path.with_suffix(".tmp"), path)                       # a killed run leaves no half file
            done += 1
            print(f"[{time.strftime('%H:%M:%S')}] {done}/{total} {recipe} {year} seed {seed}: "
                  f"r {env_r(pred).mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
    print("run finished", flush=True)


def load_env_r(out: Path) -> tuple[pd.DataFrame, list[int]]:
    """r of the seed-averaged prediction, one row per (year, env) and one column per recipe."""
    found = {(m[1], int(m[2]), int(m[3])): p for p in sorted(out.glob("*.parquet")) if (m := FILE.fullmatch(p.name))}
    if not found:
        raise SystemExit(f"no predictions in {out}")
    recipes = [r for r in RECIPES if any(k[0] == r for k in found)]
    years, seeds = (sorted({k[i] for k in found}) for i in (1, 2))
    missing = [pred_path(out, r, y, s).name for r in recipes for y in years for s in seeds if (r, y, s) not in found]
    if missing:
        raise SystemExit(f"incomplete: {len(missing)} fits missing, run again first: {', '.join(missing)}")
    if set(recipes) != set(RECIPES):
        print(f"note: recipes not run: {', '.join(r for r in RECIPES if r not in recipes)}")
    cols = {}
    for r in recipes:
        parts = []
        for y in years:
            runs = [pd.read_parquet(found[r, y, s]) for s in seeds]
            if any(not runs[0][["env", "hybrid"]].equals(d[["env", "hybrid"]]) for d in runs[1:]):
                raise SystemExit(f"{r} {y}: the seeds hold different rows")
            parts.append(env_r(runs[0].assign(pred=np.mean([d["pred"] for d in runs], axis=0))))
        cols[r] = pd.concat(parts, keys=years, names=["year", "env"])
    return pd.DataFrame(cols), seeds


def paired_interval(diff: pd.Series, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of the yearly mean differences, with a 95% bootstrap interval (environments resampled per year)."""
    rng = np.random.default_rng(seed)
    by_year = [g.to_numpy() for _, g in diff.dropna().groupby(level="year")]
    if not by_year:
        return (np.nan,) * 3
    boot = np.mean([d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1) for d in by_year], axis=0)
    return (float(np.mean([d.mean() for d in by_year])), *map(float, np.percentile(boot, [2.5, 97.5])))


def passes_rule(diff: pd.Series) -> tuple[bool, pd.Series]:
    """Promotion rule on paired differences: the mean of the years must rise and no year may fall by more than
    0.005. Both recipes are compared on the environments where both have an r."""
    delta = diff.groupby(level="year").mean()
    return bool(delta.mean(skipna=False) > 0 and (delta >= -MAX_YEAR_DROP).all()), delta


def choice_scores(er: pd.DataFrame) -> pd.Series:
    """Mean r on the choice years, on the environments where every recipe has an r. A recipe without any r in one
    of those years gets NaN and cannot be chosen."""
    er = er.loc[CHOICE_YEARS]
    ok = er.groupby(level="year").count().gt(0).all()
    common = er.loc[:, ok].dropna()
    return common.groupby(level="year").mean().reindex(CHOICE_YEARS).mean(skipna=False).reindex(er.columns)


def report(out: Path) -> None:
    er, seeds = load_env_r(out)
    settings = json.loads((out / "settings.json").read_text())
    r = er.groupby(level="year").mean()
    print(f"{settings['features']} features, predictions averaged over seeds {seeds}")
    print("\nMean within-environment r\n" + r.T.to_string(float_format="%.4f"))
    scored = er.notna().groupby(level="year").sum()
    print("\nEnvironments scored (all = " + ", ".join(f"{y}: {n}" for y, n in er.groupby(level="year").size().items())
          + ")\n" + scored.T.to_string())
    if er.isna().any(axis=None):
        print("WARNING: r is undefined in some environments (constant prediction or yield, or fewer than 3 rows). "
              "They are left out of the means above, so means with different counts are not comparable. "
              "The choice below uses only the environments that every recipe has.")
    if not set(CHOICE_YEARS) <= set(r.index):
        print(f"\nNo choice: needs {CHOICE_YEARS}")
        return
    choice = choice_scores(er)
    chosen = choice.idxmax()
    print(f"\nChoice on {CHOICE_YEARS} only (mean r)\n"
          + choice.sort_values(ascending=False).to_string(float_format="%.4f") + f"\nchosen: {chosen}")
    if not set(CHECK_YEARS) <= set(r.index):
        print(f"\nNo check: needs {CHECK_YEARS}")
        return

    check = er.loc[CHECK_YEARS]
    print(f"\nPaired differences on {CHECK_YEARS} (95% bootstrap interval over environments)")
    for old in [o for o in (ABSOLUTE, CENTRED) if o in r]:
        for new in [c for c in r if c != old]:
            diff = check[new] - check[old]
            mean, lo, hi = paired_interval(diff)
            ok, delta = passes_rule(diff)
            print(f"  {new} - {old}: {mean:+.4f} ({lo:+.4f} to {hi:+.4f}), "
                  + ", ".join(f"{y} {d:+.4f}" for y, d in delta.items())
                  + f", {diff.notna().sum()} of {len(diff)} environments | rule {'PASS' if ok else 'FAIL'}"
                  + (" <- chosen" if new == chosen else ""))
    if chosen == ABSOLUTE:
        print(f"\nVerdict: {ABSOLUTE} was chosen, so nothing changes")
    elif ABSOLUTE in r:
        ok = passes_rule(check[chosen] - check[ABSOLUTE])[0]
        print(f"\nVerdict: {chosen} {'passes' if ok else 'fails'} the promotion rule against {ABSOLUTE}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("run")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--features", choices=["genetics", "full"], default="genetics")
    a.add_argument("--years", type=int, nargs="+", default=CHOICE_YEARS + CHECK_YEARS)
    a.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 2026])
    a.add_argument("--recipes", nargs="+", choices=list(RECIPES), default=list(RECIPES))
    a.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    sub.add_parser("report").add_argument("--out", type=Path, required=True)
    args = vars(ap.parse_args(argv))
    {"run": run, "report": report}[args.pop("command")](**args)


if __name__ == "__main__":
    main()
