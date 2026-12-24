"""Stage 4: tune LightGBM and XGBoost on the field-centred target, then check them on unseen years. Owner: mc.

    python experiments/stage4_tuning.py tune --model lgbm --out DIR --trials 1     # times one trial
    python experiments/stage4_tuning.py tune --model lgbm --out DIR --trials 30    # continues up to 30
    python experiments/stage4_tuning.py tune --model xgb --out DIR --trials 30
    python experiments/stage4_tuning.py confirm --out DIR
    python experiments/stage4_tuning.py report --out DIR [--write-configs]

Data comes from G2F_ROOT. Tuning sees 2014-2022 only (score = mean within-env r of 2021 and 2022), so 2023 and
2024 are an honest check for the tuned models. The untuned parameters were tuned on 2023 and 2024 earlier, so
that check favours them, not the tuned ones. 2025 is never read. Every step resumes when it is run again.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from g2f.config import CONFIG_DIR, load_config  # noqa: E402
from g2f.data import feature_columns, load_train  # noqa: E402
from g2f.evaluate import rmse, within_env_r  # noqa: E402
from g2f.features.genetic import prepare_split  # noqa: E402
from g2f.models.gbdt import search_space, tune  # noqa: E402
from g2f.seed_average import SeedAverage  # noqa: E402
from g2f.splits import validation_split  # noqa: E402

TUNE_YEARS, CHECK_YEARS, HOLDOUT = [2021, 2022], [2023, 2024], 2025
ENVIRONMENT = r"^(?:wx|ec_|soil_|has_|lat$|lon$|irrigated$|plant_doy$)"
N_STARTUP = 10            # random first trials, the same number as Optuna's default
TOLERANCE = 0.005         # promotion rule: neither year may lose more than this
REFERENCE = "lgbm_centred"
UNTUNED_OF = {"lgbm_tuned": "lgbm_centred", "xgb_tuned": "xgb_centred"}     # did tuning help this model?
GENETIC_SCORE = {"enabled": True, "alphas": [1, 10, 100, 300, 1000, 3000, 10000, 30000], "oof_folds": 5}
UNTUNED = {               # configs/final.yaml on origin/model/sa-final-tuned-lgbm-gv
    "n_estimators": 900, "learning_rate": 0.02781230137250614, "num_leaves": 45, "min_child_samples": 128,
    "subsample": 0.6788330439794685, "subsample_freq": 1, "colsample_bytree": 0.8725905246016259,
    "reg_lambda": 0.021317953544205237, "reg_alpha": 0.017633072455559385}


def load(features: str, years: list[int]) -> pd.DataFrame:
    """Labelled rows up to the last requested year. "genetics" drops weather, soil, EC and location columns."""
    if max(years) >= HOLDOUT:
        raise ValueError(f"years {years}: {HOLDOUT} and later are never used here")
    cfg = load_config()
    df = load_train(cfg)
    df = df[(df["year"] <= max(years)) & df[cfg["target"]].notna()]
    if features == "genetics":
        df = df.drop(columns=df.columns[df.columns.str.contains(ENVIRONMENT)])
    nums, cats = feature_columns(df, cfg)
    print(f"{features}: {len(df)} rows {df.year.min()}-{df.year.max()}, {len(nums)} numeric features "
          f"(not genetic: {sum(not c.startswith('geno_') for c in nums)}) + {cats}")
    return df


def recipe(kind: str, params: dict, target_mode: str = "env_centered") -> dict:
    return {"model": kind, "target_mode": target_mode, "params": params, "genetic_score": GENETIC_SCORE}


# ---- tune ----

def study_location(out: Path, kind: str, features: str) -> dict:
    return {"storage": f"sqlite:///{(out / f'optuna_{kind}.db').as_posix()}",
            "study_name": f"{kind}_centred_{features}_y{'_'.join(map(str, TUNE_YEARS))}"}


def n_done(study, *states) -> int:
    return sum(t.state in states for t in study.trials)


def queue_startup_trials(study, kind: str, seed: int) -> None:
    """Put the random first trials in the database. gbdt.tune seeds a new sampler on every start, so without this
    a resumed study would draw the same random settings again. A trial lost in a disconnect is queued again."""
    from optuna.trial import TrialState
    have = [t.system_attrs.get("fixed_params", t.params) for t in study.trials
            if t.state in (TrialState.COMPLETE, TrialState.WAITING)]
    draws = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
    for _ in range(N_STARTUP):
        trial = draws.ask()
        search_space(trial, kind)
        if trial.params not in have:
            study.enqueue_trial(trial.params)


def run_tune(args) -> None:
    from optuna.trial import TrialState
    # n_jobs sits in cfg["params"], where the search space does not overwrite it. It is never saved.
    cfg = load_config(overrides={**recipe(args.model, {"n_jobs": args.jobs}), "split": {"val_years": TUNE_YEARS},
                                 "optuna": {"tune_years": TUNE_YEARS}})
    where = study_location(args.out, args.model, args.features)
    study = optuna.create_study(direction="maximize", load_if_exists=True, **where)
    queue_startup_trials(study, args.model, cfg["seed"])
    df = load(args.features, TUNE_YEARS)

    def tune_up_to(n_complete: int) -> None:      # gbdt.tune counts failed trials too, so add them on top
        tune(cfg, df, n_trials=n_complete + n_done(study, TrialState.FAIL, TrialState.PRUNED), **where)

    complete = n_done(study, TrialState.COMPLETE)
    if complete == 0:
        tune_up_to(1)
        complete = n_done(study, TrialState.COMPLETE)
        if complete == 0:
            raise RuntimeError("the first trial failed; see the Optuna message above")
    secs = [t.duration.total_seconds() for t in study.trials if t.state == TrialState.COMPLETE]
    left, mean = max(0, args.trials - complete), np.mean(secs)
    print(f"{args.model}: first trial {secs[0]:.0f}s, mean of {complete} trials {mean:.0f}s ({args.jobs} threads) | "
          f"projected {mean * 30 / 60:.0f} min for 30 trials; still to run now: {left}, {mean * left / 60:.0f} min")
    if left:
        tune_up_to(args.trials)
    print(f"{args.model}: {n_done(study, TrialState.COMPLETE)} complete trials, best {study.best_value:.4f}, "
          f"{study.best_params}")


def tuned_params(out: Path, kind: str, features: str) -> tuple[dict, int]:
    """Best parameters, with the constants of the search space (subsample_freq), and the number of trials."""
    if not (out / f"optuna_{kind}.db").exists():
        raise SystemExit(f"no {kind} study in {out}: run tune --model {kind} first")
    study = optuna.load_study(**study_location(out, kind, features))
    return (search_space(optuna.trial.FixedTrial(study.best_params), kind),
            n_done(study, optuna.trial.TrialState.COMPLETE))


# ---- confirm ----

def ridge_score(val: pd.DataFrame) -> pd.Series:
    """Marker ridge score alone. A hybrid without markers gets its field's mean score."""
    return val["geno_gv"].fillna(val.groupby("env")["geno_gv"].transform("mean")).fillna(0.0)


def run_confirm(args) -> None:
    (lgbm, n_lgbm), (xgb, n_xgb) = (tuned_params(args.out, k, args.features) for k in ("lgbm", "xgb"))
    candidates = {"lgbm_tuned": recipe("lgbm", lgbm), "xgb_tuned": recipe("xgb", xgb),
                  REFERENCE: recipe("lgbm", UNTUNED),
                  "xgb_centred": recipe("xgb", load_config("xgb_baseline")["params"]),
                  "lgbm_absolute": recipe("lgbm", UNTUNED, "absolute"),
                  "ridge": {"model": "ridge", "genetic_score": GENETIC_SCORE}}
    trials = {"lgbm_tuned": n_lgbm, "xgb_tuned": n_xgb}
    for name, rec in candidates.items():
        settings = {"features": args.features, "seeds": args.seeds, "recipe": rec}
        path = args.out / f"{name}.json"
        if not path.exists() and any((args.out / f"{name}_{y}.parquet").exists() for y in CHECK_YEARS):
            raise SystemExit(f"{name}_*.parquet has no {name}.json, so its settings are unknown. Delete those files.")
        if path.exists() and json.loads(path.read_text())["settings"] != settings:
            raise SystemExit(f"{path} holds other settings (features, seeds or parameters). Use a new --out, or "
                             f"delete {name}.json and {name}_*.parquet to score this candidate again.")
        path.write_text(json.dumps({"settings": settings, "trials": trials.get(name)}, indent=2))

    df = load(args.features, CHECK_YEARS)
    base = load_config(overrides={"genetic_score": GENETIC_SCORE, "seeds": args.seeds})
    for year in CHECK_YEARS:
        todo = [c for c in candidates if not (args.out / f"{c}_{year}.parquet").exists()]
        print(f"{year}: to do {todo}")
        if not todo:
            continue
        fit, val = prepare_split(base, *validation_split(df, base, year))      # the same split for all candidates
        for name in todo:
            t0 = time.time()
            if name == "ridge":
                pred = ridge_score(val)
            else:
                model = SeedAverage({**base, **candidates[name]}, params={"n_jobs": args.jobs}).fit(fit)
                pred = model.predict(val)
            out = val[["env", "hybrid", "year", base["target"]]].assign(pred=pred)
            tmp = args.out / f"{name}_{year}.tmp"
            out.to_parquet(tmp, index=False)
            os.replace(tmp, args.out / f"{name}_{year}.parquet")               # a disconnect leaves no half file
            print(f"  {name} {year}: r {within_env_r(out, base['target']):.4f} ({time.time() - t0:.0f}s)")


# ---- report ----

def paired(r: pd.DataFrame, name: str, reference: str = REFERENCE, n_boot: int = 10_000, seed: int = 42) -> dict:
    """Per-environment r of `name` minus the reference, on fields both score. The mean weights both years equally
    and the bootstrap resamples fields inside each year."""
    d = (r[name] - r[reference]).dropna()
    by_year = {y: d.xs(y, level="year").to_numpy() for y in CHECK_YEARS}
    rng = np.random.default_rng(seed)
    boot = np.mean([v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1) for v in by_year.values()], axis=0)
    diff = {y: float(v.mean()) for y, v in by_year.items()}
    mean = float(np.mean(list(diff.values())))
    return {**{f"d_{y}": diff[y] for y in CHECK_YEARS}, "d_mean": mean, "low": float(np.quantile(boot, 0.025)),
            "high": float(np.quantile(boot, 0.975)), "n_env": len(d),
            "passes": mean > 0 and min(diff.values()) >= -TOLERANCE}


def write_config(name: str, info: dict, scores: pd.DataFrame, diff: dict) -> None:
    """Write the tuned recipe if tuning beat the same model untuned. Otherwise XGBoost gets its untuned recipe, and
    LightGBM gets no file, because that would repeat configs/lgbm_centred.yaml."""
    untuned, path = UNTUNED_OF[name], CONFIG_DIR / f"{name}.yaml"
    chosen = name if diff["passes"] else untuned
    if chosen == REFERENCE:
        print(f"{name}: tuning did not beat {untuned}, no config written" +
              (f". {path} is from an earlier run: delete it" if path.exists() else ""))
        return
    s, score = info[name]["settings"], scores.loc[chosen]
    head = [f"Stage 4 candidate, written by experiments/stage4_tuning.py ({s['features']} features).",
            f"Tuned with {info[name]['trials']} Optuna trials on mean within-env r of "
            f"{TUNE_YEARS[0]} + {TUNE_YEARS[1]}.",
            f"Tuned minus untuned ({untuned}): {diff['d_mean']:+.4f} (95% interval {diff['low']:+.4f} to "
            f"{diff['high']:+.4f}, {diff['n_env']} fields).",
            "The params below are the " +
            ("tuned ones." if diff["passes"] else "UNTUNED ones: tuning failed the rule."),
            f"They score r 2023 {score.r_2023:.4f}, r 2024 {score.r_2024:.4f} with seeds {s['seeds']}."]
    body = {"seeds": s["seeds"], **info[chosen]["settings"]["recipe"]}
    path.write_text("".join(f"# {h}\n" for h in head) + yaml.safe_dump(body, sort_keys=False))
    print(f"wrote {path} ({'tuned' if diff['passes'] else 'UNTUNED'} params)")


def run_report(args) -> None:
    names = ["lgbm_tuned", "xgb_tuned", REFERENCE, "xgb_centred", "lgbm_absolute", "ridge"]
    ready = [n for n in names if all((args.out / f"{n}_{y}.parquet").exists() for y in CHECK_YEARS)]
    if REFERENCE not in ready:
        raise SystemExit(f"{REFERENCE} has no predictions for {CHECK_YEARS} in {args.out}: run confirm first")
    if missing := sorted(set(names) - set(ready)):
        print("NOT READY, left out:", missing)
    info = {n: json.loads((args.out / f"{n}.json").read_text()) for n in ready}
    if len({json.dumps([i["settings"]["features"], i["settings"]["seeds"]]) for i in info.values()}) > 1:
        raise SystemExit("the candidates were scored with different features or seeds")
    target, r, rows = load_config()["target"], {}, {}
    for n in ready:
        p = pd.concat([pd.read_parquet(args.out / f"{n}_{y}.parquet") for y in CHECK_YEARS], ignore_index=True)
        if set(p["year"]) != set(CHECK_YEARS):
            raise ValueError(f"{n}: unexpected years {sorted(set(p['year']))}")
        r[n] = pd.Series({k: within_env_r(g, target) for k, g in p.groupby(["year", "env"])})
        r[n].index.names = ["year", "env"]
        by_year, error = r[n].groupby("year"), {y: rmse(g[target], g["pred"]) for y, g in p.groupby("year")}
        rows[n] = {**{f"r_{y}": by_year.mean()[y] for y in CHECK_YEARS}, "r_mean": by_year.mean().mean(),
                   **{f"n_env_{y}": by_year.count()[y] for y in CHECK_YEARS},
                   **{f"rmse_{y}": np.nan if n == "ridge" else error[y] for y in CHECK_YEARS}}
    scores, r = pd.DataFrame(rows).T, pd.DataFrame(r)
    diffs = pd.DataFrame({n: paired(r, n) for n in ready if n != REFERENCE}).T
    s = info[REFERENCE]["settings"]
    print(f"\nFeatures {s['features']}, seeds {s['seeds']}, trials " +
          str({n: i["trials"] for n, i in info.items() if i["trials"]}))
    print("\nWithin-env r (RMSE is a diagnostic; the ridge score is not on the yield scale)")
    print(scores.astype({c: int for c in scores if c.startswith("n_env")}).round(4).to_string())
    if scores[[c for c in scores if c.startswith("n_env")]].nunique().max() > 1:
        print("WARNING: n_env differs, so the means above cover different fields. Use the paired differences below.")
    print(f"\nPaired difference from {REFERENCE} (untuned), 95% bootstrap interval of the mean")
    print(diffs.infer_objects().round(4).to_string())
    tuning = {n: paired(r, n, u) for n, u in UNTUNED_OF.items() if n in ready and u in ready}
    if tuning:
        print("\nDid tuning help? Tuned minus the same model untuned")
        print(pd.DataFrame(tuning).T.infer_objects().round(4).to_string())
    print(f"\npasses = mean rises and neither year falls by more than {TOLERANCE}")
    if args.write_configs:
        for n in UNTUNED_OF:
            if n in tuning:
                write_config(n, info, scores, tuning[n])
            else:
                print(f"{n}: no config written, predictions of {n} or {UNTUNED_OF[n]} are missing")


def main(argv=None) -> None:
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    steps = {n: sub.add_parser(n) for n in ("tune", "confirm", "report")}
    for p in steps.values():
        p.add_argument("--out", type=Path, required=True)
    for n in ("tune", "confirm"):
        steps[n].add_argument("--features", choices=["genetics", "full"], default="genetics")
        steps[n].add_argument("--jobs", type=int, default=os.cpu_count())
    steps["tune"].add_argument("--model", choices=["lgbm", "xgb"], required=True)
    steps["tune"].add_argument("--trials", type=int, default=30)
    steps["confirm"].add_argument("--seeds", type=int, nargs="+", default=[42, 7, 2026])
    steps["report"].add_argument("--write-configs", action="store_true")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    {"tune": run_tune, "confirm": run_confirm, "report": run_report}[args.step](args)


if __name__ == "__main__":
    main()
