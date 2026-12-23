"""Audit comparison of model recipes on real G2F yields, scored with the official metric. Does not change src/.

    python experiments/audit_eval.py run OUT.parquet 2020 2022      # G2F_ROOT must hold processed/*.parquet
    python experiments/audit_eval.py report OUT1.parquet OUT2.parquet

For each year Y every recipe is fitted on years < Y only. 2025 is refused.
"""
import copy
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from g2f.config import load_config  # noqa: E402
from g2f.data import load_train  # noqa: E402
from g2f.evaluate import within_env_r  # noqa: E402
from g2f.features.genetic import prepare_split  # noqa: E402
from g2f.models.gbdt import GbdtModel  # noqa: E402
from g2f.models.genomic import env_deviation  # noqa: E402

Y = "yield_mg_ha"
# final.yaml on origin/model/sa-final-tuned-lgbm-gv (tuned by the team on 2023 and 2024)
TUNED = {"n_estimators": 900, "learning_rate": 0.02781230137250614, "num_leaves": 45, "min_child_samples": 128,
         "subsample": 0.6788330439794685, "subsample_freq": 1, "colsample_bytree": 0.8725905246016259,
         "reg_lambda": 0.021317953544205237, "reg_alpha": 0.017633072455559385}
ENV_COLS = re.compile(r"^(wx|ec_|soil_|has_|lat$|lon$|irrigated$|plant_doy$)")
SEEDS = (42, 1, 2)


def lgbm(cfg, params, fit, val, centred, seed=42, drop=()):
    c = copy.deepcopy(cfg)
    c["params"], c["seed"] = {**params, "n_jobs": 4}, seed
    fit, val = fit.drop(columns=list(drop)), val.drop(columns=list(drop))
    if centred:
        fit = fit.assign(**{Y: env_deviation(fit, Y)})
    return GbdtModel(c).fit(fit).predict(val)


def parents(s):
    return s.str.split("/", n=1, expand=True).reindex(columns=[0, 1])


def simple_baselines(fit, val):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import OneHotEncoder
    dev = env_deviation(fit, Y)
    ohe = OneHotEncoder(handle_unknown="ignore")
    gca = Ridge(alpha=5.0).fit(ohe.fit_transform(parents(fit.hybrid).astype(str)), dev)
    p = gca.predict(ohe.transform(parents(val.hybrid).astype(str)))
    seen = val.hybrid.map(dev.groupby(fit.hybrid).mean())
    return {"parent effects": p, "hybrid mean, else parent effects": seen.fillna(pd.Series(p, index=val.index)).to_numpy()}


def run(out, years):
    cfg = load_config("lgbm_geno_gv")
    base = cfg["params"]
    df = load_train(cfg)
    df = df.drop(columns=[c for c in df if re.search(r"^ec_.*_\d+$", c)])       # per-soil-layer covariates
    env_cols = [c for c in df if ENV_COLS.match(c)]
    rows = []
    for year in years:
        assert year < 2025, "2025 is the holdout"
        fit0, val0 = df[df.year < year], df[df.year == year]
        fit, val = prepare_split(cfg, fit0, val0)
        info = val[["env", "hybrid", "year", Y]].copy()
        info["seen_hybrid"] = val.hybrid.isin(fit.hybrid)
        pf, pv = parents(fit.hybrid), parents(val.hybrid)
        known = set(pf[0]) | set(pf[1])
        info["parents_seen"] = pv[0].isin(known).astype(int) + pv[1].isin(known).astype(int)

        def add(name, p, seed=42):
            rows.append(info.assign(recipe=name, seed=seed, pred=np.asarray(p, float)))
            print(f"{time.strftime('%H:%M:%S')} {year} {name} [{seed}]: {within_env_r(rows[-1]):.4f}", flush=True)

        for k, p in simple_baselines(fit, val).items():
            add(k, p)
        add("marker ridge alone", val.geno_gv.fillna(0))
        gen = {"drop": env_cols}
        for s in SEEDS:
            add("genetics only: tuned+gv, absolute", lgbm(cfg, TUNED, fit, val, False, s, **gen), s)
            add("genetics only: tuned+gv, centred", lgbm(cfg, TUNED, fit, val, True, s, **gen), s)
        add("genetics only: tuned no gv, absolute", lgbm(cfg, TUNED, fit, val, False, drop=[*env_cols, "geno_gv"]))
        rng = np.random.default_rng(0)
        sf = fit0.assign(**{Y: fit0.groupby("env")[Y].transform(lambda s: rng.permutation(s.to_numpy()))})
        a, b = prepare_split(cfg, sf, val0, verbose=False)
        add("shuffled target", lgbm(cfg, TUNED, a, b, False, **gen))
        if val.has_weather.mean() > 0.5:
            for s in SEEDS:
                add("tuned+gv, absolute (team final)", lgbm(cfg, TUNED, fit, val, False, s), s)
                add("tuned+gv, centred", lgbm(cfg, TUNED, fit, val, True, s), s)
            add("baseline settings+gv, absolute", lgbm(cfg, base, fit, val, False))
            add("baseline settings no gv, absolute", lgbm(cfg, base, fit, val, False, drop=["geno_gv"]))
        pd.concat(rows, ignore_index=True).to_parquet(out)


def zscore(d):
    g = d.groupby("env").pred
    return (d.pred - g.transform("mean")) / g.transform("std").replace(0, np.nan)


def env_r(d):
    """Pearson r per recipe and env (columns recipe, env, r); NaN when it is undefined."""
    d = d[d.groupby(["recipe", "env"])[Y].transform("size") > 2]
    r = d.groupby(["recipe", "env"])[["pred", Y]].apply(
        lambda g: g.pred.corr(g[Y]) if g.pred.nunique() > 1 else np.nan)
    return r.rename("r").reset_index()


def report(files):
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    key = ["env", "hybrid", "year", Y, "seen_hybrid", "parents_seen"]
    avg = d.groupby([*key, "recipe"], as_index=False, observed=True).pred.mean()          # seed average
    ridge = avg[avg.recipe == "marker ridge alone"].assign(z=zscore)[["env", "hybrid", "z"]]
    for name in ("genetics only: tuned+gv, absolute", "genetics only: tuned+gv, centred",
                 "tuned+gv, absolute (team final)", "tuned+gv, centred"):
        m = avg[avg.recipe == name].assign(own=zscore).merge(ridge, on=["env", "hybrid"])
        avg = pd.concat([avg, m.assign(recipe=name + " + ridge", pred=(m.own + m.z) / 2)[[*key, "recipe", "pred"]]])
    env = env_r(avg)
    env["year"] = env.env.str[-4:].astype(int)
    print("mean within-env r (seeds averaged)")
    print(env.pivot_table(index="recipe", columns="year", values="r").round(4).to_string(na_rep="-"))
    print("\nscored envs:", env[env.recipe == "marker ridge alone"].groupby("year").r.count().to_dict())
    print("\nseed spread of single fits (sd of yearly mean r)")
    one = d.groupby(["recipe", "year", "seed"])[[*key[:2], Y, "pred"]].apply(lambda g: within_env_r(g)).unstack()
    print(one.std(axis=1).dropna().groupby("recipe").mean().round(4).to_string())

    w, rng = env.pivot(index="env", columns="recipe", values="r"), np.random.default_rng(0)
    full = "tuned+gv, absolute (team final)"
    gen = "genetics only: tuned+gv, absolute"
    pairs = [("tuned+gv, centred", full), (full + " + ridge", full), ("tuned+gv, centred + ridge", full),
             ("marker ridge alone", full), ("tuned+gv, centred + ridge", "marker ridge alone"),
             (full, "baseline settings+gv, absolute"),
             ("baseline settings+gv, absolute", "baseline settings no gv, absolute"), (full, gen),
             ("tuned+gv, centred", "genetics only: tuned+gv, centred"),
             ("genetics only: tuned+gv, centred", gen), (gen + " + ridge", gen),
             ("genetics only: tuned+gv, centred + ridge", gen), ("marker ridge alone", gen),
             (gen, "genetics only: tuned no gv, absolute"), ("marker ridge alone", "parent effects")]
    print("\npaired difference per env, bootstrap over envs (95% CI)")
    for a, b in pairs:
        x = (w[a] - w[b]).dropna()
        boot = rng.choice(x, (10000, len(x))).mean(1)
        yr = x.groupby(x.index.str[-4:]).mean().round(3).to_dict()
        print(f"{x.mean():+.4f} [{np.quantile(boot, .025):+.4f}, {np.quantile(boot, .975):+.4f}] n={len(x):3d} "
              f"| {a}  MINUS  {b} | {yr}")
    print("\nmean within-env r by subgroup (envs with > 10 such rows)")
    groups = {"seen hybrids": avg.seen_hybrid, "new hybrids": ~avg.seen_hybrid,
              "new, both parents seen": ~avg.seen_hybrid & (avg.parents_seen == 2),
              "new, one or no parent seen": ~avg.seen_hybrid & (avg.parents_seen < 2)}
    out = {}
    for g, mask in groups.items():
        s = avg[mask]
        s = s[s.groupby(["recipe", "env"]).pred.transform("size") > 10]
        out[g] = env_r(s).groupby("recipe").r.mean()
        out[g + " n_env"] = s.groupby("recipe").env.nunique()
    print(pd.DataFrame(out).round(3).to_string())


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    run(args[0], [int(y) for y in args[1:]]) if mode == "run" else report(args)
