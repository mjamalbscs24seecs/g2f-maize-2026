"""Blend members. Each returns one score per row to predict, from training rows of earlier seasons only."""
import numpy as np
import pandas as pd

from autoresearch.lib.cache import cached
from autoresearch.lib.gxe2 import Gxe2
from g2f.features.genetic import prepare_split
from g2f.models.gbdt import GbdtModel
from g2f.models.genomic import env_deviation, load_markers

KEEP = ["env", "hybrid", "year", "n_plots", "yield_mg_ha"]


def _narrow(df, options):
    """Only the columns that the genetic model reads, so that the cache does not depend on others."""
    prefix = tuple(options.get("env_prefix", ("wx",))) if options.get("env_sim") else ()
    more = ["lat", "lon"] if options.get("link") == "distance" else []
    more += ["plot_var"] if options.get("replicate_noise") else []
    return df[[c for c in df.columns if c in KEEP + more or (prefix and c.startswith(prefix))]].reset_index(drop=True)


def _gxe(fit, new, options, seed):
    markers = load_markers()
    return Gxe2(**options).fit(markers, fit).predict(markers, new)


def gxe(fit, new, options):
    return cached(_gxe, [_narrow(fit, options), _narrow(new, options)], options)


def gxe_out_of_fold(fit, new, options, folds=5):
    """(score of the training rows by whole seasons, score of the new rows)."""
    out = np.full(len(fit), np.nan)
    for years in np.array_split(np.sort(fit["year"].unique()), folds):
        held = fit["year"].isin(years).to_numpy()
        out[held] = gxe(fit[~held], fit[held].drop(columns=["yield_mg_ha", "n_plots", "plot_var"], errors="ignore"), options)
    return out, gxe(fit, new, options)


def _ridge(fit, new, options, seed):
    a, b = prepare_split(options, fit, new, verbose=False)
    return [a["geno_gv"].to_numpy(), b["geno_gv"].to_numpy()]


def ridge(fit, new, cfg):
    narrow = {"genetic_score": cfg["genetic_score"], "target": cfg["target"]}
    return cached(_ridge, [_narrow(fit, {}), _narrow(new, {})], narrow)


class Trees(GbdtModel):
    def __init__(self, cfg, options):
        super().__init__(cfg)
        self.o = options

    def _weights(self, df):
        w = np.ones(len(df))
        if self.o.get("equal_fields"):
            w = w / df.groupby("env")["env"].transform("size").to_numpy(float)
        if self.o.get("plots"):
            w = w * np.sqrt(df["n_plots"].clip(lower=1).to_numpy(float))
        if self.o.get("half_life"):
            w = w * 0.5 ** ((df["year"].max() - df["year"].to_numpy()) / self.o["half_life"])
        return w / w.mean()

    def fit(self, df):
        self.num_cols, self.cat_cols = self._columns(df)
        self.categories = {c: sorted(df[c].dropna().astype(str).unique()) for c in self.cat_cols}
        df = df.dropna(subset=[self.target]).sort_values("env", kind="stable")
        x = self._x(df.assign(**{c: df[c].astype(str) for c in self.cat_cols}))
        y, extra = env_deviation(df, self.target) if self.centred else df[self.target], {}
        if self.o.get("scale"):
            y = y / df.groupby("env")[self.target].transform("std").clip(lower=1e-6)
        if self.o.get("residual"):
            y = y - df["gxe_oof"].fillna(0.0)
        if self.o.get("objective") == "rank":
            import lightgbm as lgb
            rank = y.groupby(df["env"]).rank(pct=True)
            y = np.minimum((rank * 31).astype(int), 30)
            extra = {"group": df.groupby("env", sort=False).size().to_numpy()}
            self.model = lgb.LGBMRanker(objective="rank_xendcg", random_state=self.cfg["seed"], verbose=-1,
                                        label_gain=list(range(31)), **self.params)
        elif self.o.get("model") == "catboost":
            from catboost import CatBoostRegressor
            self.model = CatBoostRegressor(iterations=1200, learning_rate=0.05, depth=7, l2_leaf_reg=5, verbose=0,
                                           random_seed=self.cfg["seed"], thread_count=self.params.get("n_jobs", 2),
                                           cat_features=self.cat_cols, allow_writing_files=False)
            x[self.cat_cols] = x[self.cat_cols].astype(str)
        elif self.o.get("model") == "extratrees":
            from sklearn.ensemble import ExtraTreesRegressor
            self.model = ExtraTreesRegressor(300, min_samples_leaf=5, max_features=0.3,
                                             n_jobs=self.params.get("n_jobs", 2), random_state=self.cfg["seed"])
            x = self._plain(x)
        else:
            self.model = self._build()
        self.model.fit(x, y, sample_weight=self._weights(df), **extra)
        return self

    def _columns(self, df):
        from g2f.data import feature_columns
        nums, cats = feature_columns(df, self.cfg)
        drop = tuple(self.o.get("drop", ()))
        nums = [c for c in nums if c not in ("gxe_oof", "plot_var") and not (drop and c.startswith(drop))]
        return nums, cats

    def _plain(self, x):
        x = x.copy()
        for c in self.cat_cols:
            x[c] = x[c].cat.codes
        return x.astype("float32").fillna(-999)

    def predict(self, df):
        x = self._x(df.assign(**{c: df[c].astype(str) for c in self.cat_cols}))
        if self.o.get("model") == "catboost":
            x[self.cat_cols] = x[self.cat_cols].astype(str)
        elif self.o.get("model") == "extratrees":
            x = self._plain(x)
        return self.model.predict(x)


def _trees(fit, new, options, seed):
    cfg = {**options["cfg"], "seed": seed, "target_mode": options.get("mode", "env_centered")}
    return Trees(cfg, options).fit(fit).predict(new)


def trees(fit, new, cfg, options, gxe_options, seed):
    a, b = ridge(fit, new, cfg)
    if options.get("score") == "gxe":
        a, b = gxe_out_of_fold(fit, new, gxe_options)
    fit, new = fit.assign(geno_gv=a), new.assign(geno_gv=b)
    if options.get("add_gxe"):
        a, b = gxe_out_of_fold(fit, new, gxe_options)
        fit, new = fit.assign(geno_gxe=a), new.assign(geno_gxe=b)
    if options.get("residual"):
        fit = fit.assign(gxe_oof=gxe_out_of_fold(fit, new, gxe_options)[0])
    if options.get("relative"):
        cols = [c for c in ["geno_gv", "geno_gxe", *(f"geno_pc_{i:02d}" for i in range(1, 11))] if c in fit]
        for f in (fit, new):
            g = f.groupby("env")[cols]
            f[[f"{c}_rel" for c in cols]] = (f[cols] - g.transform("mean")).to_numpy()
            f["geno_rank"] = f.groupby("env")[cols[0]].rank(pct=True)
    fit = fit.drop(columns="plot_var", errors="ignore")                # only the genetic model reads it
    keep = {k: cfg[k] for k in ("model", "params", "target", "cat_cols", "genetic_score")}
    fit, new = fit.reset_index(drop=True), new.reset_index(drop=True)
    out = cached(_trees, [fit, new], {**options, "cfg": keep}, seed)
    if options.get("residual"):                     # the trees learned what the genetic model missed: add it back
        out = out + np.nan_to_num(gxe(fit, new, gxe_options))
    return out
