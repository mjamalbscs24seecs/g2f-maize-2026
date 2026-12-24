"""GxeModel with optional parts. With no option it gives the same scores as g2f.models.gxe.GxeModel."""
import numpy as np
import pandas as pd

from g2f.models.genomic import env_deviation
from g2f.models.gxe import GxeModel, _median_distance


class Gxe2(GxeModel):
    """dominance: share of a heterozygosity kernel. env_sim: variance shared by fields with similar conditions
    (columns that start with env_prefix). half_life: years after which a row counts half. plots: more noise for
    means of few plots. equal_fields: every field gets the same total weight. scale: divide by the field's yield SD.
    linear: share of the additive kernel; the rest is Gaussian. simple_interaction: the general effect keeps the full
    kernel, effects of state, season, field and conditions use the additive one. tester: variance of an effect shared
    only by hybrids with the same second parent. replicate_noise: noise per field from its replicate plots (column
    plot_var of the training rows)."""

    def __init__(self, dominance=0.0, env_sim=0.0, env_prefix=("wx",), half_life=None, plots=False,
                 equal_fields=False, scale=False, linear=0.5, simple_interaction=False, tester=0.0,
                 replicate_noise=False, **kw):
        super().__init__(**kw)
        self.dominance, self.env_sim, self.env_prefix = dominance, env_sim, tuple(env_prefix)
        self.half_life, self.plots, self.equal_fields, self.scale = half_life, plots, equal_fields, scale
        self.linear, self.simple_interaction, self.tester = linear, simple_interaction, tester
        self.replicate_noise = replicate_noise

    def fit(self, markers, df, target="yield_mg_ha"):
        df = df[df["hybrid"].isin(markers.index)].dropna(subset=[target])
        df = df.assign(env=df["env"].astype(str), hybrid=df["hybrid"].astype(str), y=env_deviation(df, target))
        if self.scale:
            sd = df.groupby("env")["y"].transform("std").clip(lower=1e-6)
            df["y"] = df["y"] / sd * float(sd.median())
            if self.replicate_noise:
                df["plot_var"] = df["plot_var"] / sd ** 2
        d = df.groupby(["env", "hybrid"]).agg(y=("y", "mean"), year=("year", "first"),
                                              n=("n_plots", "first"),
                                              **({"v": ("plot_var", "first")} if self.replicate_noise else {})
                                              ).reset_index()
        row, hybrids = pd.factorize(d["hybrid"], sort=True)
        col, envs = pd.factorize(d["env"], sort=True)
        m = markers.to_numpy("float32")
        self.centre_ = m.mean(axis=0)
        x = m - self.centre_
        self.scale_ = float(np.einsum("ij,ij->i", x, x).mean())
        self.width_ = _median_distance(x)
        if self.dominance:
            het = 4 * m * (1 - m)
            self.het_centre_ = het.mean(axis=0)
            het -= self.het_centre_
            self.het_scale_ = float(np.einsum("ij,ij->i", het, het).mean())
        self.x_ = markers.loc[hybrids].to_numpy("float32") - self.centre_
        self.sq_ = np.einsum("ij,ij->i", self.x_, self.x_)
        self.fields_ = self._fields(df).loc[envs]
        year = self.fields_["year"].to_numpy()
        self.testers_ = pd.Series(hybrids).str.split("/").str[-1].to_numpy()
        between = (self.state * self._link(self.fields_, self.fields_)
                   + self.season * (year[:, None] == year) + self.field * np.eye(len(envs)))
        if self.env_sim:
            c = self._conditions(df).loc[envs]
            self.c_mean_, self.c_sd_ = c.mean(), c.std().replace(0, np.nan)
            self.c_ = self._standard(c)
            sq = ((self.c_[:, None] - self.c_[None]) ** 2).mean(axis=2)
            self.c_width_ = float(np.median(sq[np.triu_indices(len(sq), 1)]))
            between = between + self.env_sim * np.exp(-sq / self.c_width_)
        noise = np.full(len(d), self.noise, "float64")
        if self.half_life:
            noise /= 0.5 ** ((d["year"].max() - d["year"].to_numpy()) / self.half_life)
        if self.plots:
            few = 1 / d["n"].clip(lower=1).to_numpy(float)
            noise *= 0.5 + 0.5 * few / few.mean()
        if self.equal_fields:
            size = np.bincount(col)[col]
            noise *= size / np.median(np.bincount(col))
        if self.replicate_noise:
            v = d["v"].fillna(d["v"].median()).to_numpy()
            noise *= np.clip(v / np.median(v), 0.25, 4)
        self.weights_, self.steps_ = _solve_terms(self._terms(self.x_, self.testers_, between), row, col,
                                                  d["y"].to_numpy("float32"), noise.astype("float32"), self.tol)
        return self

    def predict(self, markers, df):
        out = np.full(len(df), np.nan)
        known = df["hybrid"].isin(markers.index).to_numpy()
        if known.any():
            d = df[known].assign(env=df["env"][known].astype(str))
            row, hybrids = pd.factorize(d["hybrid"].astype(str))
            col, envs = pd.factorize(d["env"])
            between = self.state * self._link(self.fields_, self._fields(d).loc[envs])
            if self.env_sim:
                c = self._standard(self._conditions(d).loc[envs])
                between = between + self.env_sim * np.exp(
                    -((self.c_[:, None] - c[None]) ** 2).mean(axis=2) / self.c_width_)
            testers = pd.Series(hybrids).str.split("/").str[-1].to_numpy()
            x = markers.loc[hybrids].to_numpy("float32") - self.centre_
            out[known] = sum(a @ (self.weights_ @ b) for a, b in self._terms(x, testers, between))[row, col]
        return out

    def _terms(self, x, testers, between):
        """[(similarity of hybrids, similarity of fields)]: the covariance is the sum of their products."""
        k, one = self._similarity(x), np.ones(between.shape, "float32")
        between = between.astype("float32")
        if self.simple_interaction:
            terms = [(k, one), (x @ self.x_.T / self.scale_, between)]
        else:
            terms = [(k, one + between)]
        if self.tester:
            terms.append((k * (testers[:, None] == self.testers_), self.tester * one))
        return terms

    def _conditions(self, df):
        cols = [c for c in df.columns if c.startswith(self.env_prefix) and pd.api.types.is_numeric_dtype(df[c])]
        return df.groupby("env")[cols].first().astype(float)

    def _standard(self, c):
        return ((c - self.c_mean_) / self.c_sd_).fillna(0.0).clip(-4, 4).to_numpy("float32")

    def _similarity(self, x, block=500):
        out = np.empty((len(x), len(self.x_)), dtype="float32")
        het = self._het(self.x_) if self.dominance else None
        for i in range(0, len(x), block):
            b = x[i:i + block]
            product = b @ self.x_.T
            distance = np.einsum("ij,ij->i", b, b)[:, None] + self.sq_ - 2 * product
            k = self.linear * product / self.scale_ + (1 - self.linear) * np.exp(-distance / self.width_)
            if self.dominance:
                k = (1 - self.dominance) * k + self.dominance * (self._het(b) @ het.T) / self.het_scale_
            out[i:i + block] = k
        return out

    def _het(self, x):
        m = x + self.centre_
        return 4 * m * (1 - m) - self.het_centre_


def _solve_terms(terms, row, col, y, noise, tol, max_steps=500):
    """As g2f.models.gxe._solve, for a sum of products and one noise value per row."""
    grid = np.zeros((terms[0][0].shape[1], terms[0][1].shape[0]), dtype="float32")

    def multiply(v):
        grid[row, col] = v
        return sum(a @ (grid @ b) for a, b in terms)[row, col] + noise * v

    w, rest, step = np.zeros_like(y), y.copy(), y.copy()
    size = start = float(rest @ rest)
    steps = 0
    while size > tol ** 2 * start and steps < max_steps:
        product = multiply(step)
        length = size / float(step @ product)
        w += length * step
        rest -= length * product
        new = float(rest @ rest)
        step = rest + new / size * step
        size, steps = new, steps + 1
    grid[row, col] = w
    return grid, steps
