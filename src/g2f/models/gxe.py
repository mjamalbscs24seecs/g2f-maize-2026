"""Genetic model with gene combinations and state effects: a Gaussian process on the markers. Owner: Member 2 (ma).

    markers = load_markers()
    model = GxeModel().fit(markers, fit_df)          # env, hybrid and the target; earlier seasons only
    score = model.predict(markers, val_df)           # one score per row, NaN for hybrids without markers

Yield minus the field's mean = general + state + season + field effect of the hybrid + noise. Hybrids with similar
DNA share every effect. Similarity is half marker similarity added up, as in MarkerRidge, and half a Gaussian
kernel, which also captures gene combinations. A new season uses only the general and the state effect. The season
and field effects keep one good result from counting as a hybrid that is good everywhere.

The score ranks hybrids inside a field. It is not a yield in Mg/ha.

Two training rows have the covariance (similarity of the hybrids) x (similarity of the fields). Conjugate gradients
use this product on a hybrids x fields matrix, so the full rows x rows matrix is never built.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .genomic import env_deviation

REACH_KM = 300.0          # link="distance": fields this far apart share exp(-1) = 37% of the state effect
EARTH_KM = 6371.0


class GxeModel:
    """state, season, field and noise are variances; the general effect has variance 1.

    link="state": fields of one state share the state effect fully, other fields not at all.
    link="distance": they share it by distance. Needs lat and lon; a field without them falls back to its state.
    """

    def __init__(self, state: float = 0.5, season: float = 0.25, field: float = 1.0, noise: float = 6.0,
                 link: str = "state", tol: float = 1e-3):
        if link not in ("state", "distance"):
            raise ValueError(f"link must be state or distance, got {link}")
        self.state, self.season, self.field, self.noise = state, season, field, noise
        self.link, self.tol = link, tol

    def fit(self, markers: pd.DataFrame, df: pd.DataFrame, target: str = "yield_mg_ha") -> GxeModel:
        df = df[df["hybrid"].isin(markers.index)].dropna(subset=[target])
        if df.empty:
            raise ValueError("no training row has both a yield and markers")
        df = df.assign(env=df["env"].astype(str), hybrid=df["hybrid"].astype(str), y=env_deviation(df, target))
        d = df.groupby(["env", "hybrid"])["y"].mean().reset_index()
        row, hybrids = pd.factorize(d["hybrid"], sort=True)
        col, envs = pd.factorize(d["env"], sort=True)

        # Centre, scale and width come from every hybrid in the marker table, also new ones: DNA only, no yields.
        self.centre_ = markers.to_numpy("float32").mean(axis=0)
        x = markers.to_numpy("float32") - self.centre_
        self.scale_ = float(np.einsum("ij,ij->i", x, x).mean())
        self.width_ = _median_distance(x)
        self.x_ = markers.loc[hybrids].to_numpy("float32") - self.centre_
        self.sq_ = np.einsum("ij,ij->i", self.x_, self.x_)
        self.fields_ = self._fields(df).loc[envs]

        year = self.fields_["year"].to_numpy()
        between = (1 + self.state * self._link(self.fields_, self.fields_)
                   + self.season * (year[:, None] == year) + self.field * np.eye(len(envs)))
        self.weights_, self.steps_ = _solve(self._similarity(self.x_), between.astype("float32"), row, col,
                                            d["y"].to_numpy("float32"), self.noise, self.tol)
        return self

    def predict(self, markers: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
        """Score per row of df for a season that is not in the training data. Uses env and hybrid (and lat, lon)."""
        out = np.full(len(df), np.nan)
        known = df["hybrid"].isin(markers.index).to_numpy()
        if known.any():
            d = df[known].assign(env=df["env"][known].astype(str))
            row, hybrids = pd.factorize(d["hybrid"].astype(str))
            col, envs = pd.factorize(d["env"])
            between = 1 + self.state * self._link(self.fields_, self._fields(d).loc[envs])
            similarity = self._similarity(markers.loc[hybrids].to_numpy("float32") - self.centre_)
            out[known] = (similarity @ (self.weights_ @ between.astype("float32")))[row, col]
        return out

    def _similarity(self, x: np.ndarray, block: int = 500) -> np.ndarray:
        """Similarity of the centred marker rows x with every training hybrid, in blocks to save memory."""
        out = np.empty((len(x), len(self.x_)), dtype="float32")
        for i in range(0, len(x), block):
            b = x[i:i + block]
            product = b @ self.x_.T
            distance = np.einsum("ij,ij->i", b, b)[:, None] + self.sq_ - 2 * product
            out[i:i + block] = 0.5 * product / self.scale_ + 0.5 * np.exp(-distance / self.width_)
        return out

    def _fields(self, df: pd.DataFrame) -> pd.DataFrame:
        """One row per environment: state and year from its name (IAH1_2022), and its place if the link needs it."""
        f = df.groupby("env")[["lat", "lon"] if self.link == "distance" else []].first()
        return f.assign(state=f.index.str[:2], year=f.index.str[-4:])

    def _link(self, a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
        """How much two fields share the state effect, 0 to 1."""
        same = (a["state"].to_numpy()[:, None] == b["state"].to_numpy()).astype(float)
        if self.link == "state":
            return same
        distance = np.sqrt(sum((p[:, None] - q) ** 2 for p, q in zip(_position(a), _position(b))))
        return np.where(np.isnan(distance), same, np.exp(-distance / REACH_KM))


def _position(fields: pd.DataFrame) -> np.ndarray:
    """x, y, z in km, so that straight-line distances keep the covariance valid."""
    lat, lon = np.radians(fields["lat"].to_numpy(float)), np.radians(fields["lon"].to_numpy(float))
    return EARTH_KM * np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _median_distance(x: np.ndarray, most: int = 1000) -> float:
    """Median squared marker distance between two different hybrids, from at most 1,000 evenly spaced hybrids."""
    x = x[np.linspace(0, len(x) - 1, min(len(x), most)).astype(int)]
    sq = np.einsum("ij,ij->i", x, x)
    return float(np.median((sq[:, None] + sq - 2 * x @ x.T)[np.triu_indices(len(x), 1)]))


def _solve(hybrids: np.ndarray, fields: np.ndarray, row: np.ndarray, col: np.ndarray, y: np.ndarray,
           noise: float, tol: float, max_steps: int = 500) -> tuple[np.ndarray, int]:
    """Weights w with (hybrids[row, row] * fields[col, col] + noise * I) w = y, as a hybrids x fields matrix."""
    grid = np.zeros((len(hybrids), len(fields)), dtype="float32")

    def multiply(v):
        grid[row, col] = v
        return (hybrids @ (grid @ fields))[row, col] + noise * v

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
