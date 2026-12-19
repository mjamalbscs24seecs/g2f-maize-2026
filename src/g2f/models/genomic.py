"""Ridge regression on all genotype markers (rrBLUP-style genomic prediction). Owner: Member 2 (ma).

    markers = load_markers()                                   # hybrid x 2,425 markers (0 / 0.5 / 1)
    mr = MarkerRidge().fit(markers, fit_df["hybrid"], env_deviation(fit_df, "yield_mg_ha"))
    gv = mr.predict(markers, val_df["hybrid"])                 # NaN for hybrids without markers

The target is each row's yield minus its environment's mean yield (the within-environment deviation),
averaged per hybrid. That is what the competition scores (ranking hybrids inside a field), and it removes
the field effect, which markers cannot explain. rrBLUP is ridge regression on markers with one shared
shrinkage for every marker; alpha (lambda = sigma_e^2 / sigma_u^2 in rrBLUP terms) is chosen by
leave-one-out cross-validation over cfg alphas.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import P

DEFAULT_ALPHAS = (1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0)


@lru_cache(maxsize=2)
def _read_markers(path: str) -> pd.DataFrame:
    m = pd.read_parquet(path)
    key = "Hybrid" if "Hybrid" in m.columns else "hybrid"
    m = m.set_index(key)
    m.index.name = "hybrid"
    return m.astype("float32")


def load_markers(path: Path | None = None) -> pd.DataFrame:
    """processed/genotype_markers.parquet (saved by notebook 00), indexed by hybrid. Cached per path."""
    return _read_markers(str(path or P.genotype_markers))


def env_deviation(df: pd.DataFrame, target: str) -> pd.Series:
    """Yield minus the mean yield of the same environment (rows without a target give NaN)."""
    return df[target] - df.groupby("env")[target].transform("mean")


def hybrid_means(hybrids: pd.Series, y: pd.Series) -> pd.DataFrame:
    """Mean deviation and number of rows per hybrid."""
    d = pd.DataFrame({"hybrid": hybrids.values, "y": y.values}).dropna()
    return d.groupby("hybrid")["y"].agg(["mean", "count"])


class MarkerRidge:
    """Ridge on markers -> genetic value. alpha=None picks it by leave-one-out CV over `alphas`."""

    def __init__(self, alpha: float | None = None, alphas=DEFAULT_ALPHAS):
        self.alpha = alpha
        self.alphas = tuple(alphas)

    def fit(self, markers: pd.DataFrame, hybrids: pd.Series, y: pd.Series) -> MarkerRidge:
        from sklearn.linear_model import Ridge, RidgeCV

        h = hybrid_means(hybrids, y)
        h = h[h.index.isin(markers.index)]
        if len(h) < 10:
            raise ValueError(f"only {len(h)} training hybrids have markers; cannot fit MarkerRidge")
        x = markers.loc[h.index].to_numpy(np.float64)
        w = h["count"].to_numpy(float)            # hybrids seen in more fields have a more reliable mean
        if self.alpha is None:
            cv = RidgeCV(alphas=list(self.alphas)).fit(x, h["mean"].to_numpy(), sample_weight=w)
            self.alpha_ = float(cv.alpha_)
            self.model = cv
        else:
            self.alpha_ = float(self.alpha)
            self.model = Ridge(alpha=self.alpha_).fit(x, h["mean"].to_numpy(), sample_weight=w)
        self.n_hybrids_ = len(h)
        return self

    def predict(self, markers: pd.DataFrame, hybrids: pd.Series) -> np.ndarray:
        """Genetic value per row of `hybrids`; NaN where the hybrid has no markers."""
        uniq = pd.Index(pd.unique(hybrids.dropna()))
        known = uniq[uniq.isin(markers.index)]
        gv = pd.Series(np.nan, index=uniq, dtype=float)
        if len(known):
            gv.loc[known] = self.model.predict(markers.loc[known].to_numpy(np.float64))
        return hybrids.map(gv).to_numpy(float)
