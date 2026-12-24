"""Field trend removed from plot yields. Uses the plots of training seasons only."""
import numpy as np
import pandas as pd


def _effect(resid, key, shrink):
    g = resid.groupby(key)
    return g.transform("sum") / (g.transform("count") + shrink)


def adjusted_target(fit: pd.DataFrame, plots: pd.DataFrame, target: str, shrink=4.0, rounds=10) -> pd.DataFrame:
    """Replace the target by the mean of plot yields minus replicate, block, range and pass effects of the field.

    Hybrid and position effects are estimated in turns, both shrunk, so a plot's own yield moves its position
    effect little. Fields without positions keep their plot means."""
    p = plots.rename(columns=str.lower).dropna(subset=[target]).copy()
    p["env"], p["hybrid"] = p["env"].astype(str), p["hybrid"].astype(str)
    y = p[target] - p.groupby("env")[target].transform("mean")
    keys = []
    for cols in (["replicate"], ["replicate", "block"], ["range"], ["pass"]):
        if set(cols) <= set(p.columns):
            k = p["env"].str.cat([p[c].astype(str) for c in cols], sep="|")
            keys.append(k.where(p[cols].notna().all(axis=1)))
    hybrid = p["env"] + "|" + p["hybrid"]
    place = [pd.Series(0.0, index=p.index) for _ in keys]
    gene = pd.Series(0.0, index=p.index)
    for _ in range(rounds):
        gene = _effect(y - sum(place), hybrid, 1.0)
        for i, k in enumerate(keys):
            rest = y - gene - sum(place[j] for j in range(len(keys)) if j != i)
            place[i] = _effect(rest, k, shrink).fillna(0.0)
    p["clean"] = p[target] - sum(place)
    clean = p.groupby(["env", "hybrid"])["clean"].mean()
    index = pd.MultiIndex.from_arrays([fit["env"].astype(str), fit["hybrid"].astype(str)])
    new = clean.reindex(index).to_numpy()
    return fit.assign(**{target: np.where(np.isfinite(new), new, fit[target].to_numpy(float))})


def plot_variance(fit: pd.DataFrame, plots: pd.DataFrame, target: str) -> pd.DataFrame:
    """Adds plot_var: variance between plots of the same hybrid, pooled per field. Missing without replicates."""
    p = plots.rename(columns=str.lower).dropna(subset=[target])
    g = p.groupby([p["env"].astype(str), p["hybrid"].astype(str)])[target]
    s = pd.DataFrame({"ss": g.var() * (g.size() - 1), "df": g.size() - 1}).groupby(level=0).sum()
    v = (s["ss"] / s["df"].where(s["df"] >= 20)).rename("plot_var")
    return fit.assign(plot_var=fit["env"].astype(str).map(v).to_numpy(float))
