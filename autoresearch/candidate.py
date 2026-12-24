"""The model of the search loop. A recipe (dict) says what is in it, so one experiment is one small change."""
import copy

import numpy as np
import pandas as pd

from autoresearch.lib import members
from autoresearch.lib.plots import adjusted_target, plot_variance
from g2f.blend import field_z

GXE = {"noise": 6.0, "state": 0.5, "season": 0.25, "field": 1.0, "link": "state"}
START = {"weights": {"gxe": 0.6, "trees": 0.4}, "gxe": GXE, "trees": {}, "adjust": False}          # new blend
BLEND_70_30 = {"weights": {"ridge": 0.3, "trees": 0.7}, "gxe": GXE, "trees": {}, "adjust": False}
TEAM_FINAL = {"weights": {"trees": 1.0}, "gxe": GXE, "trees": {"mode": "absolute"}, "adjust": False}


def change(recipe: dict, patch: dict) -> dict:
    """The recipe with a change. Inner dicts are merged; None removes a key."""
    out = copy.deepcopy(recipe)
    for k, v in patch.items():
        if v is None:
            out.pop(k, None)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = change(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _filled(score, env):
    """A hybrid without markers gets its field's mean score."""
    s = pd.Series(np.asarray(score, float))
    return s.fillna(s.groupby(np.asarray(env)).transform("mean")).fillna(0.0).to_numpy()


def fit_predict(fit, val_x, aux, cfg, seed):
    r, env = cfg["recipe"], val_x["env"].to_numpy()
    if r.get("adjust"):
        fit = adjusted_target(fit, aux, cfg["target"], **(r["adjust"] if isinstance(r["adjust"], dict) else {}))
    if r["gxe"].get("replicate_noise"):
        fit = plot_variance(fit, aux, cfg["target"])
    z = {}
    for name in r["weights"]:
        if name == "gxe":
            score = _filled(members.gxe(fit, val_x, r["gxe"]), env)
        elif name == "ridge":
            score = _filled(members.ridge(fit, val_x, cfg)[1], env)
        else:                                                       # "trees" or a third member with its own options
            score = members.trees(fit, val_x, cfg, r[name], r["gxe"], seed)
        z[name] = field_z(score, env)
    w = {k: np.full(len(val_x), float(v)) for k, v in r["weights"].items()}
    if r.get("new_shift"):                                          # more genetic weight on new hybrids
        new = ~val_x["hybrid"].isin(fit["hybrid"]).to_numpy()
        step = np.where(new, r["new_shift"], -r["new_shift"])
        w["gxe"], w["trees"] = w["gxe"] + step, w["trees"] - step
    return sum(w[k] * z[k] for k in z)
