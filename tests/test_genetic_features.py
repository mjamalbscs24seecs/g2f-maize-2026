"""Genetic feature options: number of genetic PCs and parent effects."""
import numpy as np
import pandas as pd
import pytest
from test_smoke import geno_root, root  # noqa: F401  (fixtures)

from g2f.config import load_config
from g2f.data import feature_columns, load_train
from g2f.features.genetic import prepare_split
from g2f.features.parents import add_parent_effects

PARENTS = {"parent_effects": {"enabled": True, "oof_folds": 5}}
COLS = ["geno_p1_mean", "geno_p2_mean"]


@pytest.fixture()
def cfg():
    return load_config("lgbm_baseline", overrides=PARENTS)


@pytest.fixture()
def split(root, cfg):  # noqa: F811
    df = load_train(cfg)
    return df[df.year < 2024], df[df.year == 2024]


@pytest.mark.parametrize("n, kept", [(10, 10), (20, 20), (0, 0), (None, 50)])
def test_pc_limit(n, kept):
    df = pd.DataFrame(np.zeros((3, 50)), columns=[f"geno_pc_{i:02d}" for i in range(1, 51)]).assign(geno_gv=0.0)
    cfg = {"cat_cols": [], **({} if n is None else {"n_geno_pcs": n})}
    nums, _ = feature_columns(df, cfg)
    assert [c for c in nums if c.startswith("geno_pc_")] == [f"geno_pc_{i:02d}" for i in range(1, kept + 1)]
    assert "geno_gv" in nums


def test_parent_mean_by_hand(cfg):
    fit = pd.DataFrame({"env": ["A_2014"] * 2 + ["B_2015"] * 2, "year": [2014] * 2 + [2015] * 2,
                        "hybrid": ["X/T", "Y/T", "X/T", "Z/T"], "yield_mg_ha": [10., 8., 7., 5.]})
    new = pd.DataFrame({"hybrid": ["X/Q", "NOSLASH", "T/Y", None], "env": "C_2016", "year": 2016})
    f, out = add_parent_effects(cfg, fit, new)
    np.testing.assert_allclose(out[COLS], [[1, np.nan], [np.nan, np.nan], [0, -1], [np.nan, np.nan]])
    # fit rows see the other year only: X is +1 there, T is 0, Y and Z are unknown
    np.testing.assert_allclose(f[COLS], [[1, 0], [np.nan, 0], [1, 0], [np.nan, 0]])
    assert "geno_p1_mean" not in fit.columns and "geno_p1_mean" not in new.columns


def test_self_cross_counts_once(cfg):
    fit = pd.DataFrame({"env": "A_2014", "year": 2014, "hybrid": ["X/X", "X/T", "Y/T"], "yield_mg_ha": [10., 7., 7.]})
    out = add_parent_effects(cfg, fit, pd.DataFrame({"hybrid": ["X/Q"]}))[1]
    assert out.geno_p1_mean[0] == 0.5                    # (2 - 1) / 2, not (2 + 2 - 1) / 3


def test_missing_yield_does_not_spoil_a_parent(cfg):
    fit = pd.DataFrame({"env": "A_2014", "year": 2014, "hybrid": ["X/T", "Y/T", "X/U"],
                        "yield_mg_ha": [10., 8., np.nan]})
    f, out = add_parent_effects(cfg, fit, fit.assign(year=2015))
    np.testing.assert_allclose(out[COLS], [[1, 0], [-1, 0], [1, np.nan]])
    assert f[COLS].isna().all(axis=None)                 # one fit year: no other year can score it


def test_a_year_never_scores_itself(cfg, split):
    fit, val = split
    rng = np.random.default_rng(0)
    is16 = (fit.year == 2016).to_numpy()
    moved = fit.assign(yield_mg_ha=np.where(is16, rng.normal(50, 20, len(fit)), fit.yield_mg_ha))
    a, b = (add_parent_effects(cfg, d)[0][COLS] for d in (fit, moved))
    assert a.notna().all(axis=None)
    np.testing.assert_allclose(a[is16], b[is16])
    assert not np.allclose(a[~is16], b[~is16])
    # the predicted year's own yields are never read
    v1, v2 = (add_parent_effects(cfg, fit, v)[1][COLS] for v in (val, val.assign(yield_mg_ha=np.nan)))
    np.testing.assert_allclose(v1, v2)


def test_repeated_index_keeps_rows_aligned(cfg, split):
    fit, val = split
    for a, b in zip(add_parent_effects(cfg, fit, val),
                    add_parent_effects(cfg, *(d.set_axis(np.zeros(len(d), int)) for d in (fit, val)))):
        np.testing.assert_allclose(a[COLS], b[COLS])


def test_prepare_split_adds_parents_only_when_enabled(geno_root, cfg, split):  # noqa: F811
    fit, val = split
    f, v = prepare_split(cfg, fit, val)
    assert set(COLS) <= set(feature_columns(f, cfg)[0]) and "geno_gv" not in f and v[COLS].notna().all(axis=None)
    both, _ = prepare_split(load_config("lgbm_geno_gv", overrides=PARENTS), fit, val, verbose=False)
    assert {"geno_gv", *COLS} <= set(both.columns)
    off = load_config("lgbm_baseline", overrides={"parent_effects": {"enabled": False}})
    assert prepare_split(off, fit, val)[0] is fit
