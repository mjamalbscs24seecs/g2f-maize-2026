"""The blend of LightGBM and the marker ridge score."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_smoke import geno_root, root  # noqa: F401  (fixtures)

from g2f.blend import RidgeBlend, field_z, make_model
from g2f.config import load_config
from g2f.data import load_test, load_train
from g2f.features.genetic import prepare_split
from g2f.models.gbdt import GbdtModel
from g2f.seed_average import SeedAverage

REPO = Path(__file__).resolve().parents[1]
FAST = {"params": {"n_estimators": 20}, "seeds": [42, 7]}


def frame(env, ridge):
    return pd.DataFrame({"env": env, "geno_gv": ridge})


@pytest.fixture()
def cfg():
    return load_config("final_blend", overrides=FAST)


def test_ranking_is_the_weighted_sum_of_field_scores(cfg):
    rng = np.random.default_rng(0)
    df = frame(np.repeat(["a", "b"], 20), rng.normal(size=40))
    p = rng.normal(10, 1, 40) + np.repeat([0, 5], 20)
    out = RidgeBlend(cfg).combine(df, p)
    for e in "ab":
        m = (df.env == e).to_numpy()
        x, r = p[m], df.geno_gv[m].to_numpy()
        z = .7 * (x - x.mean()) / x.std(ddof=1) + .3 * (r - r.mean()) / r.std(ddof=1)
        np.testing.assert_allclose(out[m], x.mean() + x.std(ddof=1) * z)
        assert out[m].mean() == pytest.approx(x.mean())            # the field level stays


def test_weight_zero_is_the_gbdt_and_weight_one_ranks_like_the_ridge(cfg):
    df, p = frame(["a"] * 4, [3., 1., 2., 0.]), np.array([9., 10., 11., 12.])
    m = RidgeBlend(cfg)
    np.testing.assert_allclose(m.combine(df, p, 0), p)
    assert (np.argsort(m.combine(df, p, 1)) == np.argsort(df.geno_gv)).all()


def test_missing_ridge_scores_and_flat_fields_stay_finite(cfg):
    df = frame(["a", "a", "a", "one", "flat", "flat", "none", "none"], [1., np.nan, 2., 1., 1., 1., np.nan, np.nan])
    p = np.array([9., 10., 12., 8., 7., 7., 5., 6.])
    out = RidgeBlend(cfg).combine(df, p)
    assert np.isfinite(out).all() and out[3] == 8 and (out[4:6] == 7).all() and out[6] < out[7]
    assert field_z([1., np.nan, 3.], ["a"] * 3)[1] == 0


def test_config_decides_the_model(cfg):
    assert type(make_model(cfg)) is RidgeBlend
    assert type(make_model(load_config("lgbm_centred", overrides={"seeds": [1, 2]}))) is SeedAverage
    assert type(make_model(load_config("final"))) is GbdtModel
    with pytest.raises(ValueError):
        RidgeBlend({**cfg, "blend": {"ridge_weight": 1.5}})
    with pytest.raises(ValueError):
        RidgeBlend({**cfg, "genetic_score": {"enabled": False}})


def test_blend_uses_the_final_parameters():
    a, b = load_config("final"), load_config("final_blend")
    assert a["params"] == b["params"] and a["genetic_score"] == b["genetic_score"]
    assert b["target_mode"] == "env_centered"


def test_blend_end_to_end_and_final_recipe_unchanged(geno_root, cfg):  # noqa: F811
    df, test = load_train(cfg), load_test(cfg)
    fit, x = prepare_split(cfg, df[df.year < 2025], test, verbose=False)
    m = make_model(cfg).fit(fit)
    np.testing.assert_allclose(m.predict(x), m.combine(x, SeedAverage(cfg).fit(fit).predict(x)))
    final = load_config("final", overrides={"params": {"n_estimators": 20}})
    np.testing.assert_array_equal(make_model(final).fit(fit).predict(x), GbdtModel(final).fit(fit).predict(x))


def test_notebook_90_does_not_score_2025_by_default():
    cells = json.loads((REPO / "notebooks/90_final_train_predict.ipynb").read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    assert any(re.search(r"^SCORE_HOLDOUT = False", c, re.M) for c in code)
    assert all("if SCORE_HOLDOUT:" in c for c in code if "holdout_split(" in c)
