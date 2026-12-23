"""Field-centred target (target_mode: env_centered) in GbdtModel, on the fake data of test_smoke."""
import numpy as np
import pandas as pd
import pytest
from test_smoke import root  # noqa: F401  (fixture)

from g2f.config import load_config
from g2f.data import load_train
from g2f.models.gbdt import GbdtModel

PARAMS = {"params": {"n_estimators": 40, "min_child_samples": 10}}


@pytest.fixture()
def train(root):  # noqa: F811
    return load_train(load_config("lgbm_baseline"))


@pytest.fixture()
def plain():
    return load_config("lgbm_baseline", overrides=PARAMS)


@pytest.fixture()
def cfg(plain):
    return {**plain, "target_mode": "env_centered"}


def test_field_level_shifts_do_not_change_the_ranking_model(train, cfg):
    # add a different constant to every training field: predicted deviations must stay the same
    shift = train.env.map({e: 5.0 * i for i, e in enumerate(sorted(train.env.unique()))})
    fit, val = train[train.year < 2024], train[train.year == 2024]
    a = GbdtModel(cfg).fit(fit).predict(val)
    b = GbdtModel(cfg).fit(fit.assign(yield_mg_ha=fit.yield_mg_ha + shift[fit.index])).predict(val)

    def dev(p):
        return p - pd.Series(p).groupby(val.env.values).transform("mean").values

    assert np.abs(dev(a)).max() > 0.1          # the model does rank hybrids
    np.testing.assert_allclose(dev(a), dev(b), atol=1e-6)


def test_unseen_site_gets_state_then_overall_mean(train, cfg):
    val = train[train.year == 2024]
    p = GbdtModel(cfg).fit(train[train.year < 2024]).predict(val.assign(site="NEW", state="ZZ"))
    assert np.isfinite(p).all() and 6 < p.mean() < 14


def test_level_is_the_mean_of_field_means(cfg):
    # fields: A 10 (4 rows), A 6 (2 rows), B 2 (4 rows); no spread inside a field, so the model predicts 0
    env = ["A_2014"] * 4 + ["A_2015"] * 2 + ["B_2015"] * 4
    fit = pd.DataFrame({"env": env, "site": [e[0] for e in env], "state": "IA", "geno_pc_01": np.arange(10.0),
                        "yield_mg_ha": [10.0] * 4 + [6.0] * 2 + [2.0] * 4})
    new = pd.DataFrame({"env": list("abcd"), "site": ["A", "B", "NEW", None], "state": ["IA", "IA", "IA", "ZZ"],
                        "geno_pc_01": 1.0})
    m = GbdtModel(cfg).fit(fit)
    np.testing.assert_allclose(m.predict(new), [8, 2, 6, 6])
    fit2 = fit.assign(state=np.where(fit.site == "A", "IA", "NE"))
    np.testing.assert_allclose(GbdtModel(cfg).fit(fit2).predict(new), [8, 2, 8, 6])   # state before overall


def test_missing_yields_do_not_spoil_a_field(train, cfg):
    fit = train[train.year < 2024].copy()
    fit.loc[fit.index[::7], "yield_mg_ha"] = np.nan
    val = train[train.year == 2024]
    p = GbdtModel(cfg).fit(fit).predict(val)
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p, GbdtModel(cfg).fit(fit.dropna(subset=["yield_mg_ha"])).predict(val))


def test_default_mode_is_absolute_yield(train, plain):
    fit, val = train[train.year < 2024], train[train.year == 2024]
    m = GbdtModel(plain).fit(fit)
    np.testing.assert_array_equal(m.predict(val), m.model.predict(m._x(val)))      # nothing added back
    np.testing.assert_array_equal(m.predict(val), GbdtModel({**plain, "target_mode": "absolute"}).fit(fit).predict(val))


def test_unknown_target_mode_is_rejected(cfg):
    with pytest.raises(ValueError):
        GbdtModel({**cfg, "target_mode": "centred"})


def test_centred_config():
    c = load_config("lgbm_centred")
    assert c["target_mode"] == "env_centered" and c["genetic_score"] == load_config("lgbm_geno_gv")["genetic_score"]
    assert "target_mode" not in load_config("lgbm_baseline")
