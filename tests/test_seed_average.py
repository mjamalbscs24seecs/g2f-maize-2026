"""Seed averaging: the mean of single-seed models, on the same splits as validate."""
import numpy as np
import pandas as pd
import pytest
import yaml
from test_smoke import root  # noqa: F401  (fixture)

from g2f import seed_average
from g2f.config import load_config
from g2f.data import load_train
from g2f.models.gbdt import GbdtModel, validate
from g2f.results_log import new_run
from g2f.seed_average import SeedAverage, validate_seeds

SEEDS = [42, 7, 2026]


@pytest.fixture()
def cfg():
    return load_config("lgbm_baseline", overrides={"params": {"n_estimators": 30}})


@pytest.fixture()
def train(root, cfg):  # noqa: F811
    return load_train(cfg)


def test_average_equals_mean_of_single_seed_models(cfg, train):
    fit, val = train[train.year < 2024], train[train.year == 2024]
    p = SeedAverage({**cfg, "seeds": SEEDS}).fit(fit).predict(val)
    single = [GbdtModel({**cfg, "seed": s}).fit(fit).predict(val) for s in SEEDS]
    assert not np.allclose(single[0], single[1])          # the seeds really give different models
    np.testing.assert_allclose(p, np.mean(single, axis=0))


def test_params_override_reaches_every_seed(cfg, train):
    m = SeedAverage({**cfg, "seeds": SEEDS}, params={"n_estimators": 5}).fit(train[train.year < 2024])
    assert [x.model.n_estimators for x in m.models] == [5, 5, 5]


def test_one_seed_matches_validate(cfg, train):
    pd.testing.assert_frame_equal(validate_seeds(cfg, train, verbose=False), validate(cfg, train, verbose=False))


def test_validate_seeds_is_the_mean_of_validate_runs(cfg, train):
    p = validate_seeds({**cfg, "seeds": SEEDS}, train, verbose=False)
    single = [validate({**cfg, "seed": s}, train, verbose=False)["pred"] for s in SEEDS]
    np.testing.assert_allclose(p["pred"], np.mean(single, axis=0))


def test_split_features_are_built_once_per_year(cfg, train, monkeypatch):
    calls, real = [], seed_average.prepare_split

    def counted(cfg, fit, val, **kw):
        calls.append(int(val.year.iloc[0]))
        return real(cfg, fit, val, **kw)

    monkeypatch.setattr(seed_average, "prepare_split", counted)
    validate_seeds({**cfg, "seeds": SEEDS}, train, verbose=False)
    assert calls == [2023, 2024]


def test_seeds_are_saved_with_the_run(root, cfg):  # noqa: F811
    run = new_run({**cfg, "seeds": SEEDS}, desc="tuned_seedavg", owner="mc")
    assert yaml.safe_load((run / "config.yaml").read_text())["seeds"] == SEEDS


def test_holdout_year_is_refused(cfg, train):
    with pytest.raises(ValueError):
        validate_seeds(cfg, train, years=[2025])
