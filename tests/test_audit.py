"""Audit tests: metric, splits, leakage, run promotion, features, submission and edge cases, on fake data.

Tests marked xfail(strict=True) document real defects. They fail today for the stated reason, and pytest
reports an error as soon as the defect is fixed, so the marker must then be removed.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_smoke import fake_markers, geno_root, root  # noqa: F401  (fixtures)

REPO = Path(__file__).resolve().parents[1]
FAST = {"params": {"n_estimators": 20, "min_child_samples": 10}}


def frame(**envs):
    """frame(A=([y...], [pred...]), ...) -> env / yield_mg_ha / pred rows."""
    return pd.concat([pd.DataFrame({"env": e, "yield_mg_ha": y, "pred": p}) for e, (y, p) in envs.items()],
                     ignore_index=True).astype({"yield_mg_ha": float, "pred": float})


@pytest.fixture()
def train(root):  # noqa: F811
    from g2f.config import load_config
    from g2f.data import load_train
    return load_train(load_config("lgbm_baseline"))


# ---------------------------------------------------------------- metric

def test_metric_matches_hand_calculation():
    from g2f.evaluate import rmse, within_env_r
    # A: identical order, r = 1. B: deviations (-1,0,1) and (-1,1,0), r = 1 / 2 = 0.5. Mean = 0.75.
    d = frame(A=([1, 2, 3], [1, 2, 3]), B=([1, 2, 3], [1, 3, 2]))
    assert within_env_r(d) == pytest.approx(0.75)
    assert rmse([10, 8, 12], [9, 8.5, 9]) == pytest.approx(np.sqrt(10.25 / 3))      # PROJECT_GUIDE example


def test_metric_ignores_shift_and_scale_inside_an_environment():
    from g2f.evaluate import within_env_r
    d = frame(A=([5, 7, 6, 9], [6, 6.5, 7, 8]), B=([10, 12, 11], [11, 11.5, 11.8]))
    moved = d.assign(pred=np.where(d.env == "A", d.pred * 3 + 100, d.pred - 4))
    assert within_env_r(moved) == pytest.approx(within_env_r(d))


def test_metric_weights_environments_equally_not_rows():
    from g2f.evaluate import within_env_r
    big = list(range(100))
    assert within_env_r(frame(BIG=(big, big), SMALL=([1, 2, 3], [3, 2, 1]))) == pytest.approx(0.0)


def test_metric_skips_tiny_and_constant_environments():
    from g2f.evaluate import within_env_r
    d = frame(OK=([1, 2, 3], [1, 2, 3]), TWO=([1, 2], [2, 1]), FLAT=([1, 2, 3], [5, 5, 5]))
    assert within_env_r(d) == pytest.approx(1.0)
    assert np.isnan(within_env_r(d[d.env != "OK"]))


def test_score_reports_number_of_environments():
    from g2f.evaluate import score_predictions
    out = score_predictions(frame(A=([1, 2, 3], [1, 2, 3]), FLAT=([1, 2, 3], [5, 5, 5])).assign(year=2023))
    assert out["n_env_2023"] == 1                       # FLAT cannot be scored


# ---------------------------------------------------------------- splits and leakage

@pytest.mark.parametrize("year", [2023, 2024])
def test_validation_split_boundaries(train, year):
    from g2f.config import load_config
    from g2f.splits import validation_split
    fit, val = validation_split(train, load_config(), year)
    assert fit.year.max() == year - 1 and fit.year.min() == 2014 and set(val.year) == {year}
    assert not set(fit.env) & set(val.env)


def test_holdout_year_cannot_be_used_for_validation_or_tuning(train):
    from g2f.config import load_config
    from g2f.models.gbdt import tune, validate
    with pytest.raises(ValueError):
        validate(load_config("lgbm_baseline", overrides=FAST), train, years=[2025], verbose=False)
    with pytest.raises(ValueError):
        tune(load_config("lgbm_baseline", overrides={"optuna": {"tune_years": [2025]}}), train, n_trials=1)


@pytest.mark.parametrize("config", ["lgbm_baseline", "lgbm_geno_gv"])
def test_predictions_do_not_depend_on_yields_from_the_predicted_year_or_later(geno_root, config):  # noqa: F811
    from g2f.config import load_config
    from g2f.data import load_train
    from g2f.models.gbdt import validate
    cfg = load_config(config, overrides=FAST)
    df = load_train(cfg)
    rng = np.random.default_rng(0)
    future = df.year >= 2023
    changed = df.assign(yield_mg_ha=np.where(future, rng.normal(50, 20, len(df)), df.yield_mg_ha))
    a, b = (validate(cfg, d, years=[2023], verbose=False).pred for d in (df, changed))
    np.testing.assert_allclose(a, b)


def test_shuffled_target_gives_no_skill(geno_root):  # noqa: F811
    from g2f.config import load_config
    from g2f.data import load_train
    from g2f.evaluate import within_env_r
    from g2f.models.gbdt import validate
    cfg = load_config("lgbm_geno_gv", overrides=FAST)
    df = load_train(cfg)
    real = within_env_r(validate(cfg, df, verbose=False))
    rs = []
    for seed in range(5):
        rng = np.random.default_rng(seed)       # a new order in every env; one shared order would keep a hybrid effect
        y = df.groupby("env").yield_mg_ha.transform(lambda s, g=rng: g.permutation(s.values))
        rs.append(within_env_r(validate(cfg, df.assign(yield_mg_ha=y), verbose=False)))
    assert abs(np.mean(rs)) < 0.15 < real


# ---------------------------------------------------------------- features

def test_ids_target_and_bookkeeping_are_never_features(train):
    from g2f.config import load_config
    from g2f.data import feature_columns
    df = train.assign(n_plots=2, row_idx=1, parent1="a", parent2="b")
    nums, cats = feature_columns(df, load_config())
    assert not {"yield_mg_ha", "n_plots", "row_idx", "year", "env", "hybrid", "split"} & set(nums + cats)


@pytest.mark.xfail(strict=True, reason="feature_columns excludes the yield by a fixed name, not cfg['target']")
def test_a_different_target_column_is_not_a_feature(train):
    from g2f.config import load_config
    from g2f.data import feature_columns
    cfg = load_config(overrides={"target": "yield_dev"})
    df = train.assign(yield_dev=train.yield_mg_ha - train.groupby("env").yield_mg_ha.transform("mean"))
    assert "yield_dev" not in feature_columns(df, cfg)[0]


def test_exclusion_list_matches_the_data_prep_notebook():
    from g2f.data import NON_FEATURES
    nb = json.loads((REPO / "notebooks" / "00_data_prep.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    ids = re.search(r"ID_COLS = \[(.*?)\]", src, re.S).group(1)
    assert {s.lower() for s in re.findall(r"'(\w+)'", ids)} == NON_FEATURES


def test_name_collisions_are_rejected():
    from g2f.data import standardize_columns
    with pytest.raises(ValueError):
        standardize_columns(pd.DataFrame({"soil_pH": [1], "soil_ph": [2]}))


# ---------------------------------------------------------------- genetic score

def test_genetic_score_covers_new_hybrids_and_leaves_unknown_ones_empty(geno_root):  # noqa: F811
    from g2f.config import load_config
    from g2f.data import load_train
    from g2f.features.genetic import add_genetic_score
    cfg = load_config("lgbm_geno_gv")
    df = load_train(cfg)
    new = fake_markers().Hybrid.iloc[0]                  # has markers, but removed from the training rows
    others = pd.DataFrame({"hybrid": [new, "NOT/GENOTYPED"]})
    fit, out = add_genetic_score(cfg, df[df.hybrid != new], others, verbose=False)
    assert np.isfinite(out.geno_gv[0]) and np.isnan(out.geno_gv[1])


def test_env_deviation_removes_field_effect():
    from g2f.models.genomic import env_deviation
    d = pd.DataFrame({"env": ["A"] * 3 + ["B"] * 3, "y": [1.0, 2, 3, 11, 12, 13]})
    assert env_deviation(d, "y").tolist() == [-1, 0, 1, -1, 0, 1]


# ---------------------------------------------------------------- model edge cases

@pytest.mark.parametrize("kind", ["lgbm", "xgb"])
def test_model_is_repeatable_and_survives_unseen_or_missing_inputs(train, kind):
    from g2f.config import load_config
    from g2f.models.gbdt import GbdtModel
    cfg = load_config(f"{kind}_baseline", overrides={"params": {"n_estimators": 20}})
    fit, val = train[train.year < 2024], train[train.year == 2024]
    first = GbdtModel(cfg).fit(fit).predict(val)
    np.testing.assert_allclose(first, GbdtModel(cfg).fit(fit).predict(val))
    odd = val.assign(site="NEVER_SEEN", state=None, geno_pc_01=np.nan, soil_ph=np.nan, wx0_29_tmean=np.nan)
    assert np.isfinite(GbdtModel(cfg).fit(fit).predict(odd)).all()


def test_a_feature_missing_from_the_prediction_table_is_an_error(train):
    from g2f.config import load_config
    from g2f.models.gbdt import GbdtModel
    model = GbdtModel(load_config("lgbm_baseline", overrides=FAST)).fit(train)
    with pytest.raises(KeyError):
        model.predict(train.drop(columns="soil_ph"))


# ---------------------------------------------------------------- run promotion

def _run(name, **metrics):
    from g2f.paths import P
    d = P.runs / name
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"run_id": name, **metrics}))
    return d


def _both(r23, r24):
    return {"r_within_site_2023": r23, "r_within_site_2024": r24, "r_val_mean": round((r23 + r24) / 2, 4)}


def test_promotion_tolerance_and_ties(root):  # noqa: F811
    from g2f.results_log import promote_if_best
    assert promote_if_best(_run("a", **_both(0.40, 0.30)))
    assert not promote_if_best(_run("tie", **_both(0.40, 0.30)))
    assert promote_if_best(_run("within", **_both(0.45, 0.296)))
    assert not promote_if_best(_run("beyond", **_both(0.60, 0.29)))


def test_run_scored_on_one_year_is_not_promoted(root):  # noqa: F811
    from g2f.evaluate import score_predictions
    from g2f.results_log import promote_if_best
    promote_if_best(_run("best", **_both(0.448, 0.290)))
    only_2023 = score_predictions(frame(A=([1, 2, 3, 4], [1, 2, 4, 3])).assign(year=2023))
    assert not promote_if_best(_run("one_year", **only_2023))


def test_run_with_undefined_score_is_not_promoted(root):  # noqa: F811
    from g2f.evaluate import score_predictions
    from g2f.results_log import promote_if_best
    promote_if_best(_run("best", **_both(0.448, 0.290)))
    flat = pd.concat([frame(A=([1, 2, 3], [5, 5, 5])).assign(year=y) for y in (2023, 2024)])
    assert not promote_if_best(_run("constant_model", **score_predictions(flat)))


@pytest.mark.parametrize("bad", [{"r_within_site_2023": 0.9, "r_val_mean": 0.9}, _both(float("nan"), float("nan"))])
def test_a_best_run_without_both_scores_does_not_block_a_valid_run(root, bad):  # noqa: F811
    from g2f.results_log import leaderboard, promote_if_best
    _run("best", **bad)
    _run("invalid", **bad)
    assert promote_if_best(_run("valid", **_both(0.40, 0.30)))
    assert leaderboard().run_id.tolist() == ["valid", "invalid"]


# ---------------------------------------------------------------- submission

@pytest.fixture()
def sub():
    n = 8230
    return pd.DataFrame({"Env": [f"E{i // 400}_2026" for i in range(n)], "Hybrid": [f"P{i}/T" for i in range(n)],
                         "Yield_Mg_ha": np.linspace(6, 13, n)})


def _with(df, value):
    out = df.copy()
    out.loc[5, "Yield_Mg_ha"] = value
    return out


def test_submission_accepts_a_valid_file_and_rejects_bad_ones(sub):
    from g2f.submission import check_submission
    check_submission(sub, template=sub)
    bad = [sub.iloc[:-1], sub.rename(columns={"Env": "env"}), _with(sub, np.nan), _with(sub, np.inf),
           _with(sub, -0.1), _with(sub, 31), pd.concat([sub.iloc[:-1], sub.iloc[:1]])]
    for b in bad:
        with pytest.raises(AssertionError):
            check_submission(b)
    with pytest.raises(AssertionError, match="row order"):
        check_submission(sub.sample(frac=1, random_state=0), template=sub)


def test_files_from_before_the_template_change_are_rejected(sub):
    """The organisers cut the 2026 template from 9,489 to 8,230 rows on 14 Dec 2026."""
    from g2f.submission import check_submission
    extra = pd.DataFrame({"Env": "COH1_2026", "Hybrid": [f"Q{i}/T" for i in range(1259)], "Yield_Mg_ha": 9.0})
    old = pd.concat([sub, extra], ignore_index=True)
    with pytest.raises(AssertionError, match="9489 rows, expected 8230"):
        check_submission(old, template=old)
    with pytest.raises(AssertionError, match="template has 9489 rows"):
        check_submission(sub, template=old)


def test_missing_template_is_not_silent(sub, capsys):
    from g2f.submission import check_submission
    try:
        check_submission(sub.sample(frac=1, random_state=0))
    except (AssertionError, FileNotFoundError, ValueError):
        return
    assert re.search(r"template|order", capsys.readouterr().out)


# ---------------------------------------------------------------- docs and configs agree with the code

def test_every_config_loads_and_names_a_supported_model():
    from g2f.config import load_config
    for f in (REPO / "configs").glob("*.yaml"):
        cfg = load_config(f.name)
        assert cfg["seed"] == 42 and cfg["target"] == "yield_mg_ha"
        if f.name != "base.yaml":
            assert cfg["model"] in {"lgbm", "xgb"} and cfg["params"]


def test_notebooks_listed_in_readme_exist():
    line = next(x for x in (REPO / "README.md").read_text(encoding="utf-8").splitlines() if x.startswith("notebooks/"))
    have = {p.name[:2] for p in (REPO / "notebooks").glob("*.ipynb")}
    assert set(re.findall(r"\b(\d\d)\b", line)) <= have
