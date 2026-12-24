"""autoresearch: no yield of the predicted season reaches the model, and the locks hold."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "autoresearch"), str(ROOT / "experiments")]
import evaluate_candidate as ev  # noqa: E402
from autoresearch import confirm, make_roots  # noqa: E402
from autoresearch.candidate import BLEND_70_30, GXE, START, TEAM_FINAL, change  # noqa: E402
from autoresearch.lib.gxe2 import Gxe2  # noqa: E402
from autoresearch.lib.plots import adjusted_target  # noqa: E402


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """Four seasons, three fields each, 120 hybrids with 30 markers, two plots per hybrid with a row effect."""
    rng = np.random.default_rng(1)
    hybrids = [f"P{i}/T{i % 3}" for i in range(120)]
    m = pd.DataFrame(rng.choice([0, 0.5, 1], (120, 30)), index=pd.Index(hybrids, name="Hybrid"),
                     columns=[f"m{i}" for i in range(30)])
    value, plots = m.to_numpy() @ rng.normal(0, 0.5, 30), []
    for year in (2019, 2020, 2021, 2022, 2023, 2024, 2025):
        for state in ("IA", "TX", "NE"):
            for rep in (1, 2):
                rows = rng.permutation(120)
                plots.append(pd.DataFrame({
                    "Env": f"{state}H1_{year}", "Year": year, "Hybrid": hybrids, "Replicate": rep, "Range": rows // 8,
                    "Pass": rows % 8, "Yield_Mg_ha": 9 + value + 0.4 * (rows // 8) + rng.normal(0, 0.5, 120)}))
    plots = pd.concat(plots, ignore_index=True)
    t = plots.groupby(["Env", "Hybrid", "Year"], as_index=False).agg(Yield_Mg_ha=("Yield_Mg_ha", "mean"),
                                                                     n_plots=("Yield_Mg_ha", "size"))
    t = t.assign(Site=t["Env"].str[:4], State=t["Env"].str[:2], treatment="Standard", prev_crop="corn",
                 wx0_29_tmean=t["Env"].map(dict(zip(t["Env"].unique(), rng.normal(20, 3, t["Env"].nunique())))),
                 Parent1=t["Hybrid"].str.split("/").str[0], Parent2=t["Hybrid"].str.split("/").str[1])
    full = tmp_path / "full"
    (full / "processed").mkdir(parents=True)
    (full / "raw").mkdir()
    t.to_parquet(full / "processed/train_features.parquet", index=False)
    m.reset_index().to_parquet(full / "processed/genotype_markers.parquet", index=False)
    m.reset_index().to_parquet(full / "processed/genotype_pcs.parquet", index=False)
    plots.to_csv(full / "raw" / make_roots.TRAIT, index=False)
    ar = tmp_path / "ar"
    (ar / "static/processed").mkdir(parents=True)
    for f in make_roots.GENOTYPES:
        (ar / "static/processed" / f).write_bytes((full / "processed" / f).read_bytes())
    for name in make_roots.LAST_YEAR:
        make_roots.make(full, ar, name)
    monkeypatch.setenv("AR_CACHE", str(tmp_path / "cache"))
    return ar


def test_roots_hold_no_later_season(roots):
    for name, last in make_roots.LAST_YEAR.items():
        assert pd.read_parquet(roots / name / "processed/train_features.parquet")["Year"].max() == last
        assert pd.read_csv(roots / name / "raw" / make_roots.TRAIT)["Year"].max() == last


def test_the_model_gets_no_yield_of_the_season(roots):
    fit, val_x, aux, cfg, truth = ev.split_year(roots / "search", 2022, 1, False)
    assert not {"yield_mg_ha", "n_plots"} & set(val_x.columns)
    assert fit["year"].max() < 2022 and aux["Year"].max() < 2022 and set(truth["year"]) == {2022}


@pytest.mark.parametrize("recipe", [START, BLEND_70_30, TEAM_FINAL])
def test_yields_of_the_season_do_not_change_the_scores(roots, recipe):
    job = (str(roots / "search"), str(roots / "static"), 2022, {"candidate": recipe}, [42], False, 1)
    before = ev.season(job)
    path = roots / "search/processed/train_features.parquet"
    t = pd.read_parquet(path)
    late = t["Year"] >= 2022
    t.loc[late, "Yield_Mg_ha"] = np.random.default_rng(5).normal(5, 2, late.sum())
    t.to_parquet(path, index=False)
    after = ev.season(job)
    assert not np.allclose(before["yield_mg_ha"], after["yield_mg_ha"])
    np.testing.assert_allclose(before["candidate"], after["candidate"])


OPTIONS = [{"gxe": {"dominance": 0.3}}, {"gxe": {"env_sim": 0.5}}, {"gxe": {"half_life": 4, "plots": True}},
           {"gxe": {"equal_fields": True, "scale": True}}, {"adjust": True}, {"trees": {"score": "gxe"}},
           {"trees": {"add_gxe": True, "relative": True}}, {"trees": {"residual": True}},
           {"trees": {"objective": "rank"}}, {"trees": {"half_life": 4, "plots": True, "equal_fields": True}},
           {"trees": {"scale": True, "drop": ["ec_"]}}, {"new_shift": 0.1}, {"trees": {"model": "extratrees"}},
           {"weights": {"third": 0.2}, "third": {"objective": "rank"}}]


@pytest.mark.parametrize("patch", OPTIONS, ids=lambda p: json.dumps(p))
def test_every_option_gives_valid_scores_that_differ_from_the_start(roots, patch):
    recipes = {"incumbent": START, "candidate": change(START, patch)}
    out = ev.season((str(roots / "search"), str(roots / "static"), 2021, recipes, [42], False, 1))
    assert np.isfinite(out["candidate"]).all() and not np.allclose(out["candidate"], out["incumbent"])


def test_gxe2_without_options_equals_the_model_in_the_package(roots):
    from g2f.models.gxe import GxeModel
    fit, val_x, *_ = ev.split_year(roots / "search", 2021, 1, False)
    markers = pd.read_parquet(roots / "static/processed/genotype_markers.parquet").set_index("Hybrid").astype("float32")
    a, b = (cls(**GXE).fit(markers, fit).predict(markers, val_x) for cls in (GxeModel, Gxe2))
    np.testing.assert_allclose(a, b, rtol=1e-4)


def test_adjustment_removes_the_row_effect(roots):
    fit, _, aux, cfg, _ = ev.split_year(roots / "search", 2022, 1, False)
    m = pd.read_parquet(roots / "static/processed/genotype_markers.parquet").set_index("Hybrid")
    value = pd.Series(m.to_numpy() @ np.linalg.lstsq(
        m.reindex(fit["hybrid"]).to_numpy(), (fit["yield_mg_ha"] - 9).to_numpy(), rcond=None)[0], index=m.index)
    r = [np.corrcoef(d["yield_mg_ha"] - d.groupby("env")["yield_mg_ha"].transform("mean"),
                     d["hybrid"].map(value))[0, 1] for d in (fit, adjusted_target(fit, aux, "yield_mg_ha"))]
    assert r[1] > r[0] + 0.02


def test_shuffle_moves_plots_and_table_together(roots):
    fit, _, aux, *_ = ev.split_year(roots / "search", 2021, 1, False)
    new, plots = ev.shuffled(fit, aux)
    means = plots.groupby(["Env", "Hybrid"])["Yield_Mg_ha"].mean()
    np.testing.assert_allclose(means.reindex(list(zip(new["env"], new["hybrid"]))), new["yield_mg_ha"])
    assert not np.allclose(new["yield_mg_ha"], fit["yield_mg_ha"])
    np.testing.assert_allclose(new.groupby("env")["yield_mg_ha"].mean(), fit.groupby("env")["yield_mg_ha"].mean())


def test_bad_scores_are_rejected():
    val = pd.DataFrame({"env": ["A"] * 4})
    for bad in ([1, 2, 3], [1, 2, 3, np.nan], [1, 1, 1, 1]):
        with pytest.raises(ValueError):
            ev.check_scores(bad, val)


def test_changed_locked_file_stops_the_run(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    listing = tmp_path / "LOCKED.sha256"
    listing.write_text(f"{ev.file_hash(tmp_path / 'a.py')}  a.py\n")
    ev.check_locked(listing, tmp_path)
    (tmp_path / "a.py").write_text("x = 2\n")
    with pytest.raises(SystemExit, match="a.py"):
        ev.check_locked(listing, tmp_path)


def test_fourth_recipe_is_refused_on_the_confirm_years(tmp_path):
    log = tmp_path / "log.tsv"
    for i in range(3):
        confirm.register({"i": i}, "x", log)
    confirm.register({"i": 0}, "again", log)
    with pytest.raises(SystemExit):
        confirm.register({"i": 3}, "x", log)


def test_accept_rules():
    good = {"mean": 0.004, "low": 0.001, "by_year": {2019: 0.0, 2020: 0.004}, "new_seasons": 0.004}
    assert ev.accepts(good)
    for bad in ({"mean": 0.002}, {"low": -0.001}, {"by_year": {2019: -0.006}}, {"new_seasons": -0.001}):
        assert not ev.accepts({**good, **bad})
