"""Fast check on fake data with the data-prep notebook's column names. Run: pytest -q"""
import json

import numpy as np
import pandas as pd
import pytest


def fake_frames(n_env_per_year=4, n_hyb=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for year in range(2014, 2026):
        for e in range(n_env_per_year):
            env = f"S{e}H1_{year}"
            for h in range(n_hyb):
                rows.append({"Env": env, "Hybrid": f"P{h}/T{h % 5}", "Year": year, "Site": f"S{e}H1",
                             "State": "IA", "treatment": "Standard", "prev_crop": "soybean",
                             "lat": 40.0 + e, "soil_pH": rng.normal(6.5, 0.3), "wx0_29_tmean": rng.normal(22, 2),
                             "ec_TT_EmeEnJ": rng.normal(300, 20), "gPC1": h / n_hyb, "has_soil": 1})
    df = pd.DataFrame(rows)
    df["Yield_Mg_ha"] = 9 + 2 * df.gPC1 + 0.3 * (df.wx0_29_tmean - 22) + rng.normal(0, 1, len(df))
    df["split"] = "train"
    test = df[df.Year == 2025].drop(columns=["Yield_Mg_ha", "split"]).copy()
    test = pd.concat([test] * 80, ignore_index=True).head(8230)
    test["Env"] = test["Env"].str.replace("2025", "2026") + "_" + (test.index // 120).astype(str)
    test["Year"] = 2026
    test["row_idx"] = np.arange(len(test))
    return df, test


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("G2F_ROOT", str(tmp_path))
    (tmp_path / "processed").mkdir()
    train, test = fake_frames()
    train.to_parquet(tmp_path / "processed" / "train_features.parquet")
    test.to_parquet(tmp_path / "processed" / "test_2026_features.parquet")
    return tmp_path


def test_end_to_end(root):
    from g2f.config import load_config
    from g2f.data import feature_columns, load_test, load_train
    from g2f.models.gbdt import tune, validate
    from g2f.results_log import leaderboard, log_run, new_run, promote_if_best
    from g2f.splits import HoldoutLockedError, final_fit_rows, holdout_split, validation_split

    cfg = load_config("lgbm_baseline", overrides={"params": {"n_estimators": 50}})
    df = load_train(cfg)
    assert {"env", "hybrid", "year", "yield_mg_ha", "geno_pc_01", "soil_ph", "ec_tt_emeenj"} <= set(df.columns)
    nums, cats = feature_columns(df, cfg)
    assert "yield_mg_ha" not in nums and "year" not in nums and cats == ["site", "state", "treatment", "prev_crop"]

    fit, val = validation_split(df, cfg, 2024)
    assert fit.year.max() == 2023 and set(val.year) == {2024}
    assert cfg["split"]["holdout_open"] is True          # opened at the 18 Dec model freeze
    sealed = load_config("lgbm_baseline", overrides={"split": {"holdout_open": False}})
    with pytest.raises(HoldoutLockedError):
        holdout_split(df, sealed)
    with pytest.raises(HoldoutLockedError):
        final_fit_rows(df, sealed)

    for model in ["lgbm", "xgb"]:
        c = load_config(f"{model}_baseline", overrides={"params": {"n_estimators": 50}})
        run = new_run(c, desc="smoke test", owner="sa")
        assert run.name.endswith(f"_{model}_smoke_test_sa")
        m = log_run(run, c, validate(c, df, verbose=False), notes="smoke")
        assert m["rmse_2023"] < 2 and m["rmse_2024"] < 2 and "rmse_val_mean" in m and "r_val_mean" in m
        assert (run / "pred_val.parquet").exists() and (run / "config.yaml").exists()
    run2 = new_run(c, desc="smoke test", owner="sa")
    assert run2.name.endswith("_v2")
    assert promote_if_best(run) in (True, False)
    lb = leaderboard()
    assert len(lb) == 2 and lb.r_val_mean.is_monotonic_decreasing
    assert json.loads((root / "runs" / "best" / "metrics.json").read_text())["run_id"]
    with pytest.raises(ValueError):
        new_run(c, desc="x", owner="saif")

    study = tune(load_config("lgbm_baseline", overrides={"params": {"n_estimators": 50}}), df, n_trials=2)
    assert set(study.best_trial.user_attrs) == {"r_2023", "r_2024", "rmse_2023", "rmse_2024"}
    assert study.direction.name == "MAXIMIZE"
    assert study.best_value > 0

    from g2f.submission import make_submission
    open_cfg = load_config("lgbm_baseline", overrides={"split": {"holdout_open": True}, "params": {"n_estimators": 50}})
    from g2f.models.gbdt import GbdtModel
    test = load_test(open_cfg)
    model = GbdtModel(open_cfg).fit(final_fit_rows(df, open_cfg))
    sub, path = make_submission(test, model.predict(test), "lgbm")
    assert path.exists() and list(sub.columns) == ["Env", "Hybrid", "Yield_Mg_ha"] and len(sub) == 8230


def test_promote_requires_both_years(root):
    import json as _json
    from g2f.config import load_config
    from g2f.results_log import P, promote_if_best

    cfg = load_config("lgbm_baseline")

    def fake_run(name, r23, r24, with_mean=True):
        d = P.runs / name
        d.mkdir(parents=True)
        m = {"run_id": name, "r_within_site_2023": r23, "r_within_site_2024": r24}
        if with_mean:
            m["r_val_mean"] = round((r23 + r24) / 2, 4)
        (d / "metrics.json").write_text(_json.dumps(m))
        return d

    # old-style metrics.json without r_val_mean still works
    assert promote_if_best(fake_run("20261212_lgbm_baseline_sa", 0.445, 0.257, with_mean=False))
    assert not promote_if_best(fake_run("20261212_lgbm_optuna_t50_sa", 0.443, 0.213))   # 2024 r lower
    assert not promote_if_best(fake_run("20261213_lgbm_higher23_sa", 0.47, 0.25))        # 2024 r lower by >0.005
    assert promote_if_best(fake_run("20261213_lgbm_better_sa", 0.46, 0.26))
    assert cfg["metric"] == "r_within_site" and cfg["optuna"]["tune_years"] == [2023, 2024]


def fake_markers(n_hyb=30, n_markers=200, seed=1):
    """Markers 0 / 0.5 / 1; the first 20 carry the fake genetic signal gPC1 = h / n_hyb."""
    rng = np.random.default_rng(seed)
    h = np.arange(n_hyb)
    m = rng.choice([0.0, 0.5, 1.0], size=(n_hyb, n_markers))
    m[:, :20] = np.round(2 * h / n_hyb)[:, None] / 2 * np.ones((1, 20))
    m[:, :20] = np.where(rng.random((n_hyb, 20)) < 0.15, 1 - m[:, :20], m[:, :20])
    df = pd.DataFrame(m, columns=[f"S{i}_{1000 + i}" for i in range(n_markers)]).astype("float32")
    df.insert(0, "Hybrid", [f"P{i}/T{i % 5}" for i in h])
    return df.iloc[:-3]          # 3 hybrids without markers -> NaN geno_gv


@pytest.fixture()
def geno_root(root):
    fake_markers().to_parquet(root / "processed" / "genotype_markers.parquet", index=False)
    from g2f.models.genomic import _read_markers
    _read_markers.cache_clear()
    return root


def test_marker_ridge_and_no_leak(geno_root):
    from g2f.config import load_config
    from g2f.data import load_train
    from g2f.features.genetic import add_genetic_score, prepare_split
    from g2f.splits import validation_split

    cfg = load_config("lgbm_geno_gv")
    assert cfg["genetic_score"]["enabled"] and not load_config("lgbm_baseline").get("genetic_score")
    df = load_train(cfg)
    fit, val = validation_split(df, cfg, 2024)

    f2, v2 = add_genetic_score(cfg, fit, val)
    assert len(f2) == len(fit) and len(v2) == len(val) and "geno_gv" not in fit.columns
    assert v2.geno_gv.isna().sum() == (~val.hybrid.isin(fake_markers().Hybrid)).sum() > 0
    assert f2.geno_gv.notna().mean() > 0.85                       # out-of-fold score for fit rows
    ok = v2.geno_gv.notna()
    assert np.corrcoef(v2.geno_gv[ok], v2.geno_pc_01[ok])[0, 1] > 0.5   # picks up the genetic signal

    # Leak check: scrambling the validation year's yields must not change its geno_gv
    scrambled = val.assign(yield_mg_ha=val.yield_mg_ha.sample(frac=1, random_state=3).values)
    _, v3 = add_genetic_score(cfg, fit, scrambled, verbose=False)
    np.testing.assert_allclose(v2.geno_gv, v3.geno_gv)
    # The fit rows' out-of-fold score never uses its own year: changing only 2014's yields leaves the
    # 2014 rows' geno_gv unchanged (fixed alpha so the LOO alpha choice cannot move) but changes other years'.
    fixed = load_config("lgbm_geno_gv", overrides={"genetic_score": {"alphas": [100.0]}})
    fa, _ = add_genetic_score(fixed, fit, val, verbose=False)
    fit_b = fit.assign(yield_mg_ha=np.where(fit.year == 2014, fit.yield_mg_ha[::-1].values, fit.yield_mg_ha))
    fb, _ = add_genetic_score(fixed, fit_b, val, verbose=False)
    y14 = (fit.year == 2014).to_numpy()
    np.testing.assert_allclose(fa.geno_gv[y14], fb.geno_gv[y14])
    assert not np.allclose(fa.geno_gv[~y14].fillna(0), fb.geno_gv[~y14].fillna(0))
    # prepare_split is a no-op without genetic_score
    base = load_config("lgbm_baseline")
    f5, v5 = prepare_split(base, fit, val)
    assert "geno_gv" not in f5.columns and f5 is fit and v5 is val


def test_genetic_score_end_to_end(geno_root):
    from g2f.config import load_config
    from g2f.data import load_test, load_train
    from g2f.features.genetic import prepare_split
    from g2f.models.gbdt import GbdtModel, tune, validate
    from g2f.results_log import log_run, new_run
    from g2f.splits import final_fit_rows, holdout_split
    from g2f.submission import make_submission

    cfg = load_config("lgbm_geno_gv", overrides={"params": {"n_estimators": 50}})
    df = load_train(cfg)
    assert "geno_gv" not in df.columns                       # never a fixed column: built per split
    m = log_run(new_run(cfg, desc="geno_gv", owner="sa"), cfg, validate(cfg, df, verbose=False))
    assert m["r_val_mean"] > 0
    study = tune(cfg, df, n_trials=1)
    assert study.best_value > 0

    # notebook 90 flow: holdout, then final fit on 2014-2025 with geno_gv from those years only
    fit, hold = prepare_split(cfg, *holdout_split(df, cfg))
    assert fit.year.max() == 2024 and hold.geno_gv.notna().any()
    test = load_test(cfg)
    fit_all, test_g = prepare_split(cfg, final_fit_rows(df, cfg), test)
    model = GbdtModel(cfg).fit(fit_all)
    assert "geno_gv" in model.num_cols
    sub, _ = make_submission(test_g, model.predict(test_g), "lgbm", save=False)
    assert len(sub) == 8230


def test_final_config_and_template_lookup(root, monkeypatch, tmp_path):
    import zipfile

    from g2f import submission
    from g2f.config import load_config

    final = load_config("final")
    assert final["model"] == "lgbm" and final["params"]["n_estimators"] > 0
    assert final["split"]["holdout_open"] is True
    if final.get("genetic_score", {}).get("enabled"):
        assert final["genetic_score"] == load_config("lgbm_geno_gv")["genetic_score"]

    monkeypatch.setattr(submission, "COLAB_DATA_DIR", tmp_path / "content_data")
    with pytest.raises(FileNotFoundError):
        submission.find_template()
    tpl = pd.DataFrame({"Env": ["A_2026"], "Hybrid": ["P1/T1"], "Yield_Mg_ha": [np.nan]})
    # 1) found inside a zip in G2F_project/ -> extracted to raw/
    with zipfile.ZipFile(root / "testing.zip", "w") as z:
        z.writestr("Testing_data/1_Submission_Template_2026.csv", tpl.to_csv(index=False))
    path = submission.find_template()
    assert path == root / "raw" / "1_Submission_Template_2026.csv" and path.exists()
    path.unlink()
    (root / "testing.zip").unlink()
    # 2) found where notebook 00 unzips (/content/data)
    (tmp_path / "content_data").mkdir()
    tpl.to_csv(tmp_path / "content_data" / "1_Submission_Template_2026.csv", index=False)
    assert submission.find_template().parent == tmp_path / "content_data"
    assert submission.load_template().shape == (1, 3)
