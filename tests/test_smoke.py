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
    test = pd.concat([test] * 80, ignore_index=True).head(9489)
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
    with pytest.raises(HoldoutLockedError):
        holdout_split(df, cfg)
    with pytest.raises(HoldoutLockedError):
        final_fit_rows(df, cfg)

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
    assert path.exists() and list(sub.columns) == ["Env", "Hybrid", "Yield_Mg_ha"] and len(sub) == 9489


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
