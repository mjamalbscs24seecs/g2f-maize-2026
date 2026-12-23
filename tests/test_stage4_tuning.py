"""Stage 4 script: which config is written, and which saved files are trusted. Uses made-up predictions."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

spec = importlib.util.spec_from_file_location(
    "stage4_tuning", Path(__file__).resolve().parents[1] / "experiments" / "stage4_tuning.py")
s4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s4)

NOISE = {"lgbm_centred": 1.0, "xgb_centred": 2.0, "lgbm_absolute": 1.5, "ridge": 1.5}


def report(out, monkeypatch, noise):
    """Save predictions = yield + noise for every candidate, then run the report with --write-configs."""
    rng = np.random.default_rng(0)
    base = pd.DataFrame([(f"E{e}_{y}", f"h{h}", y) for y in (2023, 2024) for e in range(8) for h in range(40)],
                        columns=["env", "hybrid", "year"])
    base["yield_mg_ha"] = rng.normal(10, 1, len(base))
    for name, sd in {**NOISE, **noise}.items():
        rec = s4.recipe(name.split("_")[0], {"from": name})
        (out / f"{name}.json").write_text(json.dumps(
            {"settings": {"features": "genetics", "seeds": [1, 2], "recipe": rec}, "trials": 30}))
        p = base.assign(pred=base["yield_mg_ha"] + rng.normal(0, sd, len(base)))
        for y, g in p.groupby("year"):
            g.to_parquet(out / f"{name}_{y}.parquet", index=False)
    monkeypatch.setattr(s4, "CONFIG_DIR", out)
    s4.run_report(SimpleNamespace(out=out, write_configs=True))


def test_xgb_is_judged_against_untuned_xgb(tmp_path, monkeypatch):
    # tuned XGBoost is worse than LightGBM but better than untuned XGBoost: tuning helped, so it is kept
    report(tmp_path, monkeypatch, {"lgbm_tuned": 0.3, "xgb_tuned": 1.4})
    for name in ("lgbm_tuned", "xgb_tuned"):
        cfg = yaml.safe_load((tmp_path / f"{name}.yaml").read_text())
        assert cfg["params"] == {"from": name} and cfg["seeds"] == [1, 2]


def test_failed_tuning_never_repeats_a_model(tmp_path, monkeypatch):
    report(tmp_path, monkeypatch, {"lgbm_tuned": 3.0, "xgb_tuned": 6.0})
    assert not (tmp_path / "lgbm_tuned.yaml").exists()           # it would equal lgbm_centred
    text = (tmp_path / "xgb_tuned.yaml").read_text()
    assert yaml.safe_load(text)["params"] == {"from": "xgb_centred"} and "UNTUNED" in text


def test_predictions_without_settings_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(s4, "tuned_params", lambda *a: ({}, 1))
    (tmp_path / "ridge_2023.parquet").touch()
    with pytest.raises(SystemExit, match="settings are unknown"):
        s4.run_confirm(SimpleNamespace(out=tmp_path, features="genetics", seeds=[1], jobs=1))
