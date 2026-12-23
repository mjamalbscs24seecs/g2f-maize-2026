"""experiments/stage2_genetics.py: resuming, the recipe choice and the sealed 2025 holdout."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_smoke import geno_root, root  # noqa: F401  (fixtures)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import stage2_genetics as s2  # noqa: E402

from g2f.config import load_config  # noqa: E402
from g2f.data import load_train  # noqa: E402
from g2f.paths import P  # noqa: E402


@pytest.fixture()
def table(geno_root):  # noqa: F811
    return load_train(load_config("lgbm_centred"))


def test_fingerprint_sees_changed_data(table):
    before = s2.data_fingerprint(table)
    assert s2.data_fingerprint(table.copy()) == before
    pc = "geno_pc_01"
    swapped = table.assign(**{pc: table[pc].to_numpy()[::-1]})             # same rows, columns and yield total
    assert s2.data_fingerprint(swapped)["table"] != before["table"]
    assert s2.data_fingerprint(table.rename(columns={pc: "geno_pc_99"}))["table"] != before["table"]
    m = pd.read_parquet(P.genotype_markers)
    num = m.select_dtypes("number").columns[0]
    m.assign(**{num: m[num].to_numpy() + 1}).to_parquet(P.genotype_markers)
    after = s2.data_fingerprint(table)
    assert after["markers"] != before["markers"] and after["table"] == before["table"]


def test_other_settings_are_refused(tmp_path):
    s2.check_settings(tmp_path, {"table": "a"})
    s2.check_settings(tmp_path, {"table": "a"})
    with pytest.raises(SystemExit):
        s2.check_settings(tmp_path, {"table": "b"})


def test_holdout_is_refused_before_anything_is_written(tmp_path):
    with pytest.raises(SystemExit):
        s2.run(tmp_path / "o", "genetics", [2024, 2025], [42], [s2.CENTRED], 1)
    assert not (tmp_path / "o").exists()


def test_choice_compares_the_same_fields():
    idx = pd.MultiIndex.from_product([[2021, 2022], list("abc")], names=["year", "env"])
    er = pd.DataFrame({"good": [0.6, 0.5, 0.1] * 2, "gaps": [0.5, 0.4, np.nan] * 2}, index=idx)
    assert er.groupby("year").mean().mean().idxmax() == "gaps"             # the unfair comparison
    choice = s2.choice_scores(er)
    assert choice.idxmax() == "good"
    np.testing.assert_allclose(choice[["good", "gaps"]], [0.55, 0.45])
    dead = er.assign(dead=[np.nan] * 3 + [0.9] * 3)                         # no score at all in 2021
    assert np.isnan(s2.choice_scores(dead)["dead"]) and s2.choice_scores(dead).idxmax() == "good"
