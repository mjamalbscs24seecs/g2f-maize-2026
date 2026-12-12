"""Build and check the competition CSV. Owner: Member D."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import P

N_TEST_ROWS = 9489


def make_submission(test_df: pd.DataFrame, pred, model_name: str, template: pd.DataFrame | None = None,
                    save: bool = True) -> tuple[pd.DataFrame, Path | None]:
    """test_df = g2f.data.load_test(cfg) (template order). Returns (submission, path)."""
    pred = np.asarray(pred, float)
    sub = pd.DataFrame({"Env": test_df["env"].values, "Hybrid": test_df["hybrid"].values, "Yield_Mg_ha": pred})
    check_submission(sub, template)
    path = None
    if save:
        P.submissions.mkdir(parents=True, exist_ok=True)
        path = P.submissions / f"submission_{dt.date.today():%Y%m%d}_{model_name}.csv"
        sub.to_csv(path, index=False)
        print("saved", path)
    return sub, path


def check_submission(sub: pd.DataFrame, template: pd.DataFrame | None = None) -> None:
    assert list(sub.columns) == ["Env", "Hybrid", "Yield_Mg_ha"], f"columns are {list(sub.columns)}"
    assert len(sub) == N_TEST_ROWS, f"{len(sub)} rows, expected {N_TEST_ROWS}"
    assert sub["Yield_Mg_ha"].notna().all(), "missing predictions"
    assert np.isfinite(sub["Yield_Mg_ha"]).all(), "non-finite predictions"
    assert (sub["Yield_Mg_ha"] >= 0).all(), "negative predictions"
    assert sub["Yield_Mg_ha"].max() < 30, "prediction above 30 Mg/ha, check units"
    assert not sub.duplicated(["Env", "Hybrid"]).any(), "duplicate (Env, Hybrid) rows"
    if template is not None:
        assert sub[["Env", "Hybrid"]].reset_index(drop=True).equals(
            template[["Env", "Hybrid"]].reset_index(drop=True)), "row order differs from the template"
    m = sub["Yield_Mg_ha"].mean()
    if not 6 <= m <= 14:
        print(f"WARNING: mean prediction {m:.2f} Mg/ha is far from the training mean (about 9.75)")
    print(f"submission OK: {len(sub)} rows, mean {m:.2f}, range {sub.Yield_Mg_ha.min():.2f}-{sub.Yield_Mg_ha.max():.2f}")
