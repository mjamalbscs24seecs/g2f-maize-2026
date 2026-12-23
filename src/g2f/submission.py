"""Build and check the competition CSV. Owner: Member D."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import P

N_TEST_ROWS = 8230        # official template since 14 Dec 2026; the first version had 9,489 rows
TEMPLATE_NAME = "1_Submission_Template_2026.csv"
COLAB_DATA_DIR = Path("/content/data")      # where notebook 00 unzips the raw files


def template_search_dirs() -> list[Path]:
    return [P.raw, COLAB_DATA_DIR, P.root, P.root / "data"]


def find_template(extract: bool = True) -> Path:
    """Path of 1_Submission_Template_2026.csv. Looks in G2F_project/raw/, /content/data (notebook 00),
    G2F_project/ and G2F_project/data/. If it is in none of them but sits inside a .zip in G2F_project/,
    it is extracted to G2F_project/raw/ (on Drive, so later sessions find it). Raises if not found, so the
    row-order check can never be skipped silently."""
    for d in template_search_dirs():
        if (d / TEMPLATE_NAME).exists():
            return d / TEMPLATE_NAME
    if extract and P.root.exists():
        import zipfile
        for zp in sorted(P.root.glob("*.zip")):
            with zipfile.ZipFile(zp) as z:
                hit = [m for m in z.namelist() if Path(m).name == TEMPLATE_NAME]
                if hit:
                    P.raw.mkdir(parents=True, exist_ok=True)
                    dest = P.raw / TEMPLATE_NAME
                    with z.open(hit[0]) as src, open(dest, "wb") as dst:
                        dst.write(src.read())
                    print(f"extracted {TEMPLATE_NAME} from {zp.name} to {dest}")
                    return dest
    raise FileNotFoundError(
        f"{TEMPLATE_NAME} not found in {[str(d) for d in template_search_dirs()]} or in a .zip in {P.root}. "
        "Run notebook 00 in this Colab session, or copy the template to G2F_project/raw/.")


def load_template() -> pd.DataFrame:
    path = find_template()
    print("template:", path)
    return pd.read_csv(path)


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
    refresh = "Get the current test files (14 Dec 2026 or later) and rerun notebook 00."
    assert len(sub) == N_TEST_ROWS, f"{len(sub)} rows, expected {N_TEST_ROWS}. {refresh}"
    assert sub["Yield_Mg_ha"].notna().all(), "missing predictions"
    assert np.isfinite(sub["Yield_Mg_ha"]).all(), "non-finite predictions"
    assert (sub["Yield_Mg_ha"] >= 0).all(), "negative predictions"
    assert sub["Yield_Mg_ha"].max() < 30, "prediction above 30 Mg/ha, check units"
    assert not sub.duplicated(["Env", "Hybrid"]).any(), "duplicate (Env, Hybrid) rows"
    if template is not None:
        assert len(template) == N_TEST_ROWS, f"template has {len(template)} rows, expected {N_TEST_ROWS}. {refresh}"
        assert sub[["Env", "Hybrid"]].reset_index(drop=True).equals(
            template[["Env", "Hybrid"]].reset_index(drop=True)), "row order differs from the template"
    else:
        print("WARNING: no template given, so the row order was NOT checked. Pass template=load_template().")
    m = sub["Yield_Mg_ha"].mean()
    if not 6 <= m <= 14:
        print(f"WARNING: mean prediction {m:.2f} Mg/ha is far from the training mean (about 9.75)")
    print(f"submission OK: {len(sub)} rows, mean {m:.2f}, range {sub.Yield_Mg_ha.min():.2f}-{sub.Yield_Mg_ha.max():.2f}")
