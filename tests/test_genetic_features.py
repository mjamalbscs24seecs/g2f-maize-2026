"""Genetic feature options: number of genetic PCs and parent effects."""
import numpy as np
import pandas as pd
import pytest
from test_smoke import geno_root, root  # noqa: F401  (fixtures)

from g2f.config import load_config
from g2f.data import feature_columns, load_train


@pytest.mark.parametrize("n, kept", [(10, 10), (20, 20), (0, 0), (None, 50)])
def test_pc_limit(n, kept):
    df = pd.DataFrame(np.zeros((3, 50)), columns=[f"geno_pc_{i:02d}" for i in range(1, 51)]).assign(geno_gv=0.0)
    cfg = {"cat_cols": [], **({} if n is None else {"n_geno_pcs": n})}
    nums, _ = feature_columns(df, cfg)
    assert [c for c in nums if c.startswith("geno_pc_")] == [f"geno_pc_{i:02d}" for i in range(1, kept + 1)]
    assert "geno_gv" in nums
