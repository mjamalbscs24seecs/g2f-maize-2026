"""Options of the genetic model that were added for the second queue."""
import json

import numpy as np
import pytest
from test_autoresearch import ev, roots  # noqa: F401  (fixture)

from autoresearch.candidate import START, change
from autoresearch.lib.plots import plot_variance

NEW = [{"gxe": {"replicate_noise": True}}, {"gxe": {"replicate_noise": True, "scale": True}},
       {"gxe": {"simple_interaction": True, "env_sim": 0.5}}, {"gxe": {"tester": 0.5}}]


@pytest.mark.parametrize("patch", NEW, ids=lambda p: json.dumps(p))
def test_option_gives_valid_scores_that_differ_from_the_start(roots, patch):  # noqa: F811
    recipes = {"incumbent": START, "candidate": change(START, patch)}
    out = ev.season((str(roots / "search"), str(roots / "static"), 2021, recipes, [42], False, 1))
    assert np.isfinite(out["candidate"]).all() and not np.allclose(out["candidate"], out["incumbent"])


def test_plot_variance_finds_the_noise_of_the_plots(roots):  # noqa: F811
    fit, _, aux, cfg, _ = ev.split_year(roots / "search", 2022, 1, False)
    v = plot_variance(fit, aux, cfg["target"]).groupby("env")["plot_var"].first()
    assert v.notna().all() and v.between(0.5, 20).all()
