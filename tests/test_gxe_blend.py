"""experiments/gxe_blend.py: honest test seasons, the choice of the setting, the blend and the report."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import gxe_blend as gb  # noqa: E402


def table(years, n_hybrids=50, n_new=30):
    """Two fields per season. Half of a season's hybrids also grew in the other seasons."""
    rows = []
    for year in years:
        hybrids = [f"H{i}" for i in range(n_hybrids)] + [f"N{year}_{i}" for i in range(n_new)]
        for state in ("IA", "TX"):
            rows.append(pd.DataFrame({"env": f"{state}H1_{year}", "hybrid": hybrids, "year": year}))
    df = pd.concat(rows, ignore_index=True)
    return df.assign(**{gb.Y: np.random.default_rng(0).normal(10, 1, len(df))})


def test_no_test_season_sees_its_own_yields_or_2025():
    df = table(range(2014, 2026))
    for season in gb.SEASONS:
        fit, new = gb.split(df, season)
        assert set(new["year"]) == {season}
        assert season not in set(fit["year"]) and fit["year"].max() < 2025
        if season in gb.FORWARD:
            assert fit["year"].max() < season
    with pytest.raises(ValueError, match="holdout"):
        gb.split(df, 2025)


def test_rebuilt_season_knows_only_a_fifth_of_its_hybrids():
    fit, new = gb.split(table(range(2014, 2025)), 2016)
    known = new["hybrid"].drop_duplicates().isin(fit["hybrid"])
    assert known.mean() == pytest.approx(gb.KNOWN_SHARE)


def test_setting_changes_only_for_a_clear_gain():
    other = "noise3_state1_distance"

    def r(gain):
        cols = {(k, w): [0.3 + (0.1 * w if w <= 0.7 else 0) + (gain if k == other else 0)] * len(gb.SEASONS)
                for k in (gb.TODAY, other) for w in gb.SHARES}
        return pd.DataFrame(cols, index=gb.SEASONS)

    assert gb.choose(r(0.004), gb.SEASONS) == (gb.TODAY, 0.7)
    assert gb.choose(r(0.006), gb.SEASONS) == (other, 0.7)
    lucky = r(0.0)
    lucky.loc[2022, other] = 0.9                                 # good only in the season that is left out
    assert gb.choose(lucky, [s for s in gb.SEASONS if s != 2022]) == (gb.TODAY, 0.7)


def test_blend_uses_trees_where_markers_are_missing_and_keeps_the_level_of_the_first_file():
    env = pd.Series(["A"] * 4 + ["B"] * 4)
    trees, genetic = np.array([1., 2, 3, 4, 9, 7, 5, 3]), np.array([4., 3, 2, 1, 0, 1, 2, np.nan])
    np.testing.assert_allclose(gb.blend(env, trees, genetic, 0.0), gb.zscore(env, trees))
    score = gb.blend(env, trees, genetic, 1.0)
    np.testing.assert_allclose(score[:7], gb.zscore(env, genetic)[:7])
    assert score[7] == gb.zscore(env, trees)[7]

    first = pd.DataFrame({"Env": env, "Yield_Mg_ha": [8., 9, 10, 11, 5, 5.5, 6, 7]})
    pred = gb.to_yield(env, score, first)
    for e in ("A", "B"):
        here = (env == e).to_numpy()
        assert (np.argsort(pred[here]) == np.argsort(score[here])).all()
        assert pred[here].mean() == pytest.approx(first.Yield_Mg_ha[here].mean())
        assert pred[here].std() == pytest.approx(first.Yield_Mg_ha[here].std(ddof=0))


@pytest.mark.parametrize("useful", [True, False])
def test_report_applies_the_rule(tmp_path, capsys, useful):
    rng = np.random.default_rng(1)
    for season in gb.SEASONS:
        new = gb.split(table(range(2014, 2025)), season)[1].reset_index(drop=True)

        def noisy(noise):
            return new[gb.Y] + rng.normal(0, noise, len(new))

        for seed in gb.SEEDS:
            gb.save(tmp_path / f"{gb.CENTRED}__{season}__s{seed}.parquet", new, noisy(3))
            gb.save(tmp_path / f"{gb.READY}__{season}__s{seed}.parquet", new, noisy(4))
        gb.save(tmp_path / f"ridge__{season}.parquet", new, noisy(2))
        gb.save(tmp_path / f"{gb.TODAY}__{season}.parquet", new, noisy(0.5) if useful else rng.normal(size=len(new)))
    gb.report(tmp_path, tmp_path)
    choice = json.loads((tmp_path / "choice.json").read_text())
    assert choice["passed"] is useful and choice["setting"] == gb.TODAY
    assert choice["share"] >= 0.8 if useful else choice["share"] <= 0.2
    assert ("PASSED" if useful else "FAILED") in capsys.readouterr().out
