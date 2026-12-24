"""GxeModel on made-up data: exact solution, state effects, gene combinations, no leakage, fallbacks."""
import numpy as np
import pandas as pd
import pytest

from g2f.models.genomic import MarkerRidge, env_deviation
from g2f.models.gxe import GxeModel

Y = "yield_mg_ha"
SEEN, NEW = np.arange(300), np.arange(300, 400)      # hybrids of the training seasons and of the new season


def marker_table(rng, n_markers, n_hybrids=400):
    x = rng.choice([0, 0.5, 1], (n_hybrids, n_markers)).astype("float32")
    return pd.DataFrame(x, index=[f"P{i}/T" for i in range(n_hybrids)])


def trials(rng, markers, value, years, pool, size=80, noise=0.5):
    """One field per state and year. value[state] is the true yield of every hybrid in that state."""
    rows = []
    for year in years:
        for state in value:
            h = rng.choice(pool, size, replace=False)
            y = 10 + rng.normal() + value[state][h] + rng.normal(0, noise, size)
            rows.append(pd.DataFrame({"env": f"{state}H1_{year}", "hybrid": markers.index[h], "year": year, Y: y}))
    return pd.concat(rows, ignore_index=True)


def field_r(df, score):
    return df.assign(p=score).groupby("env")[["p", Y]].apply(lambda g: g.p.corr(g[Y])).mean()


def ridge_score(markers, fit, new):
    return MarkerRidge().fit(markers, fit["hybrid"], env_deviation(fit, Y)).predict(markers, new["hybrid"])


@pytest.fixture()
def linear():
    """Additive genes with one general part and one part per state."""
    rng = np.random.default_rng(1)
    markers = marker_table(rng, 20)
    x = markers.to_numpy() - 0.5
    general = x @ rng.normal(size=20)
    value = {s: general + 1.5 * x @ rng.normal(size=20) for s in ("IA", "TX")}
    return markers, trials(rng, markers, value, range(2014, 2020), SEEN), trials(rng, markers, value, [2020], NEW)


def test_same_answer_as_solving_the_full_system():
    rng = np.random.default_rng(0)
    markers = marker_table(rng, 30, 60)
    value = {s: markers.to_numpy() @ rng.normal(size=30) for s in ("IA", "TX", "NE")}
    fit = trials(rng, markers, value, [2014, 2015], np.arange(40), size=25)
    new = trials(rng, markers, value, [2016], np.arange(20, 60), size=25)
    state, season, field, noise = 0.7, 0.3, 0.9, 4.0

    x = markers.to_numpy(float)                      # DNA of every hybrid, also of the new ones
    centre, n = x.mean(axis=0), len(x)
    scale = ((x - centre) ** 2).sum(axis=1).mean()
    width = np.median([((x[i] - x[j]) ** 2).sum() for i in range(n) for j in range(i)])

    def cov(a, b, same_season):
        xa, xb = (markers.loc[d.hybrid].to_numpy(float) - centre for d in (a, b))
        dist = ((xa[:, None] - xb[None]) ** 2).sum(axis=2)
        ea, eb = a.env.to_numpy()[:, None], b.env.to_numpy()[None]
        fields = 1 + state * (ea.astype("U2") == eb.astype("U2"))
        if same_season:
            fields = fields + season * (a.year.to_numpy()[:, None] == b.year.to_numpy()) + field * (ea == eb)
        return (0.5 * xa @ xb.T / scale + 0.5 * np.exp(-dist / width)) * fields

    exact = cov(new, fit, False) @ np.linalg.solve(cov(fit, fit, True) + noise * np.eye(len(fit)),
                                                   env_deviation(fit, Y))
    fast = GxeModel(state=state, season=season, field=field, noise=noise, tol=1e-6).fit(markers, fit).predict(
        markers, new)
    np.testing.assert_allclose(fast, exact, atol=1e-3)


def test_learns_state_effects(linear):
    markers, fit, new = linear
    gxe, no_state = (field_r(new, GxeModel(state=s).fit(markers, fit).predict(markers, new)) for s in (0.5, 0))
    one_score = field_r(new, ridge_score(markers, fit, new))
    assert gxe > max(one_score, no_state) + 0.1, (gxe, one_score, no_state)


def test_learns_gene_combinations():
    rng = np.random.default_rng(2)
    markers = marker_table(rng, 6)
    x = markers.to_numpy() * 2 - 1
    value = {s: 2 * x[:, 0] * x[:, 1] + 2 * x[:, 2] * x[:, 3] for s in ("IA", "TX")}      # no marker works alone
    fit, new = trials(rng, markers, value, range(2014, 2020), SEEN), trials(rng, markers, value, [2020], NEW)
    gxe = field_r(new, GxeModel().fit(markers, fit).predict(markers, new))
    additive = field_r(new, ridge_score(markers, fit, new))
    assert gxe > 0.6 and gxe > additive + 0.3, (gxe, additive)


def test_new_yields_and_row_order_do_not_matter(linear):
    markers, fit, new = linear
    model = GxeModel(tol=1e-5).fit(markers, fit)
    score = model.predict(markers, new)
    np.testing.assert_array_equal(model.predict(markers, new.assign(**{Y: -99.0})), score)
    np.testing.assert_array_equal(model.predict(markers, new.drop(columns=Y)), score)
    shuffled = GxeModel(tol=1e-5).fit(markers, fit.sample(frac=1, random_state=0))
    order = np.random.default_rng(0).permutation(len(new))
    np.testing.assert_allclose(shuffled.predict(markers, new.iloc[order]), score[order], atol=1e-3)


def test_shuffled_yields_give_no_signal(linear):
    markers, fit, new = linear
    rng = np.random.default_rng(3)
    fake = fit.assign(**{Y: fit.groupby("env")[Y].transform(lambda y: rng.permutation(y.to_numpy()))})
    assert abs(field_r(new, GxeModel().fit(markers, fake).predict(markers, new))) < 0.2


def test_unknown_state_and_missing_markers(linear):
    markers, fit, new = linear
    model = GxeModel().fit(markers, fit)
    iowa = new[new.env == "IAH1_2020"].reset_index(drop=True)
    a, b = (model.predict(markers, iowa.assign(env=e)) for e in ("ZZH1_2020", "QQH1_2020"))
    np.testing.assert_array_equal(a, b)                       # no earlier field there: the general effect only
    assert np.isfinite(a).all() and not np.allclose(a, model.predict(markers, iowa), atol=1e-3)
    some = iowa.assign(hybrid=iowa.hybrid.where(iowa.index != 0, "NO/MARKERS"))
    score = model.predict(markers, some)
    assert np.isnan(score[0]) and np.isfinite(score[1:]).all()


def test_training_rows_without_yield_or_markers_are_ignored(linear):
    markers, fit, new = linear
    extra = pd.DataFrame({"env": "IAH1_2014", "year": 2014, "hybrid": ["NO/MARKERS", "P1/T"], Y: [99.0, np.nan]})
    np.testing.assert_allclose(GxeModel().fit(markers, pd.concat([fit, extra])).predict(markers, new),
                               GxeModel().fit(markers, fit).predict(markers, new), atol=1e-6)
    with pytest.raises(ValueError, match="no training row"):
        GxeModel().fit(markers, extra)


def test_distance_link_borrows_from_near_fields(linear):
    markers, fit, new = linear
    place = {"IA": (42.0, -93.0), "TX": (30.0, -96.0), "IL": (41.0, -90.0)}

    def located(df):
        return df.assign(lat=df.env.str[:2].map(lambda s: place[s][0]), lon=df.env.str[:2].map(lambda s: place[s][1]))

    model = GxeModel(link="distance").fit(markers, located(fit))
    iowa = new[new.env == "IAH1_2020"]
    score = {s: model.predict(markers, located(iowa.assign(env=f"{s}H1_2020"))) for s in place}
    assert np.corrcoef(score["IL"], score["IA"])[0, 1] > np.corrcoef(score["IL"], score["TX"])[0, 1] + 0.05
    with pytest.raises(ValueError, match="link"):
        GxeModel(link="river")
