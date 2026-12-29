"""Comparing connections between types, and simulating how complete they are."""

import numpy as np
import pandas as pd
import pytest

from scipy.stats import ttest_ind

import cocoa as cc

from cocoa.labels import as_list

X, Y = ["x_left", "x_right"], ["y_left", "y_right"]
SIDES = [X, Y]


def brain(name, seed, n_types=100, change=None, complete=1.0):
    """Two neurons of each type per side. Sides differ more than by chance, as in real brains."""
    rng = np.random.default_rng(seed)
    strength = np.random.default_rng(0).gamma(0.5, 60, (n_types, n_types))  # the same in all brains
    if change:
        strength[change[0]] *= change[1]
    ids = {(side, t): (10_000 * s + 10 * t + 1, 10_000 * s + 10 * t + 2) for s, side in enumerate(("left", "right"), 1)
           for t in range(n_types)}
    rows = []
    for side in ("left", "right"):
        weight = rng.poisson(strength * rng.gamma(10, 0.1, strength.shape) * complete)
        for a, b in np.argwhere(weight):
            pre, post = ids[side, a], ids[side, b]
            some = rng.multinomial(weight[a, b], [0.25] * 4)
            rows += [(pre[i // 2], post[i % 2], w) for i, w in enumerate(some) if w]
    ann = pd.DataFrame([(i, side, f"T{t}") for (side, t), pair in ids.items() for i in pair], columns=["id", "side", "type"])
    edges = pd.DataFrame(rows, columns=["pre", "post", "weight"])
    return cc.Neurons(name, ann.id, edges=edges, annotations=ann, labels="type")


@pytest.fixture(scope="module")
def weights():
    """In y, T3 has no connections with 20 of the 100 types, and only half of the synapses were found."""
    y = brain("y", 2, change=((3, slice(5, 25)), 0), complete=0.5)
    return cc.type_connections(brain("x", 1), y, split_by="side", verbose=False)


# -------------------------------------------------------------- type_connections


def small(name, edges, sides=("left", "left", "right", "right"), types=("A", "B", "A", "B"), **kwargs):
    ann = pd.DataFrame({"id": range(1, len(types) + 1), "type": types, "side": sides})
    edges = pd.DataFrame(edges, columns=["pre", "post", "weight"])
    return cc.Neurons(name, ann.id, edges=edges, annotations=ann, labels="type", **kwargs)


def test_synapses_between_types():
    x = small("x", [(1, 2, 5), (3, 4, 6), (1, 4, 1), (2, 1, 2)])
    y = small("y", [(1, 2, 7), (9, 2, 100)])  # neuron 9 was not chosen
    with pytest.warns(UserWarning, match="2 of 4 neurons in 'y' have no connections"):
        w = cc.type_connections(x, y, verbose=False)
    assert w.to_dict("index") == {("A", "B"): {"x": 12, "y": 7}, ("B", "A"): {"x": 2, "y": 0}}
    assert w.index.names == ["pre", "post"]


def test_sides_are_those_of_the_postsynaptic_neuron(capsys):
    x = small("x", [(1, 2, 5), (3, 4, 6), (1, 4, 1), (2, 1, 2)])
    w = cc.type_connections(x, split_by="side", verbose=False)
    assert w.to_dict("index") == {
        ("A", "B"): {"x_left": 5, "x_right": 7}, ("B", "A"): {"x_left": 2, "x_right": 0}
    }
    w = cc.type_connections(x, split_by="side", across=True, verbose=False)
    assert w.loc[("A", "B", True)].tolist() == [0, 1] and w.loc[("A", "B", False)].tolist() == [5, 6]
    # Or of the presynaptic one
    w = cc.type_connections(x, split_by="side", group_of="pre", across=True)
    assert w.loc[("A", "B", True)].tolist() == [1, 0] and w.loc[("A", "B", False)].tolist() == [5, 6]
    assert "x_left: 2 neurons, 100% of their output synapses" in capsys.readouterr().out
    with pytest.raises(ValueError, match="must be pre or post"):
        cc.type_connections(x, group_of="left")
    # Also if the sides were chosen one by one
    ann, edges = x.annotations, x.edges
    left, right = (
        cc.Neurons("x", ann.id[ann.side == s], edges=edges, annotations=ann, labels="type", name=s) for s in ("left", "right")
    )
    apart = cc.type_connections(left, right, across=True, verbose=False)
    np.testing.assert_array_equal(apart, cc.type_connections(x, split_by="side", across=True, verbose=False))


def test_only_types_that_all_groups_have(capsys):
    """Otherwise, a connection would be missing because the neurons are."""
    x = small("x", [(1, 2, 5), (3, 4, 6), (5, 4, 9), (6, 4, 9)], ("left", "left", "right", "right", "right", "center"),
              ("A", "B", "A", "B", "C", "A"))
    w = cc.type_connections(x, split_by="side")
    assert list(w.index) == [("A", "B")] and w.iloc[0].tolist() == [5, 6]
    assert "x_right: 2 neurons, 25% of their input synapses are covered" in capsys.readouterr().out
    # y has a neuron, but none with a type that x has
    y = cc.Neurons("y", [2], edges=pd.DataFrame({"pre": [1], "post": [2], "weight": [1]}), labels={1: "A", 2: "Z"})
    with pytest.raises(ValueError, match="None of the types have neurons in all of x, y"):
        cc.type_connections(x, y, verbose=False)


def test_a_dataset_with_one_side():
    """As in docs/comparing.md. Connections from the missing side must not count for the others, either."""
    x = small("x", [(1, 2, 5), (3, 4, 6), (1, 4, 4)])
    right = cc.Neurons("h", [3, 4], edges=x.edges, annotations=x.annotations, labels="type")
    w = cc.type_connections(right, x, split_by="side", verbose=False)
    assert w.loc[("A", "B")].to_dict() == {"h_right": 6, "x_left": 5, "x_right": 10}
    w = cc.type_connections(right, x, split_by="side", across=True, verbose=False).xs(False, level="across")
    assert w.loc[("A", "B")].to_dict() == {"h_right": 6, "x_left": 5, "x_right": 6} and w.index.names == ["pre", "post"]


def test_neurons_that_cannot_be_compared():
    x = small("x", [(1, 2, 5), (3, 4, 6), (1, 5, 3)], ("left", "left", "right", "right", "right"), ("A", "B", "A", "B", None))
    middle = small("y", [(1, 2, 7), (3, 4, 1)], ("center",) * 4)
    with pytest.raises(ValueError, match="None of the neurons in y have a usable value of 'side'"):
        cc.type_connections(x, middle, split_by="side", verbose=False)
    # One of several sets has no neuron with a type
    ann = x.annotations
    some, other = (cc.Neurons("x", ids, edges=x.edges, annotations=ann, labels="type") for ids in ([1, 2, 3, 4], [5]))
    y = small("y", [(1, 2, 7), (3, 4, 1)])
    assert cc.type_connections(some, other, y, verbose=False).loc[("A", "B")].tolist() == [11, 8]


def test_connections_between_labels():
    e = pd.DataFrame({"pre": [1, 2, 1, 9], "post": [3, 3, 3, 3], "roi": ["AL", "AL", "LH", "AL"], "weight": [1, 2, 4, 8]})
    want = pd.DataFrame({"pre": "A", "post": "B", "roi": ["AL", "LH"], "weight": [3, 4]})
    table = pd.DataFrame({"dataset": "x", "id": [1, 2, 3, 4], "label": ["A", "A", "B", None]})
    for labels in ({1: "A", 2: "A", 3: "B"}, table):
        pd.testing.assert_frame_equal(cc.label_edges(e, labels), want, check_dtype=False)
    assert cc.label_edges(e.drop(columns="roi"), table).weight.tolist() == [7]
    # The first label counts, and no connections are fine
    twice = pd.concat([table.assign(label=None), table])
    pd.testing.assert_frame_equal(cc.label_edges(e, twice), want, check_dtype=False)
    assert list(cc.label_edges(e[:0], table)) == list(want)
    # Synapses in no neuropil count
    e.loc[2, "roi"] = None
    assert cc.label_edges(e, table).weight.tolist() == [3, 4]
    with pytest.raises(ValueError, match="from several datasets"):
        cc.label_edges(e, pd.concat([table, table.assign(dataset="y")]))


def test_drawing_for_types_is_the_same_as_for_neurons():
    e = pd.DataFrame({"pre": range(20), "post": range(100, 120), "weight": range(20)})
    types = cc.label_edges(e, {i: "A" if i < 100 else "B" for i in range(120)})
    a = cc.noise.sample(types, seen=0.4, target=0.5, n=4000).iloc[0]
    b = cc.noise.sample(e, seen=0.4, target=0.5, n=4000, seed=1).sum()
    assert a.mean() == pytest.approx(b.mean(), rel=0.02) and a.std() == pytest.approx(b.std(), rel=0.05)


# --------------------------------------------------------------------- agreement


def test_agreement():
    w = pd.DataFrame({"a": [1, 1, 1, 8, 30, 0], "b": [0, 2, 1, 4, 60, 5]}, pd.MultiIndex.from_product([["A"], range(6)]))
    g = cc.agreement(w, bins=[1, 10])
    g = g[g.reference == "a"].set_index("up_to")
    assert g.connections.tolist() == [3, 1, 1] and g.found.round(2).tolist() == [0.67, 1, 1]
    assert g["mean"].tolist() == [1, 4, 60] and g["median"].tolist() == [1, 4, 60]
    assert cc.agreement(w).connections.sum() == 10


# ------------------------------------------------------------------- differences


def test_real_differences_are_found(weights):
    d = cc.differences(weights, X, Y, baseline=SIDES)
    lost = pd.MultiIndex.from_product([["T3"], [f"T{i}" for i in range(5, 25)]])
    strong = d[d.index.isin(lost) & (d.expected > 30)]
    assert len(strong) > 2 and (strong.p < 0.001).all() and (strong.fold < 0.1).all()
    assert d.index[:2].isin(lost).all() and d.p.is_monotonic_increasing
    # It is that much weaker whatever else changes, and `ratio` says so without the other connections
    assert (strong.ratio < 0.1).all()
    # Half of the synapses is what to expect in y
    usual = d[d.index.get_level_values("pre") != "T3"]
    assert usual.expected.sum() == pytest.approx(usual[X].sum().sum() / 2, rel=0.1)
    assert usual.fold[usual.expected > 50].median() == pytest.approx(1, abs=0.1)


@pytest.mark.parametrize("scale", ["types", "total"])
def test_sides_of_a_brain_do_not_differ_more_than_usual(weights, scale):
    """Judged by the other brain, 5% of the connections should be below 0.05."""
    d = cc.differences(weights, "x_left", "x_right", baseline=SIDES[1:], scale=scale)
    assert 0.02 < (d.p < 0.05).mean() < 0.09 and not (d.q < 0.05).any()
    d = cc.differences(weights, ["x_left", "y_left"], ["x_right", "y_right"], baseline=SIDES, scale=scale)
    assert 0.02 < (d.p < 0.05).mean() < 0.09 and not (d.q < 0.05).any()


def test_types_with_more_neurons_in_one_dataset():
    """All connections of such a type are stronger, but not unusually so for this type."""
    rng = np.random.default_rng(0)
    pairs = pd.MultiIndex.from_product([[f"T{i}" for i in range(50)]] * 2, names=["pre", "post"])
    strength = rng.gamma(1, 50, 2500)
    w = pd.DataFrame({c: rng.poisson(strength) for c in [*X, *Y]}, pairs)
    w.loc["T7", Y] = w.loc["T7", Y].to_numpy() * 4
    assert (cc.differences(w, X, Y, baseline=SIDES).loc["T7"].p < 0.01).mean() < 0.1
    assert (cc.differences(w, X, Y, baseline=SIDES, scale="total").loc["T7"].p < 0.01).mean() > 0.8


def brains(change, seed=0, n_types=300, more=1):
    """Connections of two brains whose sides vary, where some are really different (`change`).

    y has `more` times as many synapses as x.
    """
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([[f"T{i}" for i in range(n_types)]] * 2, names=["pre", "post"])
    strength = np.exp(rng.normal(2, 1.7, len(index)))
    spread = 1.5 / strength.clip(3) ** 0.35  # weak ones vary more
    changed = np.where(rng.random(len(index)) < change, rng.choice([0.2, 5], len(index)), 1)
    factors = {}
    for name in ("x", "y"):
        size = np.exp(rng.normal(0, 0.3, (2, n_types)))
        factors[name] = np.outer(*size).ravel() * (changed * more if name == "y" else 1)
    w = {c: rng.poisson(strength * factors[c[0]] * rng.gamma(1 / spread**2, spread**2)) for c in (*X, *Y)}
    return pd.DataFrame(w, index), changed != 1


def test_findings_are_as_reliable_as_promised():
    """Strong connections that changed used to shift what was expected for all others of their types."""
    w, changed = brains(0.1)
    d = cc.differences(w, X, Y, baseline=SIDES)
    found = d[d.q < 0.1]
    wrong = ~pd.Series(changed, w.index).loc[found.index]
    assert len(found) > 500 and wrong.mean() < 0.12


def test_nothing_is_found_without_differences():
    w, _ = brains(0)
    d = cc.differences(w, X, Y, baseline=SIDES)
    assert 0.03 < (d.p < 0.05).mean() < 0.06 and (d.q < 0.1).sum() < 25  # of 45,000
    # One brain judged by the other
    d = cc.differences(w, *Y, baseline=[X])
    assert 0.03 < (d.p < 0.05).mean() < 0.07 and (d.q < 0.1).sum() < 5


@pytest.mark.parametrize("a, b", [(X, Y), (X[0], Y[0]), (Y, X)])
def test_datasets_of_different_size(a, b):
    """The deviations must be as symmetric as those between two sides, or hundreds seem unusual."""
    w, _ = brains(0, more=4)
    d = cc.differences(w, a, b, baseline=SIDES)
    assert 0.015 < (d.p < 0.05).mean() < 0.06 and (d.q < 0.1).sum() < 5
    assert d.expected.sum() == pytest.approx(d[as_list(b)].sum().sum(), rel=0.04)
    if a in SIDES:  # a single pair is somewhat lopsided still
        assert 0.35 < (d.fold[d.p < 0.01] > 1).mean() < 0.65
    w, changed = brains(0.1, more=4)
    found = cc.differences(w, X, Y, baseline=SIDES).query("q < 0.1")
    assert len(found) > 500 and (~pd.Series(changed, w.index).loc[found.index]).mean() < 0.12


def test_a_connection_that_does_not_change_with_its_types():
    """`fold` says how it differs from the others, and `ratio` that its strength is the same."""
    w, _ = brains(0)
    w.loc["T7", Y] = w.loc["T7", Y].to_numpy() * 4
    w.loc[("T7", "T9"), X + Y] = 300
    same = cc.differences(w, X, Y, baseline=SIDES).loc[("T7", "T9")]
    assert same.fold < 0.6 and same.ratio == pytest.approx(1, abs=0.15)


def test_the_order_of_groups_does_not_depend_on_that_of_neurons():
    x = small("x", [(1, 2, 5), (3, 4, 6)], ("right", "right", "left", "left"))
    assert list(cc.type_connections(small("z", [(1, 2, 5), (3, 4, 6)]), x, split_by="side", verbose=False)) == [
        "z_left", "z_right", "x_left", "x_right"
    ]


@pytest.mark.parametrize("change, error", [
    ({"b": ["y_left"]}, "as many groups in `a` as in `b`"),
    ({"b": ["y_left", "y_left"]}, "Each group can only be in one of the pairs"),
    ({"b": ["y_left", "z"]}, "no group 'z'. There are: x_left"),
    ({"baseline": SIDES[:1]}, "To compare 2 pairs of groups, `baseline` needs at least as many"),
    ({"scale": "none"}, "must be types or total"),
    ({"min_synapses": 100_000}, "The baseline has only 0 connections"),
])
def test_wrong_settings(weights, change, error):
    settings = {"a": X, "b": Y, "baseline": SIDES} | change
    with pytest.raises(ValueError, match=error):
        cc.differences(weights, **settings)


# ------------------------------------------------------------------------ t-test


def test_t_test_is_that_of_scipy_on_square_roots():
    w, _ = brains(0.1, more=1.3, n_types=60)
    d = cc.t_test(w, X, Y, scale=0.79)
    with pytest.warns(RuntimeWarning, match="Precision loss"):  # where both sides agree
        want = ttest_ind(np.sqrt(w[Y] * 0.79), np.sqrt(w[X]), axis=1)
    equal = np.isnan(want.statistic)
    np.testing.assert_allclose(d.t[~equal], want.statistic[~equal], rtol=1e-6)
    np.testing.assert_allclose(d.p[~equal], want.pvalue[~equal], rtol=1e-6)
    assert (d.t[equal] == 0).all() and (d.p[equal] == 1).all()
    # The ratio of totals by default
    assert cc.t_test(w, X, Y).t.equals(cc.t_test(w, X, Y, scale=w[X].sum().sum() / w[Y].sum().sum()).t)


def test_rules_of_berg_et_al():
    """The first row is their example, AVLP532 to CL110, before scaling the male by 0.79."""
    rows = [(12, 8, 8, 10), (50, 50, 100, 100), (50, 51, 63, 64), (3, 4, 5, 5), (3, 4, 5, 6), (0, 0, 40, 40), (4, 4, 0, 0)]
    w = pd.DataFrame(rows, columns=[*X, *Y], index=pd.MultiIndex.from_product([["A"], range(len(rows))]))
    d = cc.t_test(w, X, Y, scale=0.79, min_synapses=(8, 11)).reset_index(drop=True)
    assert d.t[0] == pytest.approx(-1.38, abs=0.005) and not d.different[0]
    assert np.isinf(d.t[[1, 5, 6]]).all() and (d.p[[1, 5, 6]] == 0).all()
    # Row 2 changes too little. Row 3 has less than 8 and 11, but row 4 does not
    assert d.noise.tolist() == [False, False, False, True, False, False, False]
    assert d.different.tolist() == [False, True, False, False, False, True, True]
    assert (d.ratio[1], d.ratio[6]) == (pytest.approx(79.5 / 50.5), pytest.approx(0.5 / 4.5))
    # Connections of other datasets do not count, nor does the number of groups
    more = pd.concat([w.assign(z=0), pd.DataFrame(0, w.index.set_levels(["Z"], level=0), w.columns).assign(z=9)])
    assert cc.t_test(more, X, Y, scale=0.79).q[:7].tolist() == d.q.tolist()
    assert (cc.t_test(more, X, Y).q[7:] == 1).all()
    w, _ = brains(0)
    assert cc.t_test(w.join(w[Y].add_suffix("_2")), X, [*Y, "y_left_2", "y_right_2"]).ratio.median() == pytest.approx(1, abs=0.1)
    with pytest.raises(ValueError, match="at least two groups"):
        cc.t_test(w, "x_left", Y)
    for a, b in ((["x_left"] * 2, Y), (X, ["x_left", "y_left"])):
        with pytest.raises(ValueError, match="only be used once"):
            cc.t_test(w, a, b)
    with pytest.raises(ValueError, match="no synapses in y_left, y_right"):
        cc.t_test(w.assign(y_left=0, y_right=0), X, Y)
    with pytest.raises(ValueError, match="no group 'z'"):
        cc.t_test(w, X, ["y_left", "z"])


# ------------------------------------------------------------------------- noise


COMPLETE = pd.DataFrame({"roi": ["AL(R)", "CA(R)", "AL(L)"], "roipre": [9, 8, 10], "totalpre": 10, "roipost": [5, 4, 0], "totalpost": 10})


def edges(weight=1000):
    return pd.DataFrame({"pre": 1, "post": [2, 2, 2, 3], "roi": ["AL_R", "MB_CA_R", "NotPrimary", "AL_R"], "weight": weight})


@pytest.mark.filterwarnings("ignore:.*unknown completeness")
def test_upscale():
    up = cc.noise.upscale(edges(), COMPLETE).set_index("post").weight
    average = (17 / 20) * (9 / 20)
    assert up[3] == pytest.approx(1000 / 0.45) and up[2] == pytest.approx(1000 / 0.45 + 1000 / 0.32 + 1000 / average)
    assert cc.noise.upscale(edges(), 0.5).weight.tolist() == [6000, 2000]
    assert cc.noise.upscale(edges(), {"AL_R": 0.5, "CA(R)": 0.25, "NotPrimary": 1}).weight.tolist() == [7000, 2000]


def test_draws_are_right_on_average_and_as_uncertain_as_in_truth():
    """In a made-up world where the true number of synapses is known."""
    rng = np.random.default_rng(0)
    truth = rng.integers(1, 300, 2_000_000)
    seen, other = rng.binomial(truth, 0.4), rng.binomial(truth, 0.5)
    want = other[seen == 30]
    drawn = cc.noise.sample(pd.DataFrame({"pre": [1], "post": [2], "weight": [30]}), seen=0.4, target=0.5, n=20_000)
    assert drawn.shape == (1, 20_000) and drawn.index.names == ["pre", "post"]
    assert drawn.to_numpy().mean() == pytest.approx(want.mean(), rel=0.03)
    assert drawn.to_numpy().std() == pytest.approx(want.std(), rel=0.04)


@pytest.mark.filterwarnings("ignore:.*unknown completeness")
def test_one_draw_can_replace_connections():
    e = edges([1, 0, 1, 500])
    drawn = cc.noise.sample(e, seen=COMPLETE, target={"AL(R)": 0.1, "CA(R)": 0.1, "NotPrimary": 0.1})
    assert list(drawn) == ["pre", "post", "weight"] and (drawn.weight > 0).all()
    assert drawn.set_index("post").weight[3] == pytest.approx(500 / 0.45 * 0.1, rel=0.3)
    assert drawn.equals(cc.noise.sample(e, seen=COMPLETE, target={"AL(R)": 0.1, "CA(R)": 0.1, "NotPrimary": 0.1}))
    assert len(cc.read_edges(drawn)) == len(drawn)
    # Nothing is made of nothing, and complete data stays as it is
    assert cc.noise.sample(e, target=1.0).weight.tolist() == [2, 500]


def test_thinner_data_is_like_data_that_was_less_complete():
    """Without adding noise that is in the data already."""
    rng = np.random.default_rng(0)
    truth = rng.integers(1, 100, 50_000)
    seen, less = rng.binomial(truth, 0.6), rng.binomial(truth, 0.2)
    e = pd.DataFrame({"pre": range(50_000), "post": -1, "weight": seen})
    thin, again = (f(e, seen=0.6, target=0.2, n=1)[0] for f in (cc.noise.thin, cc.noise.sample))
    assert (thin > 0).mean() == pytest.approx((less > 0).mean(), abs=0.01)
    assert (thin - truth * 0.2).std() == pytest.approx((less - truth * 0.2).std(), rel=0.02)
    assert (again - truth * 0.2).std() > (less - truth * 0.2).std() * 1.05
    assert (thin <= seen).all()


def test_neuropils_that_are_less_complete_already():
    with pytest.warns(UserWarning, match="25% of the synapses are in neuropils that are already less complete"):
        thin = cc.noise.thin(edges(), seen={"AL_R": 1, "CA(R)": 0.2, "NotPrimary": 1}, target=0.5)
    assert 1900 < thin.set_index("post").weight[2] < 2100
    with pytest.warns(UserWarning, match="25% of the synapses are in neuropils of unknown .* such as MB_CA_R. .* average, 60%"):
        cc.noise.upscale(edges(), {"AL_R": 0.4, "NotPrimary": 0.8})


@pytest.mark.parametrize("draw", [cc.noise.thin, cc.noise.sample])
def test_neuropils_that_the_target_does_not_have(draw):
    """Such as those outside of a dataset with a part of the brain. Nothing is left there."""
    target = pd.DataFrame({"roi": ["AL_R", "CA(R)"], "roipre": [10, 0], "totalpre": 10, "roipost": [5, 0], "totalpost": 10})
    e = edges()[lambda x: x.roi != "NotPrimary"]
    for some in (target, target.assign(totalpre=[10, 0], totalpost=[10, 0]), {"AL_R": 0.5, "CA(R)": 0}):
        assert draw(e, target=some).set_index("post").weight[2] == pytest.approx(500, rel=0.15)
    # The average is that of the neuropils it has
    with pytest.warns(UserWarning, match="They get the average, 50%"):
        left = draw(edges(), target={"AL_R": 0.5, "CA(R)": 0}).set_index("post").weight
    assert left[2] == pytest.approx(1000, rel=0.15)
    # But it is unknown for synapses that are there
    with pytest.warns(UserWarning, match="33% of the synapses are in neuropils of unknown completeness"):
        assert cc.noise.upscale(e, target).weight.tolist() == [4000, 2000]


def test_false_synapses():
    drawn = cc.noise.sample(edges(), seen=0.5, target=0.25, false=0.2, n=2000)
    assert drawn.mean(axis=1).tolist() == pytest.approx([1800, 600], rel=0.01)


@pytest.mark.parametrize("settings, error", [
    ({"target": 0}, "above 0 and up to 1"),
    ({"target": 1.2}, "above 0 and up to 1"),
    ({"target": 0.5, "false": 2}, "`false` must be a fraction"),
    ({"target": COMPLETE.drop(columns="roipre")}, "has no column roipre"),
])
def test_wrong_completeness(settings, error):
    with pytest.raises(ValueError, match=error):
        cc.noise.sample(edges(), **settings)
    with pytest.raises(ValueError, match="do not say where they are"):
        cc.noise.sample(edges().drop(columns="roi"), target=COMPLETE)
    with pytest.raises(ValueError, match="whole numbers"):
        cc.noise.sample(edges(0.5), target=0.5)
