"""Comparing connections between types, and simulating how complete they are."""

import numpy as np
import pandas as pd
import pytest

import cocoa as cc

SIDES = [("x_left", "x_right"), ("y_left", "y_right")]
LEFT, RIGHT = ["x_left", "x_right"], ["y_left", "y_right"]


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
    return cc.compare(brain("x", 1), y, split_by="side", verbose=False)


# ----------------------------------------------------------------------- compare


def small(name, edges, sides=("left", "left", "right", "right"), types=("A", "B", "A", "B"), **kwargs):
    ann = pd.DataFrame({"id": range(1, len(types) + 1), "type": types, "side": sides})
    edges = pd.DataFrame(edges, columns=["pre", "post", "weight"])
    return cc.Neurons(name, ann.id, edges=edges, annotations=ann, labels="type", **kwargs)


def test_synapses_between_types():
    x = small("x", [(1, 2, 5), (3, 4, 6), (1, 4, 1), (2, 1, 2)])
    y = small("y", [(1, 2, 7), (9, 2, 100)])  # neuron 9 was not chosen
    w = cc.compare(x, y, verbose=False)
    assert w.to_dict("index") == {("A", "B"): {"x": 12, "y": 7}, ("B", "A"): {"x": 2, "y": 0}}
    assert w.index.names == ["pre", "post"]


def test_sides_are_those_of_the_postsynaptic_neuron():
    x = small("x", [(1, 2, 5), (3, 4, 6), (1, 4, 1), (2, 1, 2)])
    w = cc.compare(x, split_by="side", verbose=False)
    assert w.to_dict("index") == {
        ("A", "B"): {"x_left": 5, "x_right": 7}, ("B", "A"): {"x_left": 2, "x_right": 0}
    }
    w = cc.compare(x, split_by="side", across=True, verbose=False)
    assert w.loc[("A", "B", True)].tolist() == [0, 1] and w.loc[("A", "B", False)].tolist() == [5, 6]
    # Also if the sides were chosen one by one
    ann, edges = x.annotations, x.edges
    left, right = (
        cc.Neurons("x", ann.id[ann.side == s], edges=edges, annotations=ann, labels="type", name=s) for s in ("left", "right")
    )
    apart = cc.compare(left, right, across=True, verbose=False)
    np.testing.assert_array_equal(apart, w)


def test_only_types_that_all_groups_have(capsys):
    """Otherwise, a connection would be missing because the neurons are."""
    x = small("x", [(1, 2, 5), (3, 4, 6), (5, 4, 9), (6, 4, 9)], ("left", "left", "right", "right", "right", "center"),
              ("A", "B", "A", "B", "C", "A"))
    w = cc.compare(x, split_by="side")
    assert list(w.index) == [("A", "B")] and w.iloc[0].tolist() == [5, 6]
    assert "x_right: 2 neurons, with 25% of their input synapses" in capsys.readouterr().out
    # y has a neuron, but none with a type that x has
    y = cc.Neurons("y", [2], edges=pd.DataFrame({"pre": [1], "post": [2], "weight": [1]}), labels={1: "A", 2: "Z"})
    with pytest.raises(ValueError, match="None of the types have neurons in all of x, y"):
        cc.compare(x, y, verbose=False)


def test_connections_between_labels():
    e = pd.DataFrame({"pre": [1, 2, 1, 9], "post": [3, 3, 3, 3], "roi": ["AL", "AL", "LH", "AL"], "weight": [1, 2, 4, 8]})
    want = pd.DataFrame({"pre": "A", "post": "B", "roi": ["AL", "LH"], "weight": [3, 4]})
    table = pd.DataFrame({"dataset": "x", "id": [1, 2, 3, 4], "label": ["A", "A", "B", None]})
    for labels in ({1: "A", 2: "A", 3: "B"}, table):
        pd.testing.assert_frame_equal(cc.label_edges(e, labels), want, check_dtype=False)
    assert cc.label_edges(e.drop(columns="roi"), table).weight.tolist() == [7]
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
    assert len(cc.agreement(w)) == 5 + 6 - 1 or cc.agreement(w).connections.sum() == 10


# ------------------------------------------------------------------- differences


def test_real_differences_are_found(weights):
    d = cc.differences(weights, LEFT, RIGHT, baseline=SIDES)
    lost = pd.MultiIndex.from_product([["T3"], [f"T{i}" for i in range(5, 25)]])
    strong = d[d.index.isin(lost) & (d.expected > 30)]
    assert len(strong) > 2 and (strong.p < 0.001).all() and (strong.fold < 0.1).all()
    assert d.index[:2].isin(lost).all() and d.p.is_monotonic_increasing
    # Half of the synapses is what to expect in y
    usual = d.drop(index="T3")
    assert usual.expected.sum() == pytest.approx(usual[LEFT].sum().sum() / 2, rel=0.1)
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
    w = pd.DataFrame({c: rng.poisson(strength) for c in [*LEFT, *RIGHT]}, pairs)
    w.loc["T7", RIGHT] = w.loc["T7", RIGHT].to_numpy() * 4
    assert (cc.differences(w, LEFT, RIGHT, baseline=SIDES).loc["T7"].p < 0.01).mean() < 0.1
    assert (cc.differences(w, LEFT, RIGHT, baseline=SIDES, scale="total").loc["T7"].p < 0.01).mean() > 0.8


@pytest.mark.parametrize("change, error", [
    ({"b": ["y_left"]}, "as many groups in `a` as in `b`"),
    ({"b": ["y_left", "z"]}, "no group 'z'. There are: x_left"),
    ({"baseline": SIDES[:1]}, "To compare 2 pairs of groups, `baseline` needs at least as many"),
    ({"scale": "none"}, "must be types or total"),
    ({"min_synapses": 100_000}, "The baseline has only 0 connections"),
])
def test_wrong_settings(weights, change, error):
    settings = {"a": LEFT, "b": RIGHT, "baseline": SIDES} | change
    with pytest.raises(ValueError, match=error):
        cc.differences(weights, **settings)


# ------------------------------------------------------------------------- noise


COMPLETE = pd.DataFrame({"roi": ["AL(R)", "CA(R)", "AL(L)"], "roipre": [9, 8, 10], "totalpre": 10, "roipost": [5, 4, 0], "totalpost": 10})


def edges(weight=1000):
    return pd.DataFrame({"pre": 1, "post": [2, 2, 2, 3], "roi": ["AL_R", "MB_CA_R", "NotPrimary", "AL_R"], "weight": weight})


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


def test_one_draw_can_replace_connections():
    e = edges([1, 0, 1, 500])
    drawn = cc.noise.sample(e, seen=COMPLETE, target={"AL(R)": 0.1, "CA(R)": 0.1, "NotPrimary": 0.1})
    assert list(drawn) == ["pre", "post", "weight"] and (drawn.weight > 0).all()
    assert drawn.set_index("post").weight[3] == pytest.approx(500 / 0.45 * 0.1, rel=0.3)
    assert drawn.equals(cc.noise.sample(e, seen=COMPLETE, target={"AL(R)": 0.1, "CA(R)": 0.1, "NotPrimary": 0.1}))
    assert len(cc.read_edges(drawn)) == len(drawn)
    # Nothing is made of nothing, and complete data stays as it is
    assert cc.noise.sample(e, target=1.0).weight.tolist() == [2, 500]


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
