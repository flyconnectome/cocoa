"""Aligning two small made-up connectomes."""

import numpy as np
import pandas as pd
import pytest

import cocoa as cc

from cocoa.datasets.core import DataSet


class MadeUp(DataSet):
    use_types = False

    def __init__(self, label, edges, types):
        super().__init__(label)
        self.all_edges, self.types = edges, types

    def add_neurons(self, x):
        self.neurons = np.unique(np.append(self.neurons, x))
        return self

    def _parse_ids(self, x):
        return np.asarray(x)

    def copy(self):
        return MadeUp(self.label, self.all_edges, self.types).add_neurons(self.neurons)

    def get_sides(self, x):
        # Neurons without a side come back as their own ID
        return np.array([str(i) if i % 10 == 0 else "LR"[i % 2] for i in x], dtype=object)

    def get_labels(self, x):
        return np.array([self.types.get(i, i) for i in x], dtype=object)

    def get_annotations(self):
        raise NotImplementedError

    def get_all_neurons(self):
        return self.neurons

    def compile(self):
        e = self.all_edges
        self.edges_ = e[e.pre.isin(self.neurons) | e.post.isin(self.neurons)].copy()
        return self


def made_up(label, first, seed):
    """40 neurons, of which the last 4 have no type. The first 20 are in the dataset."""
    rng = np.random.default_rng(seed)
    ids = np.arange(first, first + 40)
    edges = pd.DataFrame(
        {"pre": rng.choice(ids, 900), "post": rng.choice(ids, 900), "weight": rng.integers(1, 20, 900)}
    )
    edges = edges.groupby(["pre", "post"], as_index=False).weight.sum()
    return MadeUp(label, edges, {i: f"T{(i - first) % 10}" for i in ids[:36]}).add_neurons(ids[:20])


@pytest.fixture
def pair():
    return made_up("a", 100, 1), made_up("b", 500, 2)


def align(pair, **kwargs):
    labels = {**pair[0].types, **pair[1].types}
    return cc.Clustering(*pair).compile(mapper=labels, verbose=False, **kwargs)


@pytest.mark.parametrize("join", ["outer", "inner"])
def test_features_are_sums_over_partners(pair, join):
    vect = align(pair, join=join).vect_
    for ds in pair:
        e = ds.all_edges
        for label in ("T0", "T7"):
            partners = [i for i, t in ds.types.items() if t == label]
            for n in ds.neurons:
                down = e.weight[(e.pre == n) & e.post.isin(partners)].sum()
                up = e.weight[(e.post == n) & e.pre.isin(partners)].sum()
                assert vect.loc[n, ("downstream", label)] == down
                assert vect.loc[n, ("upstream", label)] == up


def test_unlabeled_partners(pair):
    is_id = lambda cl: [":" in label for _, label in cl.vect_.columns]  # noqa: E731
    assert not any(is_id(align(pair)))
    assert any(is_id(align(pair, ignore_unlabeled=False)))


def test_neurons_with_little_shared_connectivity_are_dropped(pair):
    cl = align(pair, cn_frac_threshold=0.9)
    assert 0 < len(cl.vect_) < 40
    assert len(cl.cn_frac_) == len(cl.vect_labels_) == len(cl.vect_sources_) == len(cl.vect_)
    assert (cl.cn_frac_ > 0.9).all()


def test_table(pair):
    table = align(pair).to_table()
    assert len(table) == 40 and table.label.notnull().all()


def test_changes_discard_old_results(pair):
    cl = align(pair)
    pair[0].add_neurons([125])
    assert not hasattr(pair[0], "edges_")
    cl.add_dataset(made_up("c", 900, 3))
    assert not hasattr(cl, "vect_")


def test_split_sides_leaves_out_neurons_without_side(pair):
    parts = pair[0].split_sides()
    assert {p.label for p in parts} == {"a_l", "a_r"}
    assert not any(n % 10 == 0 for p in parts for n in p.neurons)
    assert sum(len(p) for p in parts) == 18


def test_counts_that_do_not_fit_raise(pair):
    pair[0].all_edges.loc[pair[0].all_edges.index[0], ["pre", "post", "weight"]] = [100, 101, 70_000]
    with pytest.raises(ValueError, match="exceeds the maximum"):
        align(pair)
