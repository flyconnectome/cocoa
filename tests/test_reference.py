"""The recorded results of cocoa 0.3 on hemibrain and male CNS (see tools/make_reference.py)."""

import numpy as np
import pandas as pd
import pytest

import cocoa as cc

from cocoa.composition import EqualBalance, ProportionalBalance
from old_code import offline_datasets, read


@pytest.fixture(scope="module")
def datasets():
    return offline_datasets()


@pytest.fixture(scope="module")
def clustering(datasets):
    return cc.Clustering(*datasets).compile(verbose=False)


@pytest.mark.parametrize("strict", [False, True])
def test_mapping(datasets, strict):
    expected = read("expected_mapping").set_index("neuron")["strict" if strict else "default"]
    found = cc.GraphMapper(*datasets, strict=strict, verbose=False).compile().mappings_
    assert found == expected.dropna().to_dict()


def test_features(clustering):
    expected = read("expected_features")
    vect = clustering.vect_
    ids = pd.MultiIndex.from_arrays([clustering.vect_sources_, vect.index])
    rows = ids.get_indexer(pd.MultiIndex.from_frame(expected[["dataset", "id"]]))
    cols = vect.columns.get_indexer(pd.MultiIndex.from_frame(expected[["direction", "label"]]))
    assert (rows >= 0).all() and (cols >= 0).all()

    full = np.zeros(vect.shape, dtype=np.int64)
    full[rows, cols] = expected.weight
    np.testing.assert_array_equal(vect.values, full)


def test_neurons(clustering):
    expected = read("expected_neurons")
    assert clustering.vect_sources_.tolist() == expected.dataset.tolist()
    assert clustering.vect_.index.tolist() == expected.id.tolist()
    assert clustering.vect_labels_.tolist() == expected.label.tolist()
    np.testing.assert_allclose(clustering.cn_frac_, expected.cn_frac)


def test_dendrogram(clustering):
    heights = clustering.get_linkage(method="ward")[:, 2]
    np.testing.assert_allclose(heights, read("expected_ward_heights").height, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("name, rule", [("equal", EqualBalance()), ("proportional", ProportionalBalance())])
def test_clusters(clustering, name, rule):
    found = clustering.extract_homogeneous_clusters(eval_func=rule, max_dist=3)
    # The numbers of clusters are arbitrary, so compare which neurons are together
    pairs = pd.DataFrame({"found": found, "expected": read("expected_neurons")[f"cluster_{name}"]})
    pairs = pairs.drop_duplicates()
    assert pairs.found.is_unique and pairs.expected.is_unique


@pytest.mark.network
def test_full_mapping():
    """Fails if the published hemibrain annotations change, which is not cocoa's fault."""
    datasets = cc.Hemibrain(meta_source="github"), cc.MaleCNS(meta_source="neuprint/male-cns:v1.0")
    found = cc.GraphMapper(*datasets, verbose=False).compile().mappings_
    assert found == read("expected_full_mapping").set_index("neuron").default.to_dict()
