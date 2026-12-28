import networkx as nx
import numpy as np
import pytest

from scipy.cluster.hierarchy import dendrogram, linkage

from cocoa import cluster_utils as cu


@pytest.fixture(scope="module")
def data():
    """Two groups of 10 observations that point in different directions."""
    rng = np.random.default_rng(0)
    centers = np.repeat(rng.normal(size=(2, 30)), 10, axis=0)
    return centers + rng.normal(scale=0.1, size=(20, 30))


def test_linkage_to_graph(data):
    Z = linkage(data, "ward")
    G = cu._linkage_to_graph(Z)
    assert nx.is_arborescence(G)
    assert all(original == (n < 20) for n, original in G.nodes(data="is_original"))
    for i, (a, b, height, _) in enumerate(Z, start=20):
        assert set(G.successors(i)) == {a, b}
        assert G.nodes[i]["distance"] == height


def test_positions_in_dendrogram(data):
    Z = linkage(data, "ward")
    coords = cu.map_linkage_to_dendrogram(dendrogram(Z, no_plot=True), Z)
    # Every merge is drawn at its own height
    np.testing.assert_allclose(coords[:, 1], Z[:, 2])


@pytest.mark.parametrize("parallel", [False, 2])
def test_bootstrapping_finds_clear_groups(data, parallel):
    prob, fuzzy = cu.bootstrap_prob(data, n_boot=3, seed=0, parallel=parallel, progress=False)
    prob, fuzzy = np.ravel(prob), np.ravel(fuzzy)
    assert len(prob) == len(fuzzy) == 19
    # The two groups and everything together are always found, other clusters are noise
    assert (prob == 1).sum() == 3
