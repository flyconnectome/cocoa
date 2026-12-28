import numpy as np
import pytest

from scipy.spatial.distance import cdist

from cocoa import cluster_utils as cu
from cocoa.composition import EqualBalance, ProportionalBalance

pytest.importorskip("sknetwork")


@pytest.fixture(scope="module")
def planted():
    """20 types of 8 neurons, 4 from each dataset, and the 7 neighbours of each neuron."""
    rng = np.random.default_rng(0)
    types = np.repeat(np.arange(20), 8)
    x = rng.normal(size=(20, 30))[types] + rng.normal(scale=0.05, size=(160, 30))
    d = cdist(x, x, "cosine")
    np.fill_diagonal(d, 9)
    idx = np.argsort(d, axis=1)[:, :7]
    return types, np.tile(["a", "b"], 80), (idx, np.take_along_axis(d, idx, axis=1))


def test_clusters_stay_within_types(planted):
    types, datasets, knn = planted
    cl = cu.extract_homogeneous_clusters_graph(knn, datasets, similarity="one_minus")
    assert all(len(set(types[cl == c])) == 1 for c in np.unique(cl))


def test_parts_without_a_dataset_are_not_clusters(planted):
    types, datasets, knn = planted
    datasets = np.where(types == 0, "a", datasets)
    cl = cu.extract_homogeneous_clusters_graph(knn, datasets, similarity="one_minus")
    assert len(np.unique(cl[types == 0])) == 8


def test_identical_neurons_stay_linked():
    knn = np.array([[1], [0], [3], [2]]), np.zeros((4, 1))
    assert cu._knn_distance_graph(knn, 4).nnz == 4


def test_ward_on_graph_finds_types(planted):
    types, _, (idx, _) = planted
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 30))[types] + rng.normal(scale=0.05, size=(160, 30))
    from scipy.cluster.hierarchy import fcluster
    from sklearn.metrics import adjusted_rand_score

    with pytest.warns(UserWarning, match="connected components"):
        Z = cu.tree_to_linkage(cu.knn_tree(x, knn=idx))
    assert adjusted_rand_score(types, fcluster(Z, 20, "maxclust")) == 1


@pytest.mark.parametrize(
    "counts, pool, equal, proportional",
    [
        ([4, 4], [100, 100], True, True),
        ([8, 4], [200, 100], False, True),  # as expected, as "a" is twice as large
        ([4, 8], [200, 100], False, False),
        ([5, 0], [100, 100], False, False),
        ([1, 3], [100, 100], True, True),  # too few neurons to call it unbalanced
        ([1, 4], [100, 100], True, False),  # the rules differ here on purpose
    ],
)
def test_balance_rules(counts, pool, equal, proportional):
    from cocoa.composition import ClusterContext

    counts, pool = np.array(counts), np.array(pool)
    ctx = ClusterContext(counts, pool, pool / pool.sum(), np.array(["a", "b"]), pool.sum(), 0, 1.0, pool)
    assert EqualBalance()(counts, ctx) == equal
    assert ProportionalBalance()(counts, ctx) == proportional
