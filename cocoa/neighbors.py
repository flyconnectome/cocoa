"""Nearest neighbours of neurons, and features made from connections."""

from typing import NamedTuple

import knnect
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, diags, hstack
from scipy.sparse.csgraph import connected_components

from .features import Features
from .neurons import Neurons

__all__ = ["Neighbors", "two_hop"]


class Neighbors(NamedTuple):
    """The nearest neighbours of each neuron, nearest first.

    Args:
        indices: One row per neuron, with the row numbers of its neighbours. -1 where there is none.
        distances: The same for their distances. Infinite where there is none.
        metric: What the distances are.
    """

    indices: np.ndarray
    distances: np.ndarray
    metric: str = "cosine"


def find_neighbors(X, k: int, groups, metric: str) -> Neighbors:
    indices, distances = knnect.neighbors(X, k, metric=metric, groups=groups)
    if metric == "cosine":
        # Neurons without anything in common are not neighbours, but would be listed if there
        # is nothing better
        none = distances >= 1
        indices[none], distances[none] = -1, np.inf
    return Neighbors(indices, distances, metric)


def as_neighbors(given, n: int) -> Neighbors:
    """Neighbours from two arrays, or from a table as bigclust uses it."""
    metric = "unknown"
    if isinstance(given, pd.DataFrame):
        k = sum(str(c).startswith("nn_idx_") for c in given)
        names = [[f"nn_{what}_{i}" for i in range(1, k + 1)] for what in ("idx", "dist")]
        if not k or set(sum(names, [])) - set(given):
            raise ValueError("A table of neighbours needs the columns nn_idx_1, nn_dist_1 and so on.")
        indices, distances = (given[c].to_numpy() for c in names)
    elif isinstance(given, (tuple, list)) and len(given) in (2, 3):
        indices, distances = given[:2]
        metric = given[2] if len(given) == 3 else metric
    else:
        raise TypeError("Give neighbours as two arrays, with row numbers and with distances.")
    indices, distances = np.array(indices), np.array(distances, dtype=np.float32)
    if indices.shape != distances.shape or indices.ndim != 2 or len(indices) != n:
        raise ValueError(
            f"Neighbours must be two arrays of the same shape, with one row for each of the {n:,} "
            f"neurons. Got {indices.shape} and {distances.shape}."
        )
    if indices.dtype.kind not in "iu" or indices.min(initial=-1) < -1 or indices.max(initial=0) >= n:
        raise ValueError(
            f"Neighbours must be given by their row in the project, from 0 to {n - 1:,}, or -1 for "
            "none. These may be IDs."
        )
    if (distances[indices >= 0] < 0).any() or np.isnan(distances[indices >= 0]).any():
        raise ValueError("Distances must be numbers of 0 or more. Turn similarities into distances.")
    distances[indices < 0] = np.inf
    return Neighbors(indices.astype(np.int32), distances, metric)


def two_hop(neurons: Neurons, keep: int = 200) -> Features:
    """Describe neurons by whom they reach, or are reached by, over one neuron in between.

    Strengths are the product of the numbers of synapses, summed over all ways. Only ways through
    neurons in `neurons` are known, so use this for whole datasets.

    Args:
        neurons: Neurons of one dataset.
        keep: How many of the strongest partners of each neuron to keep per direction.
    """
    edges = neurons.edges
    ids = pd.Index(neurons.ids)
    partners = pd.Index(np.union1d(edges.pre.unique(), edges.post.unique()))
    blocks, columns = [], []
    for own, other, direction in (("pre", "post", "downstream"), ("post", "pre", "upstream")):
        mine = ids.get_indexer(edges[own])
        known = mine >= 0
        shape = len(ids), len(partners)
        entries = edges.weight[known], (mine[known], partners.get_indexer(edges[other][known]))
        onward = csr_matrix(entries, shape, dtype=np.float32)
        X = knnect.two_hop(onward[:, partners.get_indexer(ids)], onward, keep=keep)
        used = np.flatnonzero(X.getnnz(axis=0))
        blocks.append(X[:, used])
        columns.append(pd.DataFrame({"direction": direction, "label": partners[used].astype(str)}))
    return Features(hstack(blocks, format="csr"), pd.concat(columns, ignore_index=True))


def combine_features(features: dict[str, Features], weights) -> Features:
    """Side by side, so that similarities are the average of those of each kind."""
    blocks = [_unit(f.X) * np.sqrt(w) for f, w in zip(features.values(), weights)]
    columns = [f.columns.assign(kind=name) for name, f in features.items()]
    return Features(hstack(blocks, format="csr"), pd.concat(columns, ignore_index=True))


def combine_neighbors(neighbors: dict[str, Neighbors], features, weights) -> Neighbors:
    """All neighbours of any kind, with their average distance.

    Distances that are not listed are calculated if there are features. Otherwise, the neurons
    count as unrelated, with a distance of 1.
    """
    n = len(next(iter(neighbors.values())).indices)
    pairs = {name: _pairs(nb) for name, nb in neighbors.items()}
    keys = np.unique(np.concatenate([k for k, _ in pairs.values()]))
    row, column = keys // n, keys % n
    total = np.zeros(len(keys))
    for (name, (known, distance)), weight in zip(pairs.items(), weights):
        at = np.searchsorted(known, keys)
        found = known[np.minimum(at, len(known) - 1)] == keys
        d = np.ones(len(keys))
        d[found] = np.minimum(distance[at[found]], 1)
        if name in features and neighbors[name].metric == "cosine":
            d[~found] = _cosine(features[name].X, row[~found], column[~found])
        total += weight * d
    order = np.lexsort((total, row))
    counts = np.bincount(row, minlength=n)
    place = np.arange(len(keys)) - np.repeat(np.cumsum(counts) - counts, counts)
    indices = np.full((n, max(counts.max(initial=0), 1)), -1, dtype=np.int32)
    distances = np.full(indices.shape, np.inf, dtype=np.float32)
    indices[row, place], distances[row, place] = column[order], total[order]
    return Neighbors(indices, distances, "combined")


def _pairs(nb):
    """All listed pairs as single numbers in ascending order, and their distances."""
    n = len(nb.indices)
    row, place = np.nonzero(nb.indices >= 0)
    keys = row * n + nb.indices[row, place].astype(np.int64)
    keys, first = np.unique(keys, return_index=True)
    return keys, nb.distances[row, place][first]


def _unit(X):
    """Rows scaled to a length of 1."""
    length = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    return (diags(1 / np.where(length > 0, length, 1)) @ X).tocsr().astype(np.float32)


def _cosine(X, a, b, size=100_000):
    """Cosine distances between pairs of rows."""
    X = _unit(X)
    parts = [
        X[a[i : i + size]].multiply(X[b[i : i + size]]).sum(axis=1) for i in range(0, len(a), size)
    ]
    return 1 - np.concatenate([np.asarray(p).ravel() for p in parts]) if parts else np.empty(0)


def linked_parts(nb: Neighbors) -> np.ndarray:
    """A number for each neuron. Those with the same number are linked, if only through others."""
    n = len(nb.indices)
    row, place = np.nonzero(nb.indices >= 0)
    links = csr_matrix((np.ones(len(row), bool), (row, nb.indices[row, place])), (n, n))
    return connected_components(links, directed=False)[1]


def all_distances(X, metric: str) -> np.ndarray:
    """The full matrix of distances."""
    if metric == "cosine":
        X = _unit(X)
        out = 1 - (X @ X.T).toarray()
    elif metric == "euclidean":
        square = np.asarray(X.multiply(X).sum(axis=1), dtype=np.float64)
        out = np.sqrt(np.maximum(square + square.T - 2 * (X @ X.T).toarray(), 0))
    else:
        raise ValueError(f"`metric` must be cosine or euclidean, not {metric!r}.")
    np.fill_diagonal(out, 0)
    return np.maximum(out, 0).astype(np.float32)
