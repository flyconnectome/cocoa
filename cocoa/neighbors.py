"""Nearest neighbours of neurons, and features made from connections."""

import warnings

from typing import NamedTuple

import knnect
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack
from scipy.sparse.csgraph import connected_components

from .edges import count_partners, slices
from .features import Features, by_direction
from .neurons import Neurons

__all__ = ["Neighbors", "two_hop"]

# Those that work for all steps, as Ward's method needs one of them
METRICS = ("cosine", "euclidean")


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
    if metric not in METRICS:
        raise ValueError(f"`metric` must be {' or '.join(METRICS)}, not {metric!r}.")
    indices, distances = knnect.neighbors(X, k, metric=metric, groups=groups)
    if metric == "cosine":
        # Neurons without anything in common are not neighbours, but would be listed if there
        # is nothing better
        none = distances >= 1
        indices[none], distances[none] = -1, np.inf
    return Neighbors(indices, distances, metric)


def as_table(nb: Neighbors) -> pd.DataFrame:
    """Neighbours in the format of bigclust."""
    names = _table_names(nb.indices.shape[1])
    parts = [pd.DataFrame(x, columns=c) for x, c in zip((nb.indices, nb.distances), names)]
    return pd.concat(parts, axis=1)


def _table_names(k):
    return [[f"nn_{what}_{i}" for i in range(1, k + 1)] for what in ("idx", "dist")]


def as_neighbors(given, n: int) -> Neighbors:
    """Neighbours from two arrays, or from a table in the format of bigclust."""
    metric = "unknown"
    if isinstance(given, pd.DataFrame):
        k = sum(str(c).startswith("nn_idx_") for c in given)
        names = _table_names(k)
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
    whole = indices.dtype.kind in "iu"
    indices = indices.astype(np.int64) if whole else indices
    if not whole or indices.min(initial=-1) < -1 or indices.max(initial=0) >= n:
        raise ValueError(
            f"Neighbours must be given by their row in the project, from 0 to {n - 1:,}, or -1 for "
            "none. These may be IDs."
        )
    if (distances[indices >= 0] < 0).any() or np.isnan(distances[indices >= 0]).any():
        raise ValueError("Distances must be numbers of 0 or more. Turn similarities into distances.")
    itself = indices == np.arange(n)[:, None]
    return without(Neighbors(indices.astype(np.int32), distances, metric), itself)


def without(nb: Neighbors, which: np.ndarray) -> Neighbors:
    """Leave out some of the listed neighbours. The others are nearest first."""
    gone = which | (nb.indices < 0)
    indices, distances = np.where(gone, -1, nb.indices), np.where(gone, np.inf, nb.distances)
    order = np.argsort(distances, axis=1, kind="stable")
    return Neighbors(*(np.take_along_axis(x, order, axis=1) for x in (indices, distances)), nb.metric)


def rows_of(nb: Neighbors, rows: np.ndarray) -> Neighbors:
    """The neighbours of some neurons among each other, with their new row numbers."""
    new = np.full(len(nb.indices) + 1, -1, dtype=np.int32)  # the last is for -1, which means none
    new[rows] = np.arange(len(rows))
    return without(Neighbors(new[nb.indices[rows]], nb.distances[rows], nb.metric), np.False_)


def two_hop(neurons: Neurons, keep: int = 200) -> Features:
    """Describe neurons by whom they reach, or are reached by, over one neuron in between.

    Strengths are the product of the numbers of synapses, summed over all ways. Only ways through
    neurons in `neurons` are known, so use this for whole datasets.

    Args:
        neurons: Neurons of one dataset.
        keep: How many of the strongest partners of each neuron to keep per direction.
    """
    ids = pd.Index(neurons.ids)
    some = [np.unique(part[["pre", "post"]]) for part in slices(neurons.edges)]
    partners = pd.Index(np.unique(np.concatenate([ids, *some])))
    n = len(partners)
    X, _ = count_partners(neurons.edges, ids, partners, np.arange(n), n)
    stops = partners.get_indexer(ids)
    blocks = [knnect.two_hop(way[:, stops], way, keep=keep) for way in (X[:, :n], X[:, n:])]
    return by_direction(hstack(blocks, format="csr"), partners.astype(str))


def combine_features(features: dict[str, Features], weights) -> Features:
    """Side by side, so that similarities are the average of those of each kind."""
    for name, f in features.items():
        if none := (f.X.getnnz(axis=1) == 0).sum():
            warnings.warn(
                f"{none:,} neurons have no {name!r} features. They are compared by the others alone.",
                stacklevel=3,
            )
    blocks = [_unit(f.X, np.sqrt(w)) for f, w in zip(features.values(), weights)]
    columns = [
        # What was combined before keeps its parts apart
        f.columns.assign(kind=name + "/" + f.columns.kind if "kind" in f.columns else name)
        for name, f in features.items()
    ]
    return Features(hstack(blocks, format="csr"), pd.concat(columns, ignore_index=True))


def combine_neighbors(neighbors: dict[str, Neighbors], features, weights) -> Neighbors:
    """All neighbours of any kind, with their average distance.

    Distances that are not listed are calculated if there are features. Otherwise, the neurons
    count as unrelated, with a distance of 1.
    """
    n = len(next(iter(neighbors.values())).indices)
    pairs = {name: _pairs(nb) for name, nb in neighbors.items()}
    # Each is sorted, which makes sorting all of them fast
    keys = np.sort(np.concatenate([k for k, _ in pairs.values()]), kind="stable")
    keys = keys[np.r_[True, keys[1:] != keys[:-1]][: len(keys)]]
    row, column = keys // n, keys % n
    total = np.zeros(len(keys))
    for (name, (known, distance)), weight in zip(pairs.items(), weights):
        d = np.full(len(keys), np.nan)
        d[np.searchsorted(keys, known)] = np.minimum(distance, 1)
        new = np.isnan(d)
        d[new] = _cosine(features[name].X, row[new], column[new]) if name in features else 1
        total += weight * d
    related = total < 1 - 1e-6
    row, column, total = row[related], column[related], total[related]
    order = np.lexsort((total, row))
    place = pd.Series(row).groupby(row).cumcount().to_numpy()
    indices = np.full((n, place.max(initial=0) + 1), -1, dtype=np.int32)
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


def _unit(X, length=1.0):
    """Rows scaled to the same length."""
    X = X.astype(np.float32)  # a copy
    now = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    scale = length / np.where(now > 0, now, 1)
    X.data *= np.repeat(scale.astype(np.float32), np.diff(X.indptr))
    return X


def _cosine(X, a, b, size=100_000):
    """Cosine distances between pairs of rows, from 0 to 1."""
    X = _unit(X)
    out = np.empty(len(a))
    for i in range(0, len(a), size):
        part = slice(i, i + size)
        out[part] = 1 - np.asarray(X[a[part]].multiply(X[b[part]]).sum(axis=1)).ravel()
    return np.clip(out, 0, 1)


def linked_parts(nb: Neighbors) -> np.ndarray:
    """A number for each neuron. Those with the same number are linked, if only through others."""
    n = len(nb.indices)
    row, place = np.nonzero(nb.indices >= 0)
    links = csr_matrix((np.ones(len(row), bool), (row, nb.indices[row, place])), (n, n))
    return connected_components(links, directed=False)[1]


def all_distances(X, metric: str, size: int = 1000) -> np.ndarray:
    """The full matrix of distances."""
    if metric not in METRICS:
        raise ValueError(f"`metric` must be {' or '.join(METRICS)}, not {metric!r}.")
    X = _unit(X) if metric == "cosine" else X.astype(np.float64)
    square = np.asarray(X.multiply(X).sum(axis=1)).ravel()
    out = np.empty((X.shape[0], X.shape[0]), dtype=np.float32)
    # Some rows at a time, as intermediate results take more memory than the result
    for i in range(0, len(out), size):
        part = slice(i, i + size)
        product = (X[part] @ X.T).toarray()
        if metric == "cosine":
            out[part] = np.maximum(1 - product, 0)
        else:
            out[part] = np.sqrt(np.maximum(square[part, None] + square - 2 * product, 0))
    np.fill_diagonal(out, 0)
    return out
