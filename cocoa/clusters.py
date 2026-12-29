"""Clusters from a dendrogram, with a sensible mix of neurons from all groups."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from scipy.cluster.hierarchy import fcluster, leaves_list

__all__ = ["EqualBalance", "ProportionalBalance", "cut", "cut_balanced", "mark_unlinked"]


@dataclass(frozen=True)
class EqualBalance:
    """Accept clusters with about as many neurons from every group.

    Args:
        max_diff: Always accept differences of up to this many neurons.
        max_ratio: Above that, the largest group must be less than this many times the smallest.
        require_all: Require neurons from every group.
    """

    max_diff: float = 3
    max_ratio: float = 2
    require_all: bool = True

    def __call__(self, counts: np.ndarray, shares: np.ndarray) -> np.ndarray:
        present = counts > 0
        most = counts.max(axis=1)
        least = np.where(present, counts, np.inf).min(axis=1)
        lopsided = (most - least > self.max_diff) & (most >= self.max_ratio * least)
        return ~lopsided & (present.all(axis=1) | (not self.require_all))


@dataclass(frozen=True)
class ProportionalBalance:
    """Accept clusters in which groups have about the same share as among all neurons.

    If one dataset covers both sides of the brain and another only one, a good cluster has twice
    as many neurons of the first.

    Args:
        max_fold: The maximum ratio between two groups, relative to the ratio expected from their shares.
        min_z: Ignore deviations smaller than this, in units of the standard deviation expected by chance
            (the square root of the expected neuron count).
        require_all: Require neurons from every group. If False, a group can be missing from small clusters
            in which it may be absent by chance.
        min_chance: The minimum probability at which a missing group is explained by chance.
    """

    max_fold: float = 2
    min_z: float = 0.75
    require_all: bool = True
    min_chance: float = 0.01

    def __call__(self, counts: np.ndarray, shares: np.ndarray) -> np.ndarray:
        n = counts.sum(axis=1, keepdims=True)
        present = counts > 0
        expected = n * shares
        ratio = counts / expected
        fold = ratio.max(axis=1) / np.where(present, ratio, np.inf).min(axis=1)
        z = (np.abs(counts - expected) / np.sqrt(expected)).max(axis=1)
        off = (fold >= self.max_fold) & (z > self.min_z)
        if self.require_all:
            absent = ~present
        else:
            absent = ~present & ((1 - shares) ** n < self.min_chance)
        return ~off & ~absent.any(axis=1)


BALANCES = {"equal": EqualBalance(), "proportional": ProportionalBalance()}


def mark_unlinked(Z: np.ndarray, parts: np.ndarray) -> np.ndarray:
    """Put joins of neurons from different parts at an infinite height, so that no cut keeps them.

    Dendrograms join all neurons in the end, even those that no neighbours link.

    Args:
        Z: A linkage as used by SciPy.
        parts: A number for each neuron. Those with the same number are linked.
    """
    n = len(parts)
    part = np.concatenate([parts, np.full(n - 1, -1)])
    for node, (a, b) in enumerate(Z[:, :2].astype(np.int64), start=n):
        if part[a] == part[b]:
            part[node] = part[a]
    Z = np.array(Z, dtype=float)
    Z[part[n:] < 0, 2] = np.inf
    return Z


def cut(Z: np.ndarray, *, n: int | None = None, height: float | None = None) -> np.ndarray:
    """Cut a dendrogram into a number of clusters, or at a height.

    Args:
        Z: A linkage as used by SciPy. Joins at an infinite height are always cut.
        n: How many clusters to make. There can be fewer if several joins have the same height.
        height: Or the height at which to cut.

    Returns:
        A number for each neuron, as in `cut_balanced`.
    """
    if (n is None) == (height is None):
        raise ValueError("Say either how many clusters to make or at which height to cut.")
    if n is None:
        return _numbered(fcluster(Z, min(height, np.finfo(float).max), "distance"), Z)
    parts = 1 + np.isinf(Z[:, 2]).sum()
    if n < parts:
        raise ValueError(
            f"There are {parts:,} groups of neurons without any neighbours in common, so at least "
            f"that many clusters. Cannot make {n:,}."
        )
    return _numbered(fcluster(Z, n, "maxclust"), Z)


def cut_balanced(
    Z: np.ndarray,
    groups: np.ndarray,
    balance: str | Callable = "proportional",
    *,
    min_height: float | None = None,
    max_height: float | None = None,
) -> np.ndarray:
    """Cut a dendrogram into the smallest clusters that are still balanced.

    Starts at the top and splits as long as both halves are accepted by the balance rule.

    Args:
        Z: A linkage as used by SciPy. Joins at an infinite height are always split.
        groups: The group of each neuron, such as its dataset.
        balance: "proportional", "equal", one of the classes above for other limits, or your own
            function. It receives the neuron count per group (one row per possible cluster) and the share
            of each group among all neurons, and returns which rows are accepted.
        min_height: Do not split below this height, even if both halves are balanced.
        max_height: Always split above this height, even if the halves are not balanced.

    Returns:
        A number for each neuron. Similar clusters have similar numbers, starting with 1.
    """
    if isinstance(balance, str):
        if balance not in BALANCES:
            raise ValueError(f"`balance` must be one of {', '.join(BALANCES)}, not {balance!r}.")
        balance = BALANCES[balance]
    Z = np.asarray(Z)
    n = len(Z) + 1
    names, codes = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    if len(codes) != n:
        raise ValueError(f"The dendrogram is for {n:,} neurons, but there are {len(codes):,} groups.")

    # Nodes are numbered from the leaves up, so children come before their parents
    children = Z[:, :2].astype(np.int64)
    counts = np.zeros((2 * n - 1, len(names)))
    counts[np.arange(n), codes] = 1
    for node, (a, b) in enumerate(children, start=n):
        counts[node] = counts[a] + counts[b]
    fine = np.asarray(balance(counts, counts[-1] / n), dtype=bool)

    keep = ~fine[children].all(axis=1)
    if max_height is not None:
        keep &= Z[:, 2] <= max_height
    if min_height is not None:
        keep |= Z[:, 2] <= min_height
    keep &= np.isfinite(Z[:, 2])
    # From the top down, every node belongs to the cluster of its parent, if that is one
    cluster = np.arange(2 * n - 1)
    for i in range(n - 2, -1, -1):
        node = n + i
        if keep[i] or cluster[node] != node:
            cluster[children[i]] = cluster[node]
    return _numbered(cluster[:n], Z)


def _numbered(cluster, Z):
    """The same clusters, numbered from 1 in the order of the dendrogram."""
    order = leaves_list(Z)
    out = np.empty(len(order), dtype=np.int64)
    out[order] = pd.factorize(cluster[order])[0] + 1
    return out
