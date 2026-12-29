"""Connections between types, and how they differ between connectomes."""

import itertools

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
import pandas as pd

from scipy.sparse import coo_matrix
from scipy.stats import false_discovery_control

from .alignment import match
from .edges import slices
from .ids import with_ids
from .labels import as_list
from .mapping import GraphMapper
from .neurons import Neurons

__all__ = ["agreement", "compare", "differences", "label_edges"]

# Types with few synapses count as much as this many with the ratio of the whole datasets
PRIOR = 50


def compare(
    *neurons: Neurons,
    split_by: str | None = None,
    across: bool = False,
    mapper: GraphMapper | pd.DataFrame | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Count the synapses between types, side by side for several connectomes.

    ```python
    w = cc.compare(fw, mcns, split_by="side")
    w.loc[("vLN27", "DM4_adPN")]
    ```

    Only connections between the given neurons count, so choose the same parts of the brain in all
    datasets, and all neurons of these.

    Args:
        *neurons: Neurons of one or more datasets.
        split_by: An annotation, such as "side", for a column per value. Neurons are counted by
            the group of the postsynaptic one, wherever the other one is from. Midline neurons are
            left out with "side", as they are on neither.
        across: Count connections from the other groups apart, such as from the other side of
            the brain. Datasets can define the side of a neuron differently, though, which then
            looks like a difference in connections.
        mapper: How to find the types that datasets share. See `align`.
        verbose: Say how many synapses are covered.

    Returns:
        A table with one row per connection between two types, `pre` and `post`, that exists in at
        least one group, and a column with its synapses in each group. With `across`, the index has
        a third level of that name, which is True for connections from other groups.
    """
    table, _, mapping, _ = match(neurons, split_by, mapper)
    if split_by == "side":
        table = table[table.side != "center"]
    groups = pd.unique(table.group)
    table = table.merge(mapping.rename(columns={"label": "type"}), on=["dataset", "id"])
    # Without neurons of a type, there is nothing to compare
    everywhere = table.groupby("type").group.nunique() == len(groups)
    table = table[table.type.isin(everywhere.index[everywhere])]
    if table.empty:
        raise ValueError(f"None of the types have neurons in all of {', '.join(groups)}.")
    table["type_code"], types = pd.factorize(table.type, sort=True)
    table["group_code"] = pd.Index(groups).get_indexer(table.group)

    parts, total = [], np.zeros(len(groups))
    for n in neurons:
        pre = table[table.dataset == n.dataset]
        post = pre[pre.id.isin(n.ids)]
        for edges in slices(n.edges):
            i = pd.Index(pre.id).get_indexer(edges.pre)
            j = pd.Index(post.id).get_indexer(edges.post)
            weight = edges.weight.to_numpy()
            group = post.group_code.to_numpy()[j]
            total += np.bincount(group[j >= 0], weight[j >= 0], len(groups))
            both = (i >= 0) & (j >= 0)
            i, j, group, weight = i[both], j[both], group[both], weight[both]
            other = across & (pre.group_code.to_numpy()[i] != group)
            a, b = pre.type_code.to_numpy()[i], post.type_code.to_numpy()[j]
            key = (a * len(types) + b) * 2 + other
            parts.append(pd.DataFrame({"key": key, "group": group, "weight": weight}))
    found = pd.concat(parts, ignore_index=True)
    row, keys = pd.factorize(found.key, sort=True)
    X = coo_matrix((found.weight, (row, found.group)), (len(keys), len(groups))).toarray()

    pair, other = np.divmod(keys, 2)
    levels = {"pre": types[pair // len(types)], "post": types[pair % len(types)]}
    if across:
        levels["across"] = other.astype(bool)
    index = pd.MultiIndex.from_arrays(list(levels.values()), names=list(levels))
    result = pd.DataFrame(X, index, groups)
    if verbose:
        print(f"{len(result):,} connections between {len(types):,} types that all groups have")
        n = table.group.value_counts()
        for group, covered, every in zip(groups, X.sum(axis=0), total):
            print(f"  {group}: {n[group]:,} neurons, with {covered / max(every, 1):.0%} of their input synapses")
    return result


def label_edges(edges: pd.DataFrame, labels: Mapping | pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Add up connections between neurons to connections between their labels.

    ```python
    mapping = cc.GraphMapper().map(pd.concat([mcns.labels, fw.labels]))
    types = cc.label_edges(mcns.edges, mapping[mapping.dataset == "malecns"])
    ```

    Args:
        edges: Connections with the columns `pre`, `post` and `weight`, and maybe `roi`, which is kept.
        labels: The label of each neuron: a dictionary, or a table with the columns `id` and
            `label`. Connections with other neurons are left out.

    Returns:
        A table with the same columns, in which `pre` and `post` are labels.
    """
    if isinstance(labels, pd.DataFrame):
        if "dataset" in labels and labels.dataset.nunique() > 1:
            raise ValueError("The labels are from several datasets, and IDs can be in more than one. Select one.")
        labels = with_ids(labels, "labels").drop_duplicates("id").set_index("id").label
    labels = pd.Series(labels, dtype=object).dropna()
    codes, names = pd.factorize(labels, sort=True)
    known, parts = pd.Index(labels.index), []
    by = ["pre", "post", *(["roi"] if "roi" in edges else [])]
    for part in slices(edges):
        part = part[part.pre.isin(known) & part.post.isin(known)]
        part = part.assign(pre=codes[known.get_indexer(part.pre)], post=codes[known.get_indexer(part.post)])
        parts.append(part.groupby(by, as_index=False, observed=True).weight.sum())
    result = pd.concat(parts, ignore_index=True)
    result = result.groupby(by, as_index=False, observed=True).weight.sum() if len(parts) > 1 else result
    return result.assign(pre=names.take(result.pre), post=names.take(result.post))


def agreement(weights: pd.DataFrame, *, bins: list[float] | None = None) -> pd.DataFrame:
    """How often a connection of a given strength is found again, and how strong it is there.

    Args:
        weights: From `compare`.
        bins: Limits of the classes of strength. By default 1, 2, 3, 4, 5, 10, 20, 50 and 100.

    Returns:
        One row for each pair of groups and class of strength in the first one, `reference`. The
        class is given as its largest number of synapses, `up_to`. `found` is the fraction of these
        connections that exist in `other`. `mean` and the quantiles are for their synapses there,
        where missing connections count as 0.
    """
    limits = [0, *(bins or [1, 2, 3, 4, 5, 10, 20, 50, 100]), np.inf]
    rows = []
    for a, b in itertools.permutations(weights.columns, 2):
        there = weights[weights[a] > 0]
        up_to = pd.cut(there[a], limits, labels=limits[1:]).astype(float).rename("up_to")
        other = there[b].groupby(up_to)
        quantiles = other.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
        quantiles.columns = ["q05", "q25", "median", "q75", "q95"]
        found = (there[b] > 0).groupby(up_to).mean()
        part = pd.concat({"connections": other.size(), "found": found, "mean": other.mean()}, axis=1)
        rows.append(part.join(quantiles).reset_index().assign(reference=a, other=b))
    result = pd.concat(rows, ignore_index=True)
    return result[["reference", "other", *(c for c in result if c not in ("reference", "other"))]]


def differences(
    weights: pd.DataFrame,
    a: str | list[str],
    b: str | list[str],
    *,
    baseline: list[tuple[str, str]],
    scale: str = "types",
    min_synapses: int = 10,
) -> pd.DataFrame:
    """Which connections differ more than expected, judged by groups that should be the same.

    Even the two sides of one brain differ much more than chance alone would explain. So each
    difference is compared with those between two such groups, for connections of similar strength.

    ```python
    cc.differences(
        w,
        ["flywire_left", "flywire_right"],
        ["malecns_left", "malecns_right"],
        baseline=[("flywire_left", "flywire_right"), ("malecns_left", "malecns_right")],
    )
    ```

    With both sides of each brain, only differences that are there on both sides count. That finds
    far more than one side alone, as mistakes in the data are rarely the same on both.

    What this finds are differences between these two brains, for whatever reason: sex, individual,
    age, how the data was made, or mistakes in types that are the same on both sides.

    Args:
        weights: From `compare`.
        a: The first group, as the name of a column, or several that are to agree.
        b: The groups to compare them with, in the same order.
        baseline: Pairs of groups that should be the same, such as both sides of each brain. At
            least as many as there are groups in `a`.
        scale: What to expect if a connection is the same in both. "types" accounts for how many
            synapses its two types have in total, which differs with the completeness of a
            dataset and with the number of neurons. "total" only does so for whole groups.
        min_synapses: Leave out connections with fewer than this in both groups together.

    Returns:
        One row per connection, the most unusual first:

            - the synapses in all groups
            - `expected`: the synapses in `b` to expect from those in `a`
            - `fold`: how many times stronger it is than expected
            - `p`: the fraction of connections in the baseline that differ at least as much. It is 1 if
              one side is stronger and the other one weaker than expected
            - `q`: the fraction of false findings to expect among all rows up to this one. With only
              a few thousand connections, it cannot get small, however large a difference is
    """
    a, b = as_list(a), as_list(b)
    for name in {*a, *b, *itertools.chain(*baseline)}:
        if name not in weights:
            raise ValueError(f"There is no group {name!r}. There are: {', '.join(map(str, weights))}.")
    if len(a) != len(b):
        raise ValueError("Name as many groups in `a` as in `b`, as they are compared in pairs.")
    if len(baseline) < len(a):
        raise ValueError(f"To compare {len(a)} pairs of groups, `baseline` needs at least as many.")
    if scale not in ("types", "total"):
        raise ValueError(f"`scale` must be types or total, not {scale!r}.")

    usual = [_deviation(weights, *pair, scale) for pair in baseline]
    spread = _usual_spread(usual, min_synapses)
    usual = [_Deviation(n, z / spread(n), None) for n, z, _ in usual]
    null = []
    for some in itertools.combinations(usual, len(a)):
        strong = np.min([d.n for d in some], axis=0) >= min_synapses
        # The sign of a difference between two sides means nothing, so all combinations are as likely
        for signs in itertools.product((1, -1), repeat=len(some) - 1):
            null.append(_agreed([s * d.z[strong] for s, d in zip((1, *signs), some)]))
    null = np.sort(np.concatenate(null))

    found = [_deviation(weights, *pair, scale) for pair in zip(a, b)]
    keep = np.min([d.n for d in found], axis=0) >= min_synapses
    unusual = _agreed([(d.z / spread(d.n))[keep] for d in found])
    # Rounding must not decide between equal ones
    p = (len(null) - np.searchsorted(null, unusual - 1e-9) + 1) / (len(null) + 1)

    x, y = weights[a].to_numpy(float)[keep], weights[b].to_numpy(float)[keep].sum(axis=1)
    expected = (x * np.stack([d.ratio[keep] for d in found], axis=1)).sum(axis=1)
    result = weights.loc[keep, [*a, *b]].assign(
        expected=expected, fold=(y + 0.5) / (expected + 0.5), p=p, q=false_discovery_control(p) if len(p) else p
    )
    return result.iloc[np.argsort(-unusual, kind="stable")]


class _Deviation(NamedTuple):
    """How far connections are from what is expected.

    `n` is the number of synapses in both groups, `z` the deviation in units of chance, and `ratio`
    how many times stronger the connection should be in the second group.
    """

    n: np.ndarray
    z: np.ndarray
    ratio: np.ndarray | None


def _deviation(weights, a, b, scale) -> _Deviation:
    x, y = weights[a].to_numpy(float), weights[b].to_numpy(float)
    overall = y.sum() / x.sum()
    ratio = np.full(len(x), overall)
    if scale == "types":
        codes = [weights.index.codes[weights.index.names.index(level)] for level in ("pre", "post")]
        factors = [np.ones(c.max() + 1) for c in codes]

        def expected(k):
            """From the total and the factors of the other types."""
            return x * overall * factors[1 - k][codes[1 - k]]

        for _ in range(10):
            for k in (0, 1):
                factors[k] = (np.bincount(codes[k], y) + PRIOR) / (np.bincount(codes[k], expected(k)) + PRIOR)
        for k in (0, 1):
            # Without the connection itself, which would hide its own difference
            there, usual = (np.bincount(codes[k], v)[codes[k]] - v for v in (y, expected(k)))
            ratio = ratio * (there + PRIOR) / (usual + PRIOR)
    n, share = x + y, ratio / (1 + ratio)
    chance = np.sqrt(np.maximum(n * share * (1 - share), 1e-9))
    return _Deviation(n, (y - n * share) / chance, ratio)


def _usual_spread(usual, min_synapses, size=500):
    """A function for how far connections of some strength usually deviate in the baseline."""
    n, z = (np.concatenate(x) for x in zip(*((d.n, np.abs(d.z)) for d in usual)))
    strong = n >= min_synapses
    n, z = n[strong], z[strong]
    if len(n) < size:
        raise ValueError(
            f"The baseline has only {len(n):,} connections that are strong enough to judge others by, "
            f"and needs {size:,}. Compare more neurons."
        )
    # In classes of strength with equally many connections, and smoothly in between
    limits = np.unique(np.quantile(n, np.linspace(0, 1, min(len(n) // size, 50) + 1)))[1:-1]
    classes = pd.DataFrame({"n": np.log(n), "z": z}).groupby(np.searchsorted(limits, n, "right"))
    at, spread = classes.n.mean().to_numpy(), np.maximum(classes.z.quantile(0.95).to_numpy(), 1)

    def usual_at(n):
        n = np.log(np.maximum(n, 1))
        # Beyond the strongest class, sides differ by the same percentage, which is a growing number
        # of units of chance
        return np.exp(np.interp(n, at, np.log(spread)) + np.maximum(n - at[-1], 0) / 2)

    return usual_at


def _agreed(deviations) -> np.ndarray:
    """The smallest deviation if all are in the same direction, and 0 otherwise."""
    z = np.stack(deviations)
    same = (z > 0).all(axis=0) | (z < 0).all(axis=0)
    return np.where(same, np.abs(z).min(axis=0), 0)
