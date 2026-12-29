"""Connections between types, and how they differ between connectomes."""

import itertools

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from scipy.sparse import coo_matrix, csr_matrix
from scipy.special import beta, betainc
from scipy.stats import false_discovery_control

from .alignment import match
from .edges import slices
from .ids import with_ids
from .labels import as_list
from .mapping import GraphMapper
from .neurons import Neurons

__all__ = ["agreement", "differences", "label_edges", "type_connections"]

# Types with few synapses count as much as this many with the ratio of the whole datasets
PRIOR = 50
# Connections with this many synapses count half as much for the factor of a type as weak ones
STRONG = 30


def type_connections(
    *neurons: Neurons,
    split_by: str | None = None,
    across: bool = False,
    mapper: GraphMapper | pd.DataFrame | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Count the synapses between types, side by side for several connectomes.

    ```python
    w = cc.type_connections(fw, mcns, split_by="side")
    w.loc[("vLN27", "DM4_adPN")]
    ```

    Only connections between the given neurons count, so choose the same parts of the brain in all
    datasets, and all neurons of these.

    Args:
        *neurons: Neurons of one or more datasets.
        split_by: An annotation, such as "side", for a column per value. Connections are
            counted by the group of the postsynaptic neuron, wherever the other one is from. Midline neurons are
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
    if gone := {n.dataset for n in neurons} - set(table.dataset):
        raise ValueError(f"None of the neurons in {', '.join(sorted(gone))} have a usable value of {split_by!r}.")
    groups = table.groupby("dataset", sort=False).group.unique().map(sorted).explode().to_numpy()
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
        if post.empty:
            continue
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
            part = pd.DataFrame({"key": key, "group": group, "weight": weight})
            parts.append(part.groupby(["key", "group"], as_index=False).weight.sum())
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
        labels = with_ids(labels, "labels").dropna(subset="label").drop_duplicates("id").set_index("id").label
    labels = pd.Series(labels, dtype=object).astype("category")
    by = ["pre", "post", *(["roi"] if "roi" in edges else [])]

    def add_up(part):
        # Some synapses are in no neuropil
        return part.groupby(by, as_index=False, observed=True, dropna=False).weight.sum()

    def with_labels(part):
        return part.assign(pre=part.pre.map(labels), post=part.post.map(labels)).dropna(subset=["pre", "post"])

    parts = [add_up(with_labels(part)) for part in slices(edges)] or [with_labels(edges)]
    return add_up(pd.concat(parts)).astype({"pre": object, "post": object})


def agreement(weights: pd.DataFrame, *, bins: list[float] | None = None) -> pd.DataFrame:
    """How often a connection of a given strength is found again, and how strong it is there.

    Args:
        weights: From `type_connections`.
        bins: Limits of the classes of strength. By default 1, 2, 3, 4, 5, 10, 20, 50 and 100.

    Returns:
        One row for each pair of groups and class of strength in the first one, `reference`. The
        class is given as its largest number of synapses, `up_to`, which is infinite for the last one. `found` is the fraction of these
        connections that exist in `other`. `mean` and the quantiles are for their synapses there,
        where missing connections count as 0.
    """
    limits = [0, *(bins or [1, 2, 3, 4, 5, 10, 20, 50, 100]), np.inf]
    parts = {}
    for a, b in itertools.permutations(weights.columns, 2):
        there = weights[weights[a] > 0]
        up_to = pd.cut(there[a], limits, labels=limits[1:]).astype(float).rename("up_to")
        other = there[b].groupby(up_to)
        quantiles = other.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
        quantiles.columns = ["q05", "q25", "median", "q75", "q95"]
        found = (there[b] > 0).groupby(up_to).mean()
        part = pd.concat({"connections": other.size(), "found": found, "mean": other.mean()}, axis=1)
        parts[a, b] = part.join(quantiles)
    return pd.concat(parts, names=["reference", "other"]).reset_index()


def differences(
    weights: pd.DataFrame,
    a: str | Sequence[str],
    b: str | Sequence[str],
    *,
    baseline: Sequence[Sequence[str]],
    scale: str = "types",
    min_synapses: int = 10,
) -> pd.DataFrame:
    """Which connections differ more than expected, judged by groups that should be the same.

    Even the two sides of one brain differ much more than chance alone would explain. So each
    difference is compared with those between two such groups, for connections of similar strength.

    ```python
    fw, mcns = ["flywire_left", "flywire_right"], ["malecns_left", "malecns_right"]
    d = cc.differences(w, fw, mcns, baseline=[fw, mcns])
    d[d.q < 0.1]
    ```

    With both sides of each brain, only differences that are there on both sides count. That finds
    far more than one side alone, as mistakes in single neurons are rarely the same on both.

    What this finds are differences between these two brains, for whatever reason: sex, individual,
    age, how the data was made, or types that are defined differently. Two brains of the same sex may
    well differ more than the two sides of one.

    Args:
        weights: From `type_connections`.
        a: The first group, as the name of a column, or several that are to agree.
        b: The groups to compare them with, in the same order.
        baseline: Pairs of groups that should be the same. Use both sides of each of the brains that
            are compared, as some brains are more symmetric than others.
        scale: What to expect if a connection is the same in both. "types" accounts for how many
            synapses its two types have with others, which differs with the completeness of a
            dataset and with the number of neurons. "total" only does so for whole groups.
        min_synapses: Leave out connections with fewer than this in `a` and `b` together, in any
            of the pairs.

    Returns:
        One row per connection, the most unusual first:

            - the synapses in all groups
            - `ratio`: how many times stronger it is in `b`, if the groups had equally many synapses
            - `expected`: the synapses to expect in all groups of `b` together, given `scale`
            - `fold`: how many times stronger it is than expected. With "types", this is relative to
              the other connections of its types: if a type doubles all but one of its connections,
              that one has a `fold` of 0.5. Compare it with `ratio`. Half a synapse is added to both
              numbers, here and for `ratio`, so for connections that are missing in one brain,
              the values only say "very large" or "very small"
            - `p`: the fraction of connections in the baseline that differ at least as much. It is 1 if
              one side is stronger and the other one weaker than expected
            - `q`: the largest fraction of false findings to expect among all rows up to this one. A few
              differences alone cannot reach a small `q`, however large they are. So look at the
              first rows, too
    """
    a, b = as_list(a), as_list(b)
    for name in {*a, *b, *itertools.chain(*baseline)}:
        if name not in weights:
            raise ValueError(f"There is no group {name!r}. There are: {', '.join(map(str, weights))}.")
    if len(a) != len(b):
        raise ValueError("Name as many groups in `a` as in `b`, as they are compared in pairs.")
    if len({*a, *b}) < len(a) + len(b):
        raise ValueError("Each group can only be in one of the pairs, as they must be independent. Use a single pair.")
    if len(baseline) < len(a):
        raise ValueError(f"To compare {len(a)} pairs of groups, `baseline` needs at least as many.")
    if scale not in ("types", "total"):
        raise ValueError(f"`scale` must be types or total, not {scale!r}.")

    usual = [_deviation(weights, *pair, scale) for pair in baseline]
    found = [_deviation(weights, *pair, scale) for pair in zip(a, b)]
    spread = _usual_spread(usual, min_synapses)
    usual, found = ([d._replace(z=d.z / spread(d.size)) for d in some] for some in (usual, found))
    # Connections that vary much in one brain do so in others, so pairs are combined connection by
    # connection. Only the direction is independent, as nothing makes the left side the stronger one
    null = np.sort(np.concatenate([
        _agreed(some, min_synapses, (1, *signs))[1]
        for some in itertools.combinations(usual, len(a))
        for signs in itertools.product((1, -1), repeat=len(a) - 1)
    ]))
    keep, unusual = _agreed(found, min_synapses)
    # Rounding must not decide between equal ones
    p = (len(null) - np.searchsorted(null, unusual - 1e-9) + 1) / (len(null) + 1)

    x, y = (weights[some].to_numpy(float)[keep] for some in (a, b))
    expected = (x * np.stack([d.ratio[keep] for d in found], axis=1)).sum(axis=1)
    overall = (x * [d.overall for d in found]).sum(axis=1)
    y = y.sum(axis=1)
    result = weights.loc[keep, [*a, *b]].assign(
        ratio=(y + 0.5) / (overall + 0.5),
        expected=expected,
        fold=(y + 0.5) / (expected + 0.5),
        p=p,
        q=false_discovery_control(p) if len(p) else p,
    )
    return result.iloc[np.argsort(-unusual, kind="stable")]


class _Deviation(NamedTuple):
    """How far connections are from what is expected.

    `n` is the number of synapses in both groups, and `size` how many would say as much if both
    should have equally many. `z` is the deviation in units of chance, `ratio` how many times
    stronger the connection should be in the second group, and `overall` how many times more synapses
    that group has.
    """

    n: np.ndarray
    size: np.ndarray
    z: np.ndarray
    ratio: np.ndarray
    overall: float


def _deviation(weights, a, b, scale) -> _Deviation:
    x, y = weights[a].to_numpy(float), weights[b].to_numpy(float)
    n, overall = x + y, y.sum() / x.sum()
    ratio = np.full(len(x), overall)
    if scale == "types":
        # A factor for each type, so that its connections have the expected strength on average.
        # Strong ones vary more, and one that is different must not decide for all others. Both groups
        # say equally much about what is strong, or chance in the larger one would shift the factors.
        weight = 1 / (1 + (x * np.sqrt(overall) + y / np.sqrt(overall)) / STRONG)
        pre, post = (weights.index.codes[weights.index.names.index(level)] for level in ("pre", "post"))
        X = csr_matrix((weight * x * overall, (pre, post)))
        sides = [(X, pre, post), (X.T.tocsr(), post, pre)]
        there = [np.bincount(codes, weight * y, X.shape[k]) for k, (_, codes, _) in enumerate(sides)]
        factors = [np.ones(size) for size in X.shape]
        for _ in range(10):
            for k, (expected, _, _) in enumerate(sides):
                factors[k] = (there[k] + PRIOR) / (expected @ factors[1 - k] + PRIOR)
        for k, (expected, codes, others) in enumerate(sides):
            # Without the connection itself, which would hide its own difference
            rest = there[k][codes] - weight * y
            usual = (expected @ factors[1 - k])[codes] - weight * x * overall * factors[1 - k][others]
            ratio = ratio * (rest + PRIOR) / (np.maximum(usual, 0) + PRIOR)
    share = ratio / (1 + ratio)
    z = np.sqrt(n) * (share * (1 - share)) ** 0.25 * (_stretch((y + 0.5) / (n + 1)) - _stretch(share))
    return _Deviation(n, 4 * n * share * (1 - share), z, ratio, overall)


def _stretch(share):
    """A scale for fractions on which large deviations in both directions are equally common.

    Otherwise, two groups of which one has most of the synapses could not be compared with two equal
    ones. This is the integral of (x (1 - x))^-0.75. With an exponent of -0.5, it would be the
    arcsine, which is right if only chance matters, and with -1 the logarithm of the odds, which is
    right if connections vary by some percentage. Here, both do.
    """
    return betainc(0.25, 0.25, share) * beta(0.25, 0.25)


def _usual_spread(usual, min_synapses, per_class=500):
    """A function for how far connections of some strength usually deviate in the baseline."""
    strong = [d.n >= min_synapses for d in usual]
    size = np.concatenate([d.size[some] for d, some in zip(usual, strong)])
    z = np.concatenate([np.abs(d.z[some]) for d, some in zip(usual, strong)])
    if len(size) < per_class:
        raise ValueError(
            f"The baseline has only {len(size):,} connections that are strong enough to judge others by, "
            f"and needs {per_class:,}. Compare more neurons."
        )
    # In classes of strength with equally many connections, and smoothly in between
    limits = np.unique(np.quantile(size, np.linspace(0, 1, min(len(size) // per_class, 50) + 1)))[1:-1]
    classes = pd.DataFrame({"at": np.log(size), "z": z}).groupby(np.searchsorted(limits, size, "right"))
    at, spread = classes["at"].mean().to_numpy(), np.maximum(classes.z.quantile(0.95).to_numpy(), 1)

    def usual_at(size):
        x = np.log(np.maximum(size, 1))
        # Beyond the strongest class, sides differ by the same percentage, which is a growing number
        # of units of chance
        return np.exp(np.interp(x, at, np.log(spread)) + np.maximum(x - at[-1], 0) / 2)

    return usual_at


def _agreed(some, min_synapses, signs=1) -> tuple[np.ndarray, np.ndarray]:
    """Which connections are strong enough in all pairs, and the smallest deviation of each of these.

    It is 0 if not all have the same direction, after some are turned around by `signs`.
    """
    strong = np.min([d.n for d in some], axis=0) >= min_synapses
    z = np.stack([d.z[strong] for d in some], axis=1) * signs
    same = (z > 0).all(axis=1) | (z < 0).all(axis=1)
    return strong, np.where(same, np.abs(z).min(axis=1), 0)
