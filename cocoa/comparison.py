"""Connections between types, and how they differ between connectomes."""

import itertools

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from scipy.sparse import coo_matrix, csr_matrix
from scipy.special import beta, betainc
from scipy.stats import false_discovery_control, t as t_distribution

from .alignment import match
from .edges import slices
from .ids import with_ids
from .labels import as_list
from .mapping import GraphMapper
from .neurons import Neurons

__all__ = ["agreement", "differences", "label_edges", "t_test", "type_connections"]

# Types with few synapses count as much as this many with the ratio of the whole datasets
PRIOR = 50
# Connections with this many synapses count half as much for the factor of a type as weak ones
STRONG = 30


def type_connections(
    *neurons: Neurons,
    split_by: str | None = None,
    group_of: str = "post",
    across: bool = False,
    mapper: GraphMapper | pd.DataFrame | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Count the synapses between cell types in one or more connectomes.

    ```python
    w = cc.type_connections(fw, mcns, split_by="side")
    w.loc[("vLN27", "DM4_adPN")]
    ```

    Only connections between the given neurons are counted. Select all neurons of the same brain regions in
    each dataset.

    Args:
        *neurons: Neurons of one or more datasets.
        split_by: An annotation field, such as "side". There is one column for each of its values.
            Midline neurons are excluded if this is "side".
        group_of: Assign connections to the group of the postsynaptic ("post") or the presynaptic neuron
            ("pre"). Berg et al. (2026) used the presynaptic neuron, see `t_test`.
        across: Count connections within and between groups separately, for example those from the other
            side of the brain. Datasets can define the side of a neuron in different ways, which can cause
            apparent differences.
        mapper: How to find shared types. See `align`.
        verbose: Print how many synapses are covered.

    Returns:
        A table with one row per connection between two types, `pre` and `post`, that exists in at
        least one group, and a column with its synapses in each group. With `across`, the index has
        a third level of that name, which is True for connections from other groups.
    """
    if group_of not in ("pre", "post"):
        raise ValueError(f"`group_of` must be pre or post, not {group_of!r}.")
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
            # All synapses of the neurons that decide the group, also those with unknown partners
            own = j if group_of == "post" else pd.Index(post.id).get_indexer(edges.pre)
            total += np.bincount(post.group_code.to_numpy()[own[own >= 0]], weight[own >= 0], len(groups))
            both = (i >= 0) & (j >= 0)
            i, j, weight = i[both], j[both], weight[both]
            groups_of = {"pre": pre.group_code.to_numpy()[i], "post": post.group_code.to_numpy()[j]}
            group, other = groups_of[group_of], across & (groups_of["pre"] != groups_of["post"])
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
        print(f"{len(result):,} connections between {len(types):,} types that occur in all groups")
        n = table.group.value_counts()
        direction = "input" if group_of == "post" else "output"
        for group, covered, every in zip(groups, X.sum(axis=0), total):
            print(f"  {group}: {n[group]:,} neurons, {covered / max(every, 1):.0%} of their {direction} synapses are covered")
    return result


def label_edges(edges: pd.DataFrame, labels: Mapping | pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Sum up connections between neurons to connections between their labels.

    ```python
    mapping = cc.GraphMapper().map(pd.concat([mcns.labels, fw.labels]))
    types = cc.label_edges(mcns.edges, mapping[mapping.dataset == "malecns"])
    ```

    Args:
        edges: Connections with the columns `pre`, `post` and `weight`. An optional column `roi` is kept.
        labels: The label of each neuron: a dictionary, or a table with the columns `id` and
            `label`. Connections with other neurons are removed.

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
    """Calculate how often a connection of a given strength exists in another group, and how strong it is.

    Args:
        weights: From `type_connections`.
        bins: Upper limits of the bins for connection strength. By default 1, 2, 3, 4, 5, 10, 20, 50 and
            100.

    Returns:
        One row per pair of groups (`reference` and `other`) and bin. `up_to` is the upper limit of the bin
        for the strength in `reference`, and is infinite for the last bin. `found` is the fraction of these
        connections that exist in `other`. `mean` and the quantiles describe their synapse counts in
        `other`. Missing connections count as 0.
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
    """Find connections that differ more than expected from the variability between similar groups.

    The two sides of one brain differ more than expected from counting statistics. This function uses their
    variability as a baseline: it compares each difference with those between left and right, for
    connections of similar strength.

    ```python
    fw, mcns = ["flywire_left", "flywire_right"], ["malecns_left", "malecns_right"]
    d = cc.differences(w, fw, mcns, baseline=[fw, mcns])
    d[d.q < 0.1]
    ```

    If you compare both sides of each brain, a difference has to be present on both sides. This has more
    statistical power than comparing one side, because reconstruction errors in single neurons rarely affect
    both sides in the same way.

    Differences between two brains can have several causes, such as sex, individual, age, data acquisition
    or different definitions of cell types. Two brains of the same sex may also differ more than the two
    sides of one brain.

    Args:
        weights: From `type_connections`.
        a: The first group (name of a column), or several groups, such as both sides of a brain.
        b: The groups to compare with `a`, in the same order.
        baseline: Pairs of groups without real differences. Use the two sides of each of the compared
            brains, because some datasets are more symmetric than others.
        scale: How to calculate the expected strength. "types" uses the other connections of both types,
            which corrects for differences in completeness and in the number of neurons. "total" only
            corrects for the total number of synapses in each group.
        min_synapses: Exclude connections with fewer synapses than this in `a` and `b` combined, in any of
            the pairs.

    Returns:
        One row per connection, sorted by significance:

            - the synapse counts in all groups
            - `ratio`: strength in `b` relative to `a`, corrected for the total number of synapses
            - `expected`: expected number of synapses in all groups of `b` combined, given `scale`
            - `fold`: observed relative to expected strength. With "types", this is relative to the
              other connections of both types: if a type doubles all but one of its connections, that
              connection has a `fold` of 0.5. Compare it with `ratio`. For `ratio` and `fold`, 0.5 is
              added to both counts to avoid a division by zero. Values for connections that are
              missing in one brain are therefore not exact
            - `p`: fraction of baseline connections that deviate at least as much. It is 1 if the sign of
              the difference is not the same in all pairs
            - `q`: `p` corrected for multiple testing (Benjamini-Hochberg). A small number of real
              differences may not reach a low `q`, so also check the first rows
    """
    a, b = as_list(a), as_list(b)
    _check_groups(weights, *a, *b, *itertools.chain(*baseline))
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


def t_test(
    weights: pd.DataFrame,
    a: Sequence[str],
    b: Sequence[str],
    *,
    scale: float | None = None,
    min_synapses: int | tuple[int, int] = 10,
    min_change: float = 0.3,
) -> pd.DataFrame:
    """Find connections that differ, with the t-test of Berg et al. (2026).

    Berg et al. used this method to find dimorphic connections between FlyWire and the male CNS
    (https://doi.org/10.1016/j.cell.2026.08.015). Use it to repeat or extend that analysis. The paper then
    corrected the result based on the classification of the cell types. This step is not included. In our
    simulations, `differences` found more of the real differences, with fewer false positives. See the page
    "Comparing connections" in the documentation.

    ```python
    w = cc.type_connections(fw, mcns, split_by="side", group_of="pre")
    FW, MCNS = ["flywire_left", "flywire_right"], ["malecns_left", "malecns_right"]
    d = cc.t_test(w, FW, MCNS, min_synapses=(8, 11), scale=0.79)
    d[d.different]
    ```

    The test compares the means of the square roots of the synapse counts in `a` and `b`. The variance
    is estimated for each connection separately, from its left and right side.

    Args:
        weights: From `type_connections`.
        a: The groups of the first dataset, usually its two sides.
        b: The groups of the second dataset.
        scale: Factor for the counts in `b`, as datasets differ in the number of synapses. By default,
            the ratio of the mean counts. This requires the full table, not only some of its rows. The
            paper scaled the male CNS by 0.79.
        min_synapses: A connection is considered noise if the groups in `a` have fewer synapses than this
            combined, and so do those in `b`. Either one number, or one for `a` and one for `b`. The paper
            used 8 for FlyWire and 11 for the male CNS. Above these thresholds, a connection that does not
            differ between the sexes has a 90% chance of being present in the other dataset. To calculate
            this for other data, sum up both sides of each brain and use `agreement`.
        min_change: The minimum difference after scaling, as a fraction of the larger value.

    Returns:
        One row per connection, in the order of `weights`:

            - the synapse counts in all groups, not scaled
            - `ratio`: strength in `b` relative to `a`, after scaling
            - `t`: the t-statistic. It is infinite if the counts are identical within `a` and within `b`
            - `p`: from a two-sided test
            - `q`: `p` corrected for multiple testing (Benjamini-Hochberg)
            - `noise`: True if the connection is below `min_synapses` in both
            - `different`: True if `q` is at most 0.1, the relative difference is at least `min_change`,
            and the connection is not noise
    """
    a, b = as_list(a), as_list(b)
    _check_groups(weights, *a, *b)
    if min(len(a), len(b)) < 2:
        raise ValueError("Both `a` and `b` need at least two groups, such as the two sides, to estimate the variance.")
    if len({*a, *b}) < len(a) + len(b):
        raise ValueError("Each group can only be used once, because the samples must be independent.")
    x, y = (weights[some].to_numpy(float) for some in (a, b))
    if not x.any() or not y.any():
        raise ValueError(f"There are no synapses in {', '.join(b if x.any() else a)}.")
    if scale is None:
        scale = x.mean() / y.mean()  # per group, as there can be more in one than in the other
    limits = (min_synapses, min_synapses) if np.isscalar(min_synapses) else min_synapses
    noise = (x.sum(axis=1) < limits[0]) & (y.sum(axis=1) < limits[1])
    y = y * scale

    freedom = len(a) + len(b) - 2
    rx, ry = np.sqrt(x), np.sqrt(y)
    squares = sum(((r - r.mean(axis=1, keepdims=True)) ** 2).sum(axis=1) for r in (rx, ry))
    error = np.sqrt(squares / freedom * (1 / len(a) + 1 / len(b)))
    difference = ry.mean(axis=1) - rx.mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(difference == 0, 0, difference / error)
    p = 2 * t_distribution.sf(np.abs(t), freedom)
    # Connections that only exist in other groups are not tested
    exists = (x.any(axis=1) | y.any(axis=1))
    q = np.ones(len(p))
    if exists.any():
        q[exists] = false_discovery_control(p[exists])

    x, y = x.mean(axis=1), y.mean(axis=1)
    change = np.abs(y - x) / np.maximum(np.maximum(x, y), 1e-9)
    return weights[[*a, *b]].assign(
        ratio=(y + 0.5) / (x + 0.5), t=t, p=p, q=q, noise=noise,
        different=(q <= 0.1) & (change >= min_change) & ~noise,
    )


def _check_groups(weights, *names):
    for name in names:
        if name not in weights:
            raise ValueError(f"There is no group {name!r}. There are: {', '.join(map(str, weights))}.")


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
            f"The baseline has only {len(size):,} connections with enough synapses, but at least "
            f"{per_class:,} are required. Select more neurons."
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
