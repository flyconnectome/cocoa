"""Finding labels that several datasets share. docs/concepts.md explains how it works."""

import itertools
import warnings

from collections.abc import Iterable, Mapping

import networkx as nx
import numpy as np
import pandas as pd

from .labels import as_list, split, with_own, without

__all__ = ["GraphMapper"]

# More types than this for one shared label are suspicious. The most among hemibrain, FlyWire, the
# male CNS and MANC is 12.
CLUMP = 20
# Matched neurons are not named after a label that has less than this share of the neurons of the most
# common one
MINORITY = 0.1
# A name is common for types that have at least this share of the neurons with this name
COMMON = 0.05


class GraphMapper:
    """Find labels that several datasets share.

    ```python
    mapper = cc.GraphMapper(synonyms={"Giant Fiber": "DNp01"})
    p = cc.align(hb, mcns, mapper=mapper)
    ```

    With a single dataset, each neuron gets its most specific label: the label from the dataset itself that
    is shared by the fewest neurons.

    Args:
        strict: Only match labels of the same vocabulary. The hemibrain type "PS008" then
            matches the column `hemibrainType` of the male CNS, but not its column `type`.
        allow_indirect: Also match neurons that are only connected through other neurons.
        synonyms: Pairs of labels that mean the same.
        exclude: Labels to ignore, also as patterns such as "/KC". See `Recipe`.
        keep: Labels to use even if they do not occur in all datasets.
        names: How to name matched neurons: "first" uses the simplest of their labels, except for labels
            that only few of the neurons have, "all" combines all labels, separated by semicolons.
        min_share: Threshold for ignoring likely annotation errors. A label from another dataset is
            ignored if fewer than this fraction of the neurons with the label have the neuron's type,
            and the label does not fit this type: fewer than this fraction of its neurons have it, or
            fewer than half if the label mostly belongs to other types. A single error can otherwise
            connect two large types. Labels that are the same as the type, with or without its suffix,
            are always kept. Use 0 to keep all labels.
        prefer_groups: With a single dataset, treat groups like any other label. Groups approximate cell
            types within the dataset, and are usually finer. By default, they are only used for neurons
            without a type.
    """

    def __init__(
        self,
        *,
        strict: bool = False,
        allow_indirect: bool = False,
        synonyms: Mapping[str, str | Iterable[str]] | None = None,
        exclude: Iterable[str] = (),
        keep: Iterable[str] = (),
        names: str = "first",
        min_share: float = 0.05,
        prefer_groups: bool = False,
    ):
        if names not in ("first", "all"):
            raise ValueError(f"`names` must be 'first' or 'all', got {names!r}.")
        self.strict = strict
        self.allow_indirect = allow_indirect
        self.synonyms = {k: as_list(v) for k, v in (synonyms or {}).items()}
        self.exclude = as_list(exclude)
        self.keep = as_list(keep)
        self.names = names
        self.min_share = min_share
        self.prefer_groups = prefer_groups

    def map(self, labels: pd.DataFrame) -> pd.DataFrame:
        """The shared label of each neuron, as a table with `dataset`, `id` and `label`.

        Neurons without a shared label are excluded.

        Args:
            labels: Labels of all datasets, as in `Neurons.labels`. Include the labels of all neurons, not
                only of those to compare, because partners need labels as well.
        """
        n_datasets = labels.dataset.nunique()  # all of them, even if no label is left of one
        every = self._prepare(labels)
        labels = self._fitting(every)
        if n_datasets < 2:
            return self._most_specific(labels)

        neurons, whole = self._graph(labels)
        shared = []
        for connected in _pieces(whole, n_datasets):
            # This can leave several pieces, and some without neurons of all datasets
            for piece in _pieces(self._without_dead_ends(connected), n_datasets):
                for G in _split(piece):
                    name = self._name(G)
                    shared += [(n, name) for n, d in G.nodes(data=True) if "dataset" in d]

        shared = pd.DataFrame(shared, columns=["group", "label"], dtype=object)
        mapping = neurons.merge(shared, on="group")[["dataset", "id", "label"]]
        if self.keep:
            # Also those that do not fit, as these only do harm when they connect others
            kept = every.loc[every.plain.isin(self.keep), mapping.columns]
            # The first of each neuron, which is the shared one if there is one
            mapping = pd.concat([mapping, kept]).drop_duplicates(["dataset", "id"])
        self._warn_of_clumps(mapping, labels)
        return mapping.sort_values(["dataset", "id"], ignore_index=True)

    def graph(self, labels: pd.DataFrame, around: str | Iterable[str]) -> nx.Graph:
        """The part of the graph that is connected to the given labels. Shows why neurons were matched.

        Neurons with the same labels are combined into one node with the attributes `dataset`, `size`
        (neuron count) and `ids`. All other nodes are labels.
        """
        around = as_list(around)
        labels = self._fitting(self._prepare(labels))
        neurons, G = self._graph(labels)
        prefixes = {"", *labels.prefix}  # or as in the results of `map`
        found = {label: [p + label for p in prefixes if p + label in G] for label in around}
        if missing := [label for label, nodes in found.items() if not nodes]:
            raise ValueError(f"No neuron is labelled {', '.join(map(repr, missing))}.")
        nodes = set()
        for node in itertools.chain(*found.values()):
            nodes |= nx.node_connected_component(G, node)
        G = _part(G, nodes)
        ids = neurons[neurons.group.isin(nodes)].groupby("group").id.apply(list)
        nx.set_node_attributes(G, ids.to_dict(), "ids")
        return G

    def _prepare(self, labels):
        """Without excluded labels, and with the vocabulary in front if only that may match."""
        labels = without(with_own(labels), self.exclude)
        prefix = (labels.vocabulary.astype(str) + ":").where(labels.vocabulary.notna(), "")
        labels = labels.assign(plain=labels.label, prefix=prefix if self.strict else "")
        labels["label"] = labels.prefix + labels.plain
        return labels

    def _fitting(self, labels) -> pd.DataFrame:
        """Without names from other datasets that do not fit the type of a neuron. See `min_share`."""
        # Numbered like the labels, but only those of neurons with a type
        rows = labels.merge(self._own_types(labels), how="left").dropna(subset="type")
        name = ["dataset", "vocabulary", "label"]

        def neurons(*columns):
            return rows.groupby(list(columns)).id.transform("nunique")

        n, of_type, of_name = neurons(*name, "type"), neurons("dataset", "type"), neurons(*name)
        most = rows.assign(n=n).groupby(name).n.transform("max")
        # Neurons of all types that the name is common for, as there can be several, such as R7 and R8.
        # Not by `min_share`, as more names would pass with a higher one
        once = ~rows.duplicated([*name, "type"]) & (n >= COMMON * of_name)
        main = rows.assign(n=n.where(once, 0)).groupby(name).n.transform("sum")
        rare = n < self.min_share * of_type
        # Several neurons do not have the same wrong name, if most of their type have it. A type with a
        # single neuron can be one of many with the same coarse name
        elsewhere = (most > of_name / 2) & (n < 2) | (main > of_name / 2) & (n < of_type / 2)
        # "FB4P" is right for the types "FB4P" and "FB4P_a"
        plain = dict(zip(labels.label, labels.plain))
        same = [f"{plain[own]}_".startswith(f"{x}_") for own, x in zip(rows.type, rows.plain)]
        wrong = (n < self.min_share * of_name) & (rare | elsewhere) & ~rows.own & ~np.array(same, dtype=bool)
        return labels[~np.isin(np.arange(len(labels)), rows.index[wrong])]

    def _own_types(self, labels) -> pd.DataFrame:
        """What neurons are called in their own dataset, in the column `type`."""
        return self._most_specific(labels[labels.own]).rename(columns={"label": "type"})

    def _types_per_label(self, mapping, labels) -> pd.Series:
        """How many types of one dataset each shared label combines, most first."""
        types = mapping.merge(self._own_types(labels)).groupby(["label", "dataset"]).type.nunique()
        return types.groupby("label").max().sort_values(ascending=False, kind="stable")

    def _warn_of_clumps(self, mapping, labels):
        """Mistakes in labels can tie types together that have nothing in common."""
        types = self._types_per_label(mapping, labels)
        if len(clumps := types[types > CLUMP]):
            some = ", ".join(f"{label!r} ({n:,} types)" for label, n in clumps.head(3).items())
            warnings.warn(
                f"{len(clumps):,} shared labels combine suspiciously many types: {some}. Mistakes in "
                "labels can be the reason. `GraphMapper` can ignore more of them with a higher "
                "`min_share`, or some labels with `exclude`. Its `graph` shows what is connected.",
                stacklevel=4,
            )

    def _most_specific(self, labels):
        """The label with the fewest neurons, if possible one of the dataset itself.

        Names from other datasets are often only known for some neurons of a type, and would split
        it. Groups come last, or are only used for ties.
        """
        labels = labels.drop_duplicates(["dataset", "id", "label"])
        n = labels.label.map(labels.label.value_counts())
        group = labels.vocabulary.isna()
        labels = labels.assign(n=n, group=group, foreign=~labels.own & ~group)
        # Stable, so that the first column wins if there is no other difference
        order = ["foreign", "n", "group"] if self.prefer_groups else ["group", "foreign", "n"]
        labels = labels.sort_values(order, kind="stable")
        labels = labels.drop_duplicates(["dataset", "id"])[["dataset", "id", "label"]]
        return labels.sort_values(["dataset", "id"], ignore_index=True)

    def _graph(self, labels):
        """All neurons with their group, and the graph of these groups and all labels.

        Neurons with exactly the same labels form a group, which makes the graph much smaller.
        """
        labels = labels.drop_duplicates(["dataset", "id", "label"])
        by_neuron = {}
        in_order = labels.sort_values("label")
        for dataset, i, label in zip(in_order.dataset, in_order.id, in_order.label):
            by_neuron.setdefault((dataset, i), []).append(label)
        neurons = pd.DataFrame(by_neuron.keys(), columns=["dataset", "id"])
        neurons["labels"] = list(map(tuple, by_neuron.values()))

        # Ties are decided by name. So these must depend on the neurons in the group only.
        neurons["name"] = neurons.dataset + ":" + neurons.id.astype(str)
        by_labels = neurons.sort_values("name").groupby(["dataset", "labels"])
        neurons["group"] = "group_" + by_labels.name.transform("first")
        neurons["size"] = by_labels.id.transform("size")
        groups = neurons.drop_duplicates("group").set_index("group")

        names = ["a", "b", "weight"]
        named = groups[["labels", "size"]].explode("labels").reset_index()
        compound = labels[labels.plain.str.contains(",")].groupby(["prefix", "plain"]).size()
        parts = pd.DataFrame(
            [
                (prefix + label, prefix + part, n)
                for (prefix, label), n in compound.items()
                for part in split(label)
            ],
            columns=names,
        )
        edges = pd.concat([named.set_axis(names, axis=1), parts])
        # In a fixed order, as ties are decided by it, too
        edges = edges.groupby(["a", "b"], as_index=False).weight.sum()

        G = nx.from_pandas_edgelist(edges, "a", "b", "weight")
        nx.set_node_attributes(G, groups[["dataset", "size"]].to_dict("index"))
        self._add_synonyms(G, labels.prefix.unique())
        return neurons[["dataset", "id", "group"]], G

    def _add_synonyms(self, G, prefixes):
        def nodes(label):
            """In any vocabulary, or a new one, as it can connect others that are labels."""
            return [p + label for p in prefixes if p + label in G] or [label]

        for a, others in self.synonyms.items():
            for b in others:
                for x, y in itertools.product(nodes(a), nodes(b)):
                    if not G.has_edge(x, y):
                        G.add_edge(x, y, weight=0)

    def _without_dead_ends(self, G):
        """Only the labels that connect neurons of different datasets."""
        neurons = {n: d["dataset"] for n, d in G.nodes(data=True) if "dataset" in d}
        # Paths start at a copy of a neuron. Without `allow_indirect`, one cannot leave the others.
        H = nx.DiGraph(G) if self.allow_indirect else nx.DiGraph()
        for a, b in itertools.chain(G.edges, ((b, a) for a, b in G.edges)):
            H.add_edge(("start", a) if a in neurons else a, b)
        keep = set()
        for start, dataset in neurons.items():
            for end, paths in nx.single_source_all_shortest_paths(H, ("start", start)):
                if neurons.get(end, dataset) != dataset:
                    keep.add(start)
                    keep.update(node for path in paths for node in path[1:])
        return _part(G, keep)

    def _name(self, G):
        labels = {n for n, d in G.nodes(data=True) if "dataset" not in d}
        if self.names == "all":
            # Without compound labels that say nothing new
            known = {x for x in labels if x.count(",") and labels.issuperset(split(x) or [None])}
            return "; ".join(sorted(labels - known))
        # Not after a label that hardly any of the neurons have. Nobody has those that are only in `synonyms`
        having = {x: set(G[x]) - labels for x in labels}
        neurons = {}
        for x in labels:
            # Neurons with a compound label also have its parts
            compounds = [c for c, d in G[x].items() if c in labels and d["weight"] and c.count(",") > x.count(",")]
            neurons[x] = sum(G.nodes[n]["size"] for n in having[x].union(*(having[c] for c in compounds)))
        common = MINORITY * max(neurons.values())
        labels = {x for x, n in neurons.items() if n >= common or not n}
        return min(labels, key=lambda x: (x.count(","), x))


def _part(G, nodes) -> nx.Graph:
    """Part of a graph, in a fixed order, because networkx decides ties by it."""
    H = nx.Graph()
    H.add_nodes_from((n, G.nodes[n]) for n in sorted(nodes))
    H.add_weighted_edges_from((a, b, w) for a, b, w in G.edges(H, data="weight") if b in H)
    return H


def _pieces(G, n_datasets):
    """The connected pieces of a graph that have neurons of all datasets."""
    for nodes in nx.connected_components(G):
        if len(_sizes(G, nodes)) == n_datasets:
            yield _part(G, nodes)


def _sizes(G, nodes) -> dict[str, int]:
    """The number of neurons from each dataset."""
    sizes = {}
    for n in nodes:
        if dataset := G.nodes[n].get("dataset"):
            sizes[dataset] = sizes.get(dataset, 0) + G.nodes[n]["size"]
    return sizes


def _split(G) -> list[nx.Graph]:
    """Split in two, again and again, as long as both halves have neurons of all datasets.

    The proportion of neurons between datasets must not change much, either.
    """

    def ratio(sizes):
        return max(sizes.values()) / min(sizes.values())

    whole = _sizes(G, G)
    halves = nx.community.greedy_modularity_communities(G, best_n=2, weight="weight")
    if len(halves) < 2:
        return [G]
    for nodes in halves:
        half = _sizes(G, nodes)
        if len(half) < len(whole) or not 1 / 2.5 <= ratio(half) / ratio(whole) <= 2.5:
            return [G]
    return [part for nodes in halves for part in _split(_part(G, nodes))]
