"""Finding labels that several datasets share. docs/concepts.md explains how it works."""

import itertools

from collections.abc import Iterable, Mapping

import networkx as nx
import pandas as pd

__all__ = ["GraphMapper"]


class GraphMapper:
    """Finds the labels that datasets share, from a table of labels.

    ```python
    from cocoa.mapping import GraphMapper

    mapper = GraphMapper(synonyms={"Giant Fiber": "DNp01"})
    p = cc.align(hb, mcns, mapper=mapper)
    ```

    With a single dataset, each neuron gets its most specific label.

    Args:
        strict: Only match labels of the same vocabulary. The hemibrain type "PS008" then
            matches the column `hemibrainType` of the male CNS, but not its column `type`.
        allow_indirect: Also match neurons through other neurons that have a label with each.
        synonyms: Pairs of labels that mean the same.
        exclude: Labels to ignore.
        keep: Labels to use even if not all datasets have them.
        names: What to call neurons that belong together: "first" uses the simplest of their
            labels, and "all" lists all of them.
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
    ):
        if names not in ("first", "all"):
            raise ValueError(f"`names` must be 'first' or 'all', got {names!r}.")
        self.strict = strict
        self.allow_indirect = allow_indirect
        self.synonyms = {k: _as_list(v) for k, v in (synonyms or {}).items()}
        self.exclude = _as_list(exclude)
        self.keep = _as_list(keep)
        self.names = names

    def map(self, labels: pd.DataFrame) -> pd.DataFrame:
        """The shared label of each neuron, as a table with `dataset`, `id` and `label`.

        Neurons without one are left out.

        Args:
            labels: Labels of all datasets, as in `Neurons.labels`. Use those of all neurons, not
                only the ones to compare, as their partners need labels, too.
        """
        labels = self._prepare(labels)
        n_datasets = labels.dataset.nunique()
        if n_datasets < 2:
            return self._most_specific(labels)

        neurons, whole = self._graph(labels)
        shared = []
        for nodes in nx.connected_components(whole):
            if len(_sizes(whole, nodes)) < n_datasets:
                continue
            G = self._without_dead_ends(_part(whole, nodes))
            for part in _split(G):
                # A compound label can hold a part together that has lost its neurons
                for nodes in nx.connected_components(part):
                    if len(_sizes(part, nodes)) == n_datasets:
                        name = self._name(n for n in nodes if "dataset" not in part.nodes[n])
                        shared += [(n, name) for n in nodes if "dataset" in part.nodes[n]]

        shared = pd.DataFrame(shared, columns=["group", "label"], dtype=object)
        mapping = neurons.merge(shared, on="group")[["dataset", "id", "label"]]
        if self.keep:
            kept = labels.loc[labels.plain.isin(self.keep), mapping.columns]
            # The first of each neuron, which is the shared one if there is one
            mapping = pd.concat([mapping, kept]).drop_duplicates(["dataset", "id"])
        return mapping.sort_values(["dataset", "id"], ignore_index=True)

    def graph(self, labels: pd.DataFrame, around: str | Iterable[str]) -> nx.Graph:
        """Everything that is connected with some labels, to see why neurons were matched.

        Neurons with the same labels are one node, with their dataset as `dataset`, their number
        as `size` and their IDs as `ids`. The other nodes are labels.
        """
        around = _as_list(around)
        neurons, G = self._graph(self._prepare(labels))
        if missing := [label for label in around if label not in G]:
            raise ValueError(f"No neuron is labelled {', '.join(map(repr, missing))}.")
        nodes = set().union(*(nx.node_connected_component(G, label) for label in around))
        G = _part(G, nodes)
        ids = neurons[neurons.group.isin(nodes)].groupby("group").id.apply(list)
        nx.set_node_attributes(G, ids.to_dict(), "ids")
        return G

    def _prepare(self, labels):
        """Without excluded labels, and with the vocabulary in front if only that may match."""
        labels = labels[~labels.label.isin(self.exclude)]
        prefix = (labels.vocabulary + ":").where(labels.vocabulary.notna(), "")
        labels = labels.assign(plain=labels.label, prefix=prefix if self.strict else "")
        labels["label"] = labels.prefix + labels.plain
        return labels

    def _most_specific(self, labels):
        """The label with the fewest neurons. Named ones win over groups of unnamed neurons."""
        labels = labels.drop_duplicates(["dataset", "id", "label"])
        n = labels.label.map(labels.label.value_counts())
        labels = labels.assign(n=n, unnamed=labels.vocabulary.isna())
        # Stable, so that the first column wins if there is no other difference
        labels = labels.sort_values(["n", "unnamed"], kind="stable")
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
                for part in _parts(label)
            ],
            columns=names,
        )
        edges = pd.concat([named.set_axis(names, axis=1), parts])
        # In a fixed order, as ties are decided by it, too
        edges = edges.groupby(["a", "b"], as_index=False).weight.sum()

        G = nx.Graph()
        G.add_weighted_edges_from(edges.itertuples(index=False, name=None))
        nx.set_node_attributes(G, groups[["dataset", "size"]].to_dict("index"))
        self._add_synonyms(G, labels.prefix.unique())
        return neurons[["dataset", "id", "group"]], G

    def _add_synonyms(self, G, prefixes):
        for a, others in self.synonyms.items():
            for b in others:
                # They are often from different vocabularies
                for x, y in itertools.product(prefixes, prefixes):
                    if x + a in G and y + b in G and not G.has_edge(x + a, y + b):
                        G.add_edge(x + a, y + b, weight=0)

    def _without_dead_ends(self, G):
        """Only the labels that connect neurons of different datasets."""
        neurons = {n: d["dataset"] for n, d in G.nodes(data=True) if "dataset" in d}
        keep = set()
        for start, dataset in neurons.items():
            for end, paths in nx.single_source_all_shortest_paths(G, start):
                if neurons.get(end, dataset) == dataset:
                    continue
                for path in paths:
                    if self.allow_indirect or neurons.keys().isdisjoint(path[1:-1]):
                        keep.update(path)
        return _part(G, keep)

    def _name(self, labels):
        if self.names == "all":
            return ",".join(sorted({p.strip() for label in labels for p in label.split(",")}))
        return min(labels, key=lambda x: (x.count(","), x))


def _as_list(x) -> list:
    return [x] if isinstance(x, str) else list(x)


def _parts(label: str) -> list[str]:
    """The parts of a compound label: "PS008" and "PS009" for "PS008,PS009".

    Not everything with a comma is one: "(M_adPNm4,M_adPNm5)b", "CB.FB3,4A9" and "P1_17a,b".
    """
    parts = [p.strip() for p in label.split(",")]
    if label.startswith(("(", "CB.")) or any(len(p) == 1 for p in parts):
        return []
    return parts


def _part(G, nodes) -> nx.Graph:
    """Part of a graph, in a fixed order, because networkx decides ties by it."""
    H = nx.Graph()
    H.add_nodes_from((n, G.nodes[n]) for n in sorted(nodes))
    H.add_weighted_edges_from((a, b, w) for a, b, w in G.edges(H, data="weight") if b in H)
    return H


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
    if len(whole) < 2:
        return [G]
    halves = nx.community.greedy_modularity_communities(G, best_n=2, weight="weight")
    if len(halves) < 2:
        return [G]
    for nodes in halves:
        half = _sizes(G, nodes)
        if len(half) < len(whole) or not 1 / 2.5 <= ratio(half) / ratio(whole) <= 2.5:
            return [G]
    return [part for nodes in halves for part in _split(_part(G, nodes))]
