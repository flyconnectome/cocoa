"""Finding labels that several datasets share.

Datasets name neurons differently: what is "PS008" in one may be "PS008,PS009" in another. All
labels are put into a graph, in which neurons point to their labels and compound labels to their
parts. Neurons of different datasets that can be reached from each other belong together. Each
group is then split as finely as possible, as long as every part has neurons of all datasets.
"""

import re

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
        datasets = labels.dataset.unique()
        if len(datasets) < 2:
            return self._most_specific(labels)

        groups, edges = self._edges(labels)
        shared = []
        whole = _graph(groups, edges)
        for nodes in nx.connected_components(whole):
            if not _has_all(whole, nodes, datasets):
                continue
            G = self._without_dead_ends(_part(whole, nodes))
            if not _has_all(G, G, datasets):
                continue
            n_labels = sum("dataset" not in d for _, d in G.nodes(data=True))
            for part in _split(G) if n_labels > 1 else [G]:
                # A compound label can hold a part together that has lost its neurons
                for nodes in nx.connected_components(part):
                    if _has_all(part, nodes, datasets):
                        name = self._name(n for n in nodes if "dataset" not in part.nodes[n])
                        shared += [(n, name) for n in nodes if "dataset" in part.nodes[n]]

        shared = pd.DataFrame(shared, columns=["group", "label"], dtype=object)
        mapping = groups.merge(shared, on="group")[["dataset", "id", "label"]]
        if self.keep:
            kept = labels[labels.label.isin(self.keep)].drop_duplicates(["dataset", "id"])
            mapping = pd.concat([mapping, kept[mapping.columns]])
            mapping = mapping.drop_duplicates(["dataset", "id"])  # the first, which is shared
        return mapping.sort_values(["dataset", "id"], ignore_index=True)

    def graph(self, labels: pd.DataFrame, around: str | Iterable[str]) -> nx.Graph:
        """Everything that is connected with some labels, to see why neurons were matched.

        Neurons with the same labels are one node, with their dataset as `dataset`, their number
        as `size` and their IDs as `ids`. The other nodes are labels.
        """
        around = _as_list(around)
        groups, edges = self._edges(self._prepare(labels))
        G = _graph(groups, edges)
        if missing := [label for label in around if label not in G]:
            raise ValueError(f"No neuron is labelled {', '.join(map(repr, missing))}.")
        nodes = set().union(*(nx.node_connected_component(G, label) for label in around))
        members = groups[groups.group.isin(nodes)].groupby("group").id.apply(list)
        G = _part(G, nodes)
        nx.set_node_attributes(G, members.to_dict(), "ids")
        return G

    def _prepare(self, labels):
        labels = labels.copy()
        if self.strict:
            named = labels.label.where(
                labels.source.isin(["group", "instance"]), labels.vocabulary + ":" + labels.label
            )
            labels["label"] = named
        return labels[~labels.label.isin(self.exclude)]

    def _most_specific(self, labels):
        """The label with the fewest neurons. Named ones win over groups of unnamed neurons."""
        labels = labels.drop_duplicates(["dataset", "id", "label"])
        n = labels.label.value_counts()
        order = pd.DataFrame(
            {"n": labels.label.map(n), "unnamed": labels.source.isin(["group", "instance"])}
        )
        # Stable, so that the first column wins if there is no other difference
        labels = labels.loc[order.sort_values(["n", "unnamed"], kind="stable").index]
        labels = labels.drop_duplicates(["dataset", "id"])[["dataset", "id", "label"]]
        return labels.sort_values(["dataset", "id"], ignore_index=True)

    def _edges(self, labels):
        """Neurons with their group, and the edges between groups and labels.

        Neurons with exactly the same labels form a group, which makes the graph much smaller.
        """
        labels = labels.drop_duplicates(["dataset", "id", "label"])
        neurons = (
            labels.sort_values("label")
            .groupby(["dataset", "id"], sort=False)
            .label.agg("\n".join)
            .reset_index(name="labels")
        )
        # Ties are decided by name. So these must depend on the neurons in the group only.
        neurons["name"] = neurons.dataset + ":" + neurons.id.astype(str)
        by_labels = neurons.groupby(["dataset", "labels"])
        neurons["group"] = "group_" + by_labels.name.transform("min")
        neurons["size"] = by_labels.id.transform("size")

        first = neurons.drop_duplicates("group")
        first = first.assign(label=first.labels.str.split("\n")).explode("label")
        edges = [first[["group", "label", "size"]].set_axis(["a", "b", "weight"], axis=1)]

        counts = labels.label[labels.label.str.contains(",")].value_counts()
        parts = pd.DataFrame(
            [(c, part, n) for c, n in counts.items() for part in _parts(c)],
            columns=["a", "b", "weight"],
        )
        synonyms = pd.DataFrame(
            [(a, b, 0) for a, bs in self.synonyms.items() for b in bs], columns=["a", "b", "weight"]
        )
        edges = pd.concat([*edges, parts, synonyms]).astype({"weight": "int64"})
        # In a fixed order, as ties are decided by it, too
        edges = edges.groupby(["a", "b"], as_index=False).weight.sum()
        return neurons[["dataset", "id", "group", "size"]], edges

    def _without_dead_ends(self, G):
        """Only the labels that connect neurons of different datasets."""
        neurons = {n: d["dataset"] for n, d in G.nodes(data=True) if "dataset" in d}
        keep = set()
        for start, dataset in neurons.items():
            before, distance = nx.dijkstra_predecessor_and_distance(G, start, weight=None)
            for end, other in neurons.items():
                if other == dataset or end not in distance:
                    continue
                for path in _paths(before, start, end):
                    if self.allow_indirect or not any(n in neurons for n in path[1:-1]):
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
    if label.startswith(("(", "CB.")):
        return []
    # The vocabulary, if labels are matched strictly. It belongs to all parts.
    prefix = m.group() if (m := re.match(r"\w+:", label)) else ""
    parts = [p.strip() for p in label.removeprefix(prefix).split(",")]
    return [] if any(len(p) == 1 for p in parts) else [prefix + p for p in parts]


def _graph(groups, edges):
    G = nx.Graph()
    G.add_weighted_edges_from(edges.itertuples(index=False, name=None))
    first = groups.drop_duplicates("group").set_index("group")
    nx.set_node_attributes(G, first[["dataset", "size"]].to_dict("index"))
    return G


def _part(G, nodes) -> nx.Graph:
    """Part of a graph, in a fixed order, because networkx decides ties by it."""
    H = nx.Graph()
    H.add_nodes_from((n, G.nodes[n]) for n in sorted(nodes))
    H.add_weighted_edges_from((a, b, w) for a, b, w in G.edges(H, data="weight") if b in H)
    return H


def _paths(before, start, end):
    """All shortest paths between two nodes, given the nodes before each on the way."""
    if start == end:
        yield [start]
        return
    for node in before[end]:
        for path in _paths(before, start, node):
            yield [*path, end]


def _has_all(G, nodes, datasets) -> bool:
    return {G.nodes[n]["dataset"] for n in nodes if "dataset" in G.nodes[n]} == set(datasets)


def _split(G) -> list[nx.Graph]:
    """Split in two, again and again, as long as both halves have neurons of all datasets.

    The proportion of neurons between datasets must not change much, either.
    """

    def sizes(G):
        n = {}
        for _, d in G.nodes(data=True):
            if "dataset" in d:
                n[d["dataset"]] = n.get(d["dataset"], 0) + d["size"]
        return n

    def ratio(n):
        return max(n.values()) / min(n.values())

    whole = sizes(G)
    halves = nx.community.greedy_modularity_communities(G, best_n=2, weight="weight")
    if len(halves) < 2:
        return [G]
    for nodes in halves:
        half = sizes(G.subgraph(nodes))
        if half.keys() != whole.keys() or not 1 / 2.5 <= ratio(half) / ratio(whole) <= 2.5:
            return [G]
    return [part for nodes in halves for part in _split(_part(G, nodes))]
