import networkx as nx
import numpy as np
import pandas as pd

from cocoa.datasets.ds_utils import (
    _add_compound_edges,
    _add_types,
    _combine_directions,
    _group_instance_labels,
    _split_compound,
)
from cocoa.utils import collapse_neuron_nodes


def edges():
    return pd.DataFrame({"pre": [1, 1, 2, 3], "post": [2, 3, 3, 1], "weight": [1, 2, 3, 4]})


def test_relative_sides_use_the_original_neurons():
    e = _add_types(
        edges(), {1: "A", 2: "B", 3: "C"}, ("pre", "post"),
        sides={1: "L", 2: "R", 3: "C"}, sides_rel=True,
    )
    # 3 is on the midline, so nothing is relative to it
    assert e.pre.tolist() == ["A_contra", "A", "B", "C"]
    assert e.post.tolist() == ["B_contra", "C", "C", "A"]


def test_untyped_partners():
    assert _add_types(edges(), {1: "A"}, "pre").pre.tolist() == ["A", "A", 2, 3]
    assert _add_types(edges(), {1: "A"}, "pre", drop_untyped=True).pre.tolist() == ["A", "A"]


def test_compound_labels():
    assert _split_compound("PS008, PS009") == ["PS008", "PS009"]
    assert _split_compound("flywire:PS008,PS009", strict=True) == ["flywire:PS008", "flywire:PS009"]

    G = nx.DiGraph()
    _add_compound_edges(G, ["PS008,PS009", "P1_17a,b"], "type")
    # The parts of "P1_17a,b" are not labels
    assert set(G.nodes) == {"PS008,PS009", "PS008", "PS009"}


def test_equal_edges_from_different_partners_are_summed():
    # Two partners of type T with 5 synapses each
    up = pd.DataFrame({"pre": ["T", "T"], "post": [1, 1], "weight": [5, 5]})
    assert _combine_directions(up, None).weight.tolist() == [10]


def test_edges_between_queries_count_once():
    both = pd.DataFrame({"pre": [1], "post": [2], "weight": [5]})
    assert _combine_directions(both, both).weight.tolist() == [5]


def test_groups_and_instances():
    meta = pd.DataFrame({"bodyId": [1, 2], "group": [np.nan, 1], "instance": ["(X)_L", "7_R"]})
    groups, instances = _group_instance_labels(meta, "mcns")
    # Neuron 1 gives the group its name, but is not marked as a member itself
    assert groups == {1: "mcns_group_1", 2: "mcns_group_1"}
    assert instances == {2: "mcns_instance_7", 7: "mcns_instance_7"}


def test_names_of_neuron_groups_depend_only_on_their_neurons():
    # The mapper breaks ties by these names
    def names(neurons):
        G = nx.DiGraph()
        for neuron, dataset, label in neurons:
            G.add_node(neuron, type="neuron", dataset=dataset)
            G.add_edge(neuron, label, weight=1)
        collapsed = collapse_neuron_nodes(G)
        return {n: d["ids"] for n, d in collapsed.nodes(data=True) if "ids" in d}

    few = names([("A:1", "a", "T1"), ("A:2", "a", "T1"), ("B:1", "b", "T1")])
    assert few == {"group_A:1": "A:1,A:2", "group_B:1": "B:1"}
    more = names([("A:0", "z", "T0"), ("A:1", "z", "T1"), ("A:2", "z", "T1"), ("B:1", "b", "T1")])
    assert few.items() <= more.items()
