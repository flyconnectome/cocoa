"""The new interface on small made-up connectomes, and on the reference data."""

import warnings

from datetime import datetime
from types import SimpleNamespace

import connecto as co
import numpy as np
import pandas as pd
import pytest

import cocoa as cc

from cocoa import GraphMapper
from helpers import made_up, neurons
from reference_data import read

# The one neuron for which the mapping differs from the old one. Its own type is CL090_d. The old
# code told neurons apart that have the same labels in different columns, and gave it CL090_c.
DIFFERS = 24587


@pytest.fixture(scope="module")
def both():
    return neurons("hemibrain"), neurons("malecns")


# ----------------------------------------------------------------- the reference


def test_mapping_is_as_before(reference):
    expected = read("expected_mapping")
    expected.loc[expected.id == DIFFERS, "label"] = "CL090_d"
    pd.testing.assert_frame_equal(reference.mapping, expected)


def test_strict_mapping_is_as_before(both):
    found = GraphMapper(strict=True, min_share=0).map(pd.concat([n.labels for n in both]))
    pd.testing.assert_frame_equal(found, read("expected_mapping_strict"))


def test_neurons_are_as_before(reference):
    columns = ["dataset", "id", "label", "cn_frac"]
    pd.testing.assert_frame_equal(reference.neurons[columns], read("expected_neurons"))


def test_features_are_as_before(reference):
    X, columns = reference.features["connectivity"].X.tocoo(), reference.features["connectivity"].columns
    found = pd.concat(
        [
            reference.neurons[["dataset", "id"]].iloc[X.row].reset_index(drop=True),
            columns.iloc[X.col].reset_index(drop=True),
        ],
        axis=1,
    ).assign(weight=X.data)

    def table(features):
        # See DIFFERS
        label = features.label.replace(["CL090_c", "CL090_d"], "CL090_c or d")
        keys = ["dataset", "id", "direction", "label"]
        return features.assign(label=label).groupby(keys).weight.sum()

    pd.testing.assert_series_equal(table(found), table(read("expected_features")), check_dtype=False)


# ------------------------------------------------------------------------ labels


def labels(**datasets):
    """`labels(a={1: "T1", 2: ["T1", "T2"]})`, most specific label first."""
    rows = [
        (dataset, i, label, f"column{n}", dataset)
        for dataset, neurons in datasets.items()
        for i, names in neurons.items()
        for n, label in enumerate([names] if isinstance(names, str) else names)
    ]
    return pd.DataFrame(rows, columns=["dataset", "id", "label", "source", "vocabulary"])


def mapped(table, **settings):
    """`{"a1": "T1"}` for neuron 1 of dataset a"""
    m = GraphMapper(**settings).map(table)
    return dict(zip(m.dataset + m.id.astype(str), m.label))


def foreign(table, column="column1"):
    """The labels from this column are names in another dataset."""
    other = table.source == column
    return table.assign(vocabulary=table.vocabulary.where(~other, "z"), own=~other)


def ignored(table, **settings):
    """The labels that do not fit the type of a neuron, such as `["a1 T1"]`."""
    def names(x):
        return x.dataset + x.id.astype(str) + " " + x.label
    mapper = GraphMapper(**settings)
    return sorted(set(names(table)) - set(names(mapper._fitting(mapper._prepare(table)))))


def test_only_labels_that_all_datasets_have():
    table = labels(a={1: "T1", 2: "T2"}, b={1: "T1", 3: "T3"})
    assert mapped(table) == {"a1": "T1", "b1": "T1"}
    assert mapped(table, keep=["T2"]) == {"a1": "T1", "b1": "T1", "a2": "T2"}
    three = pd.concat([table, labels(c={1: "T2"})])
    assert mapped(three) == {}


def test_compound_labels_match_their_parts():
    table = labels(a={1: "PS008", 2: "PS009"}, b={1: "PS008,PS009"})
    assert mapped(table) == dict.fromkeys(["a1", "a2", "b1"], "PS008")
    assert mapped(table, names="all") == dict.fromkeys(["a1", "a2", "b1"], "PS008; PS009")


@pytest.mark.parametrize("label", ["P1_17a,b", "CB.FB3,4A9", "(M_adPNm4,M_adPNm5)b"])
def test_not_everything_with_a_comma_is_compound(label):
    first = label.strip("(").split(",")[0]
    assert mapped(labels(a={1: label}, b={1: first})) == {}


def test_groups_are_split_as_finely_as_possible():
    """All four share the coarse label, but the fine ones match on their own."""
    fine = {i: [f"T{'a' if i < 4 else 'b'}", "T"] for i in range(8)}
    found = mapped(labels(a=fine, b=fine))
    together = [{found[f"{d}{i}"] for d in "ab" for i in ids} for ids in (range(4), range(4, 8))]
    assert [len(names) for names in together] == [1, 1] and together[0] != together[1]
    # With no fine labels in one dataset, only the coarse one is left
    assert set(mapped(labels(a=fine, b=dict.fromkeys(range(8), "T"))).values()) == {"T"}


def test_strict_mapping_compares_within_a_vocabulary():
    table = labels(a={1: "X"}, b={1: "X"})
    assert mapped(table) and not mapped(table, strict=True)
    table["vocabulary"] = "a"
    assert mapped(table, strict=True) == {"a1": "a:X", "b1": "a:X"}


@pytest.mark.parametrize("vocabulary", ["a", "flywire-production"])
def test_strict_compound_labels_keep_their_vocabulary(vocabulary):
    table = labels(a={1: "PS009"}, b={1: "PS008,PS009"}).assign(vocabulary=vocabulary)
    assert mapped(table, strict=True) == dict.fromkeys(["a1", "b1"], f"{vocabulary}:PS009")


def test_groups_that_were_split_have_different_names():
    """They were called LC24,LC25 both, and so became one label again."""
    fine = {i: ["LC24" if i < 4 else "LC25", "LC24,LC25"] for i in range(8)}
    found = mapped(labels(a=fine, b=fine), names="all")
    assert found["a1"] == found["b1"] != found["a5"] == found["b5"]


def test_other_types_do_not_get_in_the_way_of_a_split():
    """U is connected through G only, and its proportions used to prevent the split of T1."""
    a = {1: ["Ta1", "T1", "G"], 2: ["Ta2", "T1", "G"], 3: ["U", "G"]}
    b = {1: ["Ta1", "T1"], 2: ["Ta2", "T1"]} | {i: "U" for i in range(10, 20)}
    found = mapped(labels(a=a, b=b))
    assert found["a1"] == found["b1"] != found["a2"] == found["b2"]


@pytest.mark.parametrize("a, b", [("PS100,", "LC200,"), ("PS100,,PS101", "LC200,,LC201")])
def test_stray_commas(a, b):
    assert mapped(labels(a={1: a}, b={1: b})) == {}
    assert len(mapped(labels(a={1: a}, b={1: "PS100"}))) == 2


def test_excluded_parts_of_compound_labels():
    table = labels(a={1: "KC1,PS009"}, b={1: "KC1,PS010"})
    assert len(mapped(table)) == 2
    assert mapped(table, exclude="KC1") == {}


def test_other_neurons_do_not_hide_a_match():
    """The way from a1 to b1 is shorter through a2, which is not allowed."""
    a, b = {1: "X1,X2", 2: ["X1,X2", "ZZ"]}, {1: ["Y1,Y2", "ZZ"]}
    assert set(mapped(labels(a=a, b=b), synonyms={"X1": "Y1"})) == {"a1", "a2", "b1"}


def test_synonyms_and_excluded_labels():
    table = labels(a={1: "Giant Fiber", 2: "KC"}, b={1: "DNp01", 2: "KC"})
    assert mapped(table, exclude="KC") == {}
    found = mapped(table, synonyms={"Giant Fiber": "DNp01"})
    assert found["a1"] == found["b1"] == "DNp01" and found["a2"] == "KC"


@pytest.mark.parametrize("synonyms", [
    {"DNp01": ["Giant Fiber", "GF"]}, {"Giant Fiber": "DNp01", "GF": "DNp01"},
])
def test_synonyms_through_a_name_that_nobody_has(synonyms):
    table = labels(a={1: "Giant Fiber"}, b={1: "GF"})
    assert mapped(table, synonyms=synonyms) == {"a1": "DNp01", "b1": "DNp01"}


@pytest.mark.parametrize("strict", [False, True])
def test_labels_without_a_vocabulary(strict):
    table = labels(a={1: "T"}, b={1: "T"}).assign(vocabulary=np.nan)
    assert mapped(table, strict=strict) == {"a1": "T", "b1": "T"}


def test_strict_mapping_heeds_the_other_settings():
    """They used to be compared with "a:KC", so they did nothing."""
    table = labels(a={1: "Giant Fiber", 2: "KC", 3: "T"}, b={1: "DNp01", 2: "KC"})
    table.loc[table.label == "KC", "vocabulary"] = "a"
    settings = {"synonyms": {"Giant Fiber": "DNp01"}, "exclude": "KC", "keep": "T"}
    found = mapped(table, strict=True, **settings)
    assert found == {"a1": "a:Giant Fiber", "b1": "a:Giant Fiber", "a3": "a:T"}


def test_matches_through_other_neurons():
    # Neuron 1 of `a` has a label in common only with neuron 2, which has one in common with `b`
    table = labels(a={1: "group", 2: ["group", "T"]}, b={1: "T"})
    assert mapped(table) == {"a2": "T", "b1": "T"}
    assert set(mapped(table, allow_indirect=True)) == {"a1", "a2", "b1"}


def test_mapping_does_not_depend_on_the_order_of_labels(both):
    table = pd.concat([n.labels for n in both])
    table = table[table.label.str.match("LC|PS|SMP|CL09")]
    a = GraphMapper().map(table)
    pd.testing.assert_frame_equal(a, GraphMapper().map(table.sample(frac=1, random_state=1)))


def test_one_dataset_uses_the_most_specific_labels():
    table = labels(a={1: ["MeTu4", "MeTu4e"], 2: ["MeTu4", "MeTu4e"], 3: ["MeTu4"]})
    assert mapped(table) == {"a1": "MeTu4e", "a2": "MeTu4e", "a3": "MeTu4"}


def test_one_dataset_prefers_names_to_groups():
    table = labels(a={i: ["AVLP040", f"mcns_group_{i // 2}"] for i in range(4)} | {9: "mcns_group_9"})
    table["vocabulary"] = table.vocabulary.where(~table.label.str.startswith("mcns"))
    assert set(mapped(table).values()) == {"AVLP040", "mcns_group_9"}
    finer = mapped(table, prefer_groups=True)
    assert set(finer.values()) == {"mcns_group_0", "mcns_group_1", "mcns_group_9"}
    # But not if they are no finer than the type
    table.loc[table.label == "mcns_group_1", "label"] = "mcns_group_0"
    assert set(mapped(table, prefer_groups=True).values()) == {"AVLP040", "mcns_group_9"}


def test_the_graph_shows_why_neurons_match():
    table = labels(a={1: "PS008", 2: "PS008"}, b={7: "PS008,PS009"})
    G = GraphMapper().graph(table, around="PS009")
    assert {"PS008", "PS009", "PS008,PS009"} < set(G)
    assert sorted(d["ids"] for _, d in G.nodes(data=True) if "ids" in d) == [[1, 2], [7]]
    with pytest.raises(ValueError, match="No neuron is labelled 'PS010'"):
        GraphMapper().graph(table, around="PS010")
    for label in ("PS009", "a:PS009"):  # as in the data, or in the mapping
        G = GraphMapper(strict=True).graph(table.assign(vocabulary="a"), around=label)
        assert "a:PS009" in G


def test_names_that_do_not_fit_the_type_are_ignored():
    """One neuron tied two large types together, and with them everything connected to these."""
    names = {i: ["A", "A"] if i < 100 else ["B", "B"] for i in range(200)}
    table = labels(x=names | {0: ["A", "B"]}, y=names)
    table = foreign(table)
    assert set(mapped(table, min_share=0).values()) == {"A", "B"}  # few enough to be split again
    # The result is the same as if it was not there, and does not depend on the order of rows
    clean = mapped(table[(table.id != 0) | (table.label != "B")])
    assert mapped(table) == clean == mapped(table.sample(frac=1, random_state=0))
    assert ignored(table) == ["x0 B"]


def test_a_wrong_name_that_belongs_to_several_types():
    """As in BANC: 40 neurons called R7p are of type R7, 30 of type R8, and one is an AVLP059."""
    x = {i: ["R7" if i < 40 else "R8", "R7p"] for i in range(70)} | {i: ["AVLP059", "AVLP059"] for i in range(70, 75)}
    x[70] = ["AVLP059", "R7p"]
    x |= {i: [f"Other{i}", "R7p"] for i in range(75, 84)}  # so that neither R7 nor R8 has more than half
    y = {i: "R7p" for i in range(40)} | {i: "AVLP059" for i in range(40, 44)}
    table = foreign(labels(x=x, y=y))
    # The others can be right, as nothing contradicts them
    assert ignored(table) == ["x70 R7p"]
    found = mapped(table)
    assert found["x71"] == found["y40"] == "AVLP059" != found["x0"]


def test_a_name_for_many_small_types_is_kept():
    """A coarse name is common for none of them, but right for all."""
    names = {i: [f"T{i // 2}", "coarse"] for i in range(60)}
    assert ignored(foreign(labels(x=names, y={i: "coarse" for i in range(60)}))) == []
    # Also for a type with a single neuron, if others have many
    names = {i: ["IN03_a" if i < 30 else "IN03_b", "IN03"] for i in range(60)} | {60: ["IN03_g", "IN03"], 61: ["IN03", "IN03"]}
    table = foreign(labels(x=names, y={i: "IN03" for i in range(60)}))
    assert ignored(table) == [] and mapped(table)["x60"] == "IN03"


def test_a_higher_share_ignores_more():
    rng = np.random.default_rng(0)
    types = rng.choice([f"T{i}" for i in range(12)], 600, p=[0.3, 0.2, 0.1, *[0.4 / 9] * 9])
    names = [t if rng.random() < 0.7 else rng.choice(["T0", "T1", "T2"]) for t in types]
    table = foreign(labels(x={i: [t, n] for i, (t, n) in enumerate(zip(types, names))}, y=dict(enumerate(types))))
    found = [set(ignored(table, min_share=s)) for s in (0.02, 0.05, 0.1, 0.2, 0.4)]
    assert all(a <= b for a, b in zip(found, found[1:])) and len(found[0]) < len(found[-1])


def test_neurons_are_not_named_after_an_exception():
    both = ["R7", "AVLP059"]  # in other proportions than R7, so that these are not split off
    table = labels(x={i: "R7" for i in range(40)} | {40: both}, y={i: "R7" for i in range(40)} | dict.fromkeys(range(40, 43), both))
    assert set(mapped(table).values()) == {"R7"}
    # But after the simplest one otherwise, also if others are more common
    table = labels(x={i: "FB4P" for i in range(5)}, y={i: ["FB4P", "FB4P_a" if i < 2 else "FB4P_b"] for i in range(9)})
    assert set(mapped(table).values()) == {"FB4P"}


def test_names_of_neurons_with_compound_labels():
    """Neurons with a compound label count once for each of its parts, however many these are."""
    parts = [f"P{i:02}" for i in range(12)]
    table = labels(x={i: ",".join(parts) for i in range(12)}, y=dict(enumerate(parts)))
    assert set(mapped(table).values()) == {"P00"}
    # Also if they have both. 6 of 46 neurons are called CB1, and it would be too few of 66
    x = dict.fromkeys(range(20), ["PS8", "PS8,PS9"]) | dict.fromkeys(range(20, 25), ["CB1", "PS8"])
    y = dict.fromkeys(range(15), "PS8") | dict.fromkeys(range(15, 20), "PS8,PS9") | {20: ["CB1", "PS8"]}
    table = labels(x=x, y=y)
    assert set(mapped(table).values()) == {"CB1"}


def test_own_types_do_not_depend_on_the_name_of_the_dataset():
    ann = pd.DataFrame({"id": range(200), "cell_type": ["A"] * 100 + ["B"] * 100, "note": None})
    ann["hemibrain_type"] = ann.cell_type.where(ann.id != 0, "B")
    for name, recipe in (("flywire", None), ("mine", cc.RECIPES["flywire"])):
        found = cc.Neurons(name, annotations=ann, labels=recipe).labels
        assert found.own.tolist() == (found.source == "cell_type").tolist()
        assert ignored(found) == [f"{name}0 B"]
    # Also if this source has none of them
    found = cc.make_labels(ann.drop(columns="cell_type"), cc.RECIPES["flywire"], "flywire")
    assert not found.own.any()


def test_one_dataset_prefers_its_own_names():
    """Names from others split its types, as only some neurons have them."""
    table = foreign(labels(x={1: ["A", "Z"], 2: "A", 3: "A", 4: ["B", "Z"]}))
    lone = pd.DataFrame({"dataset": "x", "id": 5, "label": ["Z"], "source": "column1", "vocabulary": "z"})
    for prefer_groups in (False, True):
        found = mapped(pd.concat([table, lone]), prefer_groups=prefer_groups)
        assert found == {"x1": "A", "x2": "A", "x3": "A", "x4": "B", "x5": "Z"}


def test_small_types_keep_a_name_that_all_of_them_have():
    """LC31c and LC31a of FlyWire are both LC31 in hemibrain."""
    names = {i: ["LC31a", "LC31"] for i in range(98)}
    small = foreign(labels(x=names | {98: ["LC31c", "LC31"], 99: ["LC31c", "LC31"]}))
    assert not ignored(small)
    # But a single neuron is no evidence
    single = foreign(labels(x=names | {98: ["T4", "LC31"]}))
    assert ignored(single) == ["x98 LC31"]


def test_labels_to_keep_are_never_ignored():
    names = {i: ["A"] if i < 100 else ["B", "Z"] for i in range(200)} | {0: ["A", "Z"]}
    table = foreign(labels(x=names, y={1: "none"}))
    assert (GraphMapper(keep="Z").map(table).label == "Z").sum() == 101
    # They still do not tie types together
    names = {i: ["A", "A"] if i < 100 else ["B", "B"] for i in range(200)}
    table = foreign(labels(x=names | {0: ["A", "B"]}, y=names))
    G = GraphMapper(keep=["A", "B"]).graph(table, around="A")
    assert "B" not in G and set(mapped(table, keep=["A", "B"]).values()) == {"A", "B"}


def test_tables_of_labels_without_all_columns():
    """From before `own`, or with rows of the user."""
    table = pd.concat([labels(a={1: "T1"}).assign(own=True), labels(a={2: "T2"}, b={1: "T1", 2: "T2"})])
    assert mapped(table) == {"a1": "T1", "a2": "T2", "b1": "T1", "b2": "T2"}
    # As read from a file, and with a group, which has no vocabulary
    group = pd.DataFrame({"dataset": "a", "id": [3], "label": "a_group_3", "source": "group", "vocabulary": None})
    nullable = pd.concat([table, group]).drop(columns="own").convert_dtypes()
    assert mapped(nullable) == mapped(table)
    assert cc.Neurons("a", [1], labels=nullable).labels.own.tolist() == [True, True, False]
    n = cc.Neurons("a", [1, 2], labels=table, edges=pd.DataFrame({"pre": [1], "post": [2], "weight": [1]}))
    assert n.labels.own.tolist() == [True, True]
    assert len(cc.align(n, verbose=False)) == 2


@pytest.mark.parametrize("label, kept", [
    ("SNxxxx", False), ("SNxxxx_AbNX", False), ("SNtaxx", False), ("SAppxx", False), ("R7_unclear", False),
    ("mNSC_unknown", False), ("TBD", False), ("SNxx04", True), ("SNta29", True), ("INXXX441", True),
])
def test_placeholders_are_not_types(label, kept):
    for dataset in ("malecns", "manc", "banc", "flywire"):
        ann = pd.DataFrame({"id": [1, 2], "type": [label, "T1"]})
        assert (label in set(cc.make_labels(ann, cc.RECIPES[dataset], dataset).label)) == kept


@pytest.mark.parametrize("gap", [None, "", " "])
@pytest.mark.parametrize("kind", [object, "string"])
def test_groups_with_large_ids(kind, gap):
    group = 720575940621522189
    ann = pd.DataFrame({"id": [1, 2, 3, 4], "group": pd.Series([str(group)] * 2 + [None, gap], dtype=kind)})
    found = cc.make_labels(ann, cc.Recipe({"id": "x"}, groups="x"), "x")
    assert set(found.label[found.vocabulary.isna()]) == {f"x_group_{group}"}


def test_fetched_connections_can_be_saved(tmp_path):
    ds = FakeDataset()
    edges = EDGES[EDGES.pre != EDGES.post].drop(columns="roi")
    edges.attrs["connecto"] = {"fetched": datetime.now(), "partners": "all"}
    ds.edges = lambda ids, **kwargs: edges
    n = cc.Neurons(ds, [1, 2])
    n.edges.to_parquet(tmp_path / "edges.parquet")
    assert len(cc.Neurons(ds, [1, 2], edges=tmp_path / "edges.parquet").edges)


def test_your_own_mapping_needs_no_annotations():
    """Datasets with a recipe were asked for them, which needs a login."""
    ds = FakeDataset()
    ds.spec = SimpleNamespace(segmentation_source=None)
    ds.get = lambda **kwargs: (_ for _ in ()).throw(ConnectionError("no login"))
    mapping = pd.DataFrame({"dataset": "hemibrain", "id": [1, 2, 3], "label": "T"})
    with pytest.warns(UserWarning, match="no annotations for 'hemibrain', as this failed: no login"):
        assert len(cc.align(cc.Neurons(ds, [1, 2]), mapper=mapping, verbose=False)) == 2
    with pytest.raises(ConnectionError):
        cc.align(cc.Neurons(ds, [1, 2]), verbose=False)


@pytest.mark.parametrize("exclude", ["KC1", ["KC1"], "/KC", {"/.*1$"}])
def test_excluded_labels_are_the_same_everywhere(exclude):
    ann = pd.DataFrame({"id": [1, 2, 3], "type": ["KC1", "PS008,KC1", "PS008"]})
    recipe = cc.Recipe({"type": "x"}, exclude=exclude)
    assert cc.make_labels(ann, recipe, "x").label.tolist() == ["PS008"]
    mapper = GraphMapper(exclude=exclude)
    assert mapper.map(cc.make_labels(ann, cc.Recipe({"type": "x"}), "x")).label.tolist() == ["PS008"]


def test_two_datasets_of_one_brain_have_the_same_names():
    """The own types of this one counted as names from elsewhere."""
    table = labels(**{"flywire-production": {i: ["A", "A"] if i < 100 else ["B", "B"] for i in range(200)} | {0: ["A", "B"]}})
    table["vocabulary"] = table.source.map({"column0": "flywire", "column1": "hemibrain"})
    table["own"] = table.vocabulary == "flywire"
    assert ignored(table) == ["flywire-production0 B"]
    ann = pd.DataFrame({"id": [1], "cell_type": "A", "hemibrain_type": "B"})
    edges = pd.DataFrame({"pre": [1], "post": 2, "weight": 1})
    p = cc.align(cc.Neurons("flywire-production", annotations=ann, edges=edges), verbose=False)
    assert "label_hemibrain" in p.neurons and "label_flywire" not in p.neurons


def test_names_shared_by_several_types_are_kept():
    """Three fine types of x have one name in z, in which one of them is much rarer."""
    fine = ["A1"] * 40 + ["A2"] * 40 + ["A3"] * 2
    table = labels(x={i: [t, "A"] for i, t in enumerate(fine)})
    assert not ignored(foreign(table))


def test_what_ignoring_wrong_names_changes(both):
    table = pd.concat([n.labels for n in both])
    a, b = (GraphMapper(min_share=s).map(table).set_index(["dataset", "id"]).label for s in (0, 0.05))
    a, b = a.align(b)
    changed = a.fillna("") != b.fillna("")
    assert a[changed].value_counts().to_dict() == {"PFNm": 1}


def test_suspicious_clumps_are_reported():
    table = labels(x={i: [f"T{i}", "all"] for i in range(30)}, y={1: "all"})
    with pytest.warns(UserWarning, match=r"1 shared labels combine .*'all' \(30 types\).*min_share"):
        GraphMapper().map(table)


@pytest.mark.parametrize("n, shown", [(10, False), (11, True)])
def test_large_shared_labels_are_shown(n, shown, capsys):
    """Below the number for a warning, but more than usual."""
    edges = pd.DataFrame({"pre": [1], "post": [2], "weight": [1]})
    table = labels(x={i: [f"T{i}", "all"] for i in range(1, n + 1)}, y={1: "all", 2: "all"})
    a, b = (cc.Neurons(d, [1, 2], edges=edges, labels=table[table.dataset == d]) for d in "xy")
    cc.align(a, b)
    assert ("1 shared labels combine more than 10 types of one dataset: all (11 types)" in capsys.readouterr().out) == shown
    # Labels that are excluded do not count
    cc.align(a, b, mapper=GraphMapper(exclude=["/T1.*"]))
    assert "combine more than" not in capsys.readouterr().out


def test_the_left_side_of_the_hemibrain_is_reported():
    with pytest.warns(UserWarning, match="1 hemibrain neurons are on the left side.*side=\"right\""):
        cc.align(made_up("hemibrain"), made_up("y"), verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cc.align(made_up("hemibrain", ids=[2]), made_up("y"), verbose=False)


def test_recipe_for_the_male_cns():
    ann = pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 6, 7],
        "type": ["KC", None, None, None, " ", None, None],
        "flywireType": ["KCab", None, None, None, None, None, None],
        "group": [None, None, 2, 99, None, 98, None],
        "instance": [None, None, None, None, "7_L", None, "(maybe)_R"],
        "side": ["left", "left", "right", "left", "left", "center", "right"],
    })
    found = cc.make_labels(ann, cc.RECIPES["malecns"], "malecns")
    assert list(zip(found.id, found.label, found.vocabulary.fillna("nobody"))) == [
        (1, "KCab", "flywire"),  # KC is too coarse
        (2, "mcns_group_2", "nobody"),  # which gives the group its name
        (3, "mcns_group_2", "nobody"),
        (6, "mcns_group_98", "nobody"),  # alone, but on the midline. 4 is just alone
        (5, "mcns_instance_7", "nobody"),
        (7, "mcns_instance_7", "nobody"),
    ]


def test_morphology_types_of_hemibrain():
    """neuPrint does not have them, but they follow from the types."""
    ann = read("hemibrain_annotations").rename(columns={"bodyId": "id"}).dropna(subset="type")
    found = cc.make_labels(ann, cc.RECIPES["hemibrain"], "hemibrain")
    assert set(found.vocabulary) == {"hemibrain"}
    coarse = found[found.source == "type without suffix"].label
    assert coarse.tolist() == ann.morphology_type.tolist()


def test_annotations_can_be_spelled_differently():
    """neuPrint has `flywireType`, and Clio `flywire_type`."""
    ann = pd.DataFrame({"id": [1], "type": ["A"], "flywire_type": ["B"], "hemibrain_type": ["C"]})
    found = cc.make_labels(ann, cc.RECIPES["malecns"], "malecns")
    assert found.source.tolist() == ["type", "flywireType", "hemibrainType"]


def test_exact_names_of_columns_come_first():
    ann = pd.DataFrame({"id": [1], "cell_type": ["A"], "cellType": ["B"]})
    for column, label in (("cellType", "B"), ("cell_type", "A")):
        assert cc.make_labels(ann, cc.Recipe({column: "x"}), "x").label.tolist() == [label]


def test_coarse_parts_of_compound_labels():
    ann = pd.DataFrame({"id": [1, 2], "type": ["KC,PS009", "PS008,PS009"]})
    found = cc.make_labels(ann, cc.Recipe({"type": "x"}, exclude=["KC"]), "x")
    assert found.label.tolist() == ["PS008,PS009"]


@pytest.mark.parametrize("column", ["label", "source", "dataset", "vocabulary"])
def test_columns_can_have_any_name(column):
    ann = pd.DataFrame({"id": [1], column: ["A"]})
    found = cc.make_labels(ann, cc.Recipe({column: "v"}), "x")
    assert found.to_numpy().tolist() == [["x", 1, "A", column, "v", True]]


def test_only_groups_count_as_unnamed():
    """Instances can be real names, if somebody chooses them as labels."""
    ann = pd.DataFrame({"id": [1], "instance": ["DA1_L"]})
    found = cc.make_labels(ann, cc.Recipe({"instance": "hemibrain"}), "x")
    assert found.vocabulary.tolist() == ["hemibrain"]


# ------------------------------------------------------------------------- edges

EDGES = pd.DataFrame({"pre": [1, 1, 1, 2, 9], "post": [2, 2, 1, 3, 8],
                      "weight": [3, 4, 5, 6, 7], "roi": ["A", "B", "A", "A", "A"]})


@pytest.mark.parametrize("kind", ["table", "feather", "parquet", "csv", "csv.gz"])
@pytest.mark.parametrize("names", [("pre", "post", "weight"), ("body_pre", "body_post", "syn_count")])
def test_reading_edges(kind, names, tmp_path):
    table = EDGES.rename(columns=dict(zip(EDGES, names)))
    source = table if kind == "table" else tmp_path / f"edges.{kind}"
    if kind in ("feather", "parquet"):
        getattr(table, f"to_{kind}")(source)
    elif kind != "table":
        table.to_csv(source, index=False)

    # Neuropils are summed, and the connection of 1 with itself is left out
    def read(**kwargs):
        return sorted(cc.read_edges(source, **kwargs).itertuples(index=False, name=None))

    assert read() == [(1, 2, 7), (2, 3, 6), (9, 8, 7)]
    assert read(ids=[2]) == [(1, 2, 7), (2, 3, 6)]
    assert read(ids=[2], rois="B") == [(1, 2, 4)]
    assert read(ids=[1], by_roi=True) == [(1, 2, 3, "A"), (1, 2, 4, "B")]


def test_estimated_weights_keep_their_decimals():
    edges = cc.read_edges(EDGES.assign(weight=EDGES.weight + 0.4))
    assert sorted(edges.weight.round(1)) == [6.4, 7.4, 7.8]
    assert cc.read_edges(EDGES).weight.dtype == "int32"
    edges.loc[0, "weight"] = 1  # not read-only


def test_edges_that_cannot_be_read(tmp_path):
    with pytest.raises(TypeError, match="IDs with decimals in pre"):
        cc.read_edges(EDGES.assign(pre=[1, 1, 1, 2, None]))
    # Also if they are summed over neuropils, which would hide it
    for edges in (EDGES, EDGES.drop(columns="roi")):
        with pytest.raises(ValueError, match="connections without a weight"):
            cc.read_edges(edges.assign(weight=[1, None, 3, 3, 4]))
        with pytest.raises(ValueError, match="negative number"):
            cc.read_edges(edges.assign(weight=[5, -3, 3, 3, 4]))
    assert len(cc.read_edges(EDGES.assign(note=["x", 1, None, 2.5, []]))) == 3
    with pytest.raises(ValueError, match="no column for post and weight. It has: pre, to"):
        cc.read_edges(pd.DataFrame({"pre": [1], "to": [2]}))
    with pytest.raises(ValueError, match="does not say in which neuropil"):
        cc.read_edges(EDGES.drop(columns="roi"), rois="A")
    with pytest.raises(FileNotFoundError):
        cc.read_edges(tmp_path / "edges.feather")
    (tmp_path / "edges.xlsx").touch()
    with pytest.raises(ValueError, match="Cannot read edges.xlsx"):
        cc.read_edges(tmp_path / "edges.xlsx")


# ----------------------------------------------------------------------- neurons


class FakeDataset:
    """A dataset of connecto, as far as cocoa uses it."""

    name = "hemibrain"

    def __init__(self):
        self.asked = []
        self.annotations = self.connectivity = self

    def ids(self, x):
        return np.array([1, 2])

    def get(self, *, fields=None, verbose):
        self.asked.append(fields)
        return pd.DataFrame({"id": [1, 2, 3], "type": ["T1", "T2", "T3"], "name": "N"})

    def edges(self, ids, **kwargs):
        self.asked.append(kwargs)
        return EDGES[EDGES.pre != EDGES.post].drop(columns="roi")


def test_neurons_from_connecto():
    ds = FakeDataset()
    n = cc.Neurons(ds, "/T.*", rois="A")
    assert n.dataset == n.name == "hemibrain" and n.ids.tolist() == [1, 2] and not ds.asked
    assert len(n.edges) and ds.asked == [{"via": "server", "rois": "A", "by_roi": False}]
    assert n.labels.label.unique().tolist() == ["T1", "T2", "T3"]
    # Not the one that connecto fills up from other columns
    assert ds.asked[1] == {"type": ("type",)}

    assert len(cc.Neurons(ds, [1], edges="file").edges) and ds.asked[-1]["via"] == "file"


@pytest.mark.parametrize("columns, fields", [
    (cc.Recipe({"type": "x", "name": "y"}), {"type": ("type",)}),
    (cc.Recipe({"name": "y", "type": "x"}), {"type": ("type",)}),
    (["name", "type"], None),
])
def test_where_types_come_from(columns, fields):
    """Recipes need the original column, and users expect what connecto shows them."""
    ds = FakeDataset()
    n = cc.Neurons(ds, [1], labels=columns)
    assert set(n.labels.label) == {"T1", "T2", "T3", "N"} and ds.asked == [fields]
    assert len(n.annotations) and ds.asked[-1] is None  # these are always as in connecto


@pytest.mark.parametrize("partners, warned", [("all", 1), ("traced neurons", 0)])
def test_neurons_that_are_not_in_the_file(partners, warned, recwarn):
    """connecto warns if a file leaves some out on purpose, but not otherwise."""
    ds = FakeDataset()
    edges = EDGES.copy()
    edges.attrs["connecto"] = {"partners": partners}
    ds.edges = lambda ids, **kwargs: edges
    assert len(cc.Neurons(ds, [1, 77], edges="file").edges) == len(EDGES)
    assert len(recwarn) == warned


@pytest.mark.parametrize("given", [
    {1: "T1", 2: "T2"},
    pd.Series({1: "T1", 2: "T2"}),
    pd.DataFrame({"id": [1, 2, 3], "label": ["T1", "T2", None]}),
    {1: " T1", 2: "T2 ", 3: "", 4: " "},
    pd.DataFrame({"dataset": ["me", "me", "you"], "id": [1, 2, 3], "label": ["T1", "T2", "T3"]}),
])
def test_labels_of_your_own(given):
    n = cc.Neurons("me", [1, 2], edges=EDGES, labels=given)
    assert list(zip(n.labels.id, n.labels.label)) == [(1, "T1"), (2, "T2")]
    assert set(n.labels.dataset) == {"me"}


def test_columns_as_labels():
    ann = pd.DataFrame({"id": [1, 2], "fine": ["a1", None], "coarse": ["a", "b"]})
    n = cc.Neurons("me", edges=EDGES, annotations=ann, labels=["fine", "coarse"])
    assert n.labels.label.tolist() == ["a1", "a", "b"] and n.ids.tolist() == [1, 2]


@pytest.mark.parametrize("args, kwargs, attribute, error", [
    ((), {}, "labels", "does not know which annotations of me are labels"),
    ((), {"labels": "typo"}, "labels", "annotations of me have no typo. There are: id, type"),
    ((), {"labels": ["type", "typo"]}, "labels", "annotations of me have no typo"),
    ((), {"labels": {1: "T"}}, "edges", "Pass `edges=`"),
    (([5, 6],), {"edges": EDGES}, "edges", "None of the 2 neurons in 'me' have connections"),
])
def test_what_is_missing_is_explained(args, kwargs, attribute, error):
    ann = pd.DataFrame({"id": [1, 2], "type": ["T1", "T2"]})
    n = cc.Neurons("me", *args, annotations=ann, **kwargs)
    with pytest.raises(ValueError, match=error):
        getattr(n, attribute)


def test_annotations_without_some_of_the_labels():
    ann = pd.DataFrame({"id": [1], "type": ["LC4"]})
    with pytest.warns(UserWarning, match="malecns have no flywireType, hemibrainType, mancType"):
        assert cc.Neurons("malecns", [1], annotations=ann).labels.label.tolist() == ["LC4"]


def test_annotations_of_your_own():
    """All neurons are then those in the table, not all that connecto has."""
    ann = pd.DataFrame({"id": [7, 8], "type": ["T1", "T2"], "morphology_type": ["T1", "T2"]})
    n = cc.Neurons(FakeDataset(), annotations=ann)
    assert n.ids.tolist() == [7, 8] and n.labels.id.unique().tolist() == [7, 8]
    assert cc.Neurons(FakeDataset(), "/T.*", annotations=ann).ids.tolist() == [1, 2]


def test_ids_must_be_exact():
    with pytest.raises(TypeError, match="IDs in the labels of me must be whole numbers"):
        cc.Neurons("me", [1], labels={720575940604407468.0: "T"}).labels  # noqa: B018
    with pytest.raises(TypeError, match="whole numbers"):
        cc.Neurons("me", [720575940604407468.0], edges=EDGES)
    assert cc.Neurons("me", [2, 1, 2], edges=EDGES).ids.tolist() == [2, 1]
    for ids in ({1, 2}, {1: "T", 2: "T"}.keys(), pd.array([1, None, 2], dtype="Int64"), range(1, 3)):
        assert cc.Neurons("me", ids, edges=EDGES).ids.tolist() == [1, 2]
        assert len(cc.read_edges(EDGES, ids)) == 2
    with pytest.raises(TypeError, match="whole numbers"):
        cc.read_edges(EDGES, [1.0])


def test_ids_of_annotations_must_be_exact():
    """Decimals gave labels to the wrong neurons."""
    big = 720575940604407468
    with pytest.raises(TypeError, match="IDs in the annotations of me"):
        cc.Neurons("me", [1], annotations=pd.DataFrame({"id": [big, None], "type": ["A", "B"]}))
    ann = pd.DataFrame({"id": pd.array([big, None], dtype="Int64"), "type": ["A", "B"]})
    n = cc.Neurons("me", annotations=ann, labels="type")
    assert n.ids.tolist() == n.labels.id.tolist() == [big]


# ------------------------------------------------------------------------- align


def table(project):
    f = project.features["connectivity"]
    index = [f"{g}:{i}" for g, i in zip(project.neurons.group, project.neurons.id)]
    names = f.columns.direction.str.removesuffix("stream") + " " + f.columns.label
    return pd.DataFrame(f.X.toarray().astype(int), index=index, columns=names)


def test_features_are_sums_over_partners():
    # The same IDs in both datasets are different neurons
    p = cc.align(made_up("x"), made_up("y"), verbose=False)
    want = {"down B": [5, 0], "down P": [3, 0], "down Q": [0, 3], "up A": [0, 5], "up Q": [4, 0]}
    want = pd.DataFrame({k: v * 2 for k, v in want.items()}, index=["x:1", "x:2", "y:1", "y:2"])
    pd.testing.assert_frame_equal(table(p), want)
    assert p.neurons.cn_frac.tolist() == [1] * 4
    assert p.neurons.shared_label.tolist() == ["A", "B"] * 2


def test_connections_to_labels_that_are_not_shared_count_as_missing():
    x = made_up("x")
    y = made_up("y", labels={1: "A", 2: "B", 3: "P", 4: "P", 5: "other"})
    p = cc.align(x, y, verbose=False)
    assert "down Q" not in table(p)
    np.testing.assert_allclose(p.neurons.cn_frac, [8 / 12, 5 / 8] * 2)


def test_split_by_side(capsys):
    p = cc.align(made_up("x"), made_up("y"), split_by="side")
    assert p.neurons.group.tolist() == ["x_left", "x_right", "y_left", "y_right"]
    assert "x_left (1), x_right (1)" in capsys.readouterr().out

    both = made_up("x", [1, 3])
    with pytest.warns(UserWarning, match="Leaving out 1 of 2 neurons in 'x' without a side"):
        assert cc.align(both, split_by="side", verbose=False).neurons.id.tolist() == [1]
    with pytest.raises(ValueError, match="no column 'colour'"):
        cc.align(both, split_by="colour")


def test_one_dataset_in_two_parts():
    x = made_up("x")
    p = cc.align(*(made_up("x", [i], name=f"part {i}") for i in (1, 2)), verbose=False)
    assert p.neurons.group.tolist() == ["part 1", "part 2"]
    assert (table(p).to_numpy() == table(cc.align(x, verbose=False)).to_numpy()).all()
    with pytest.raises(ValueError, match="in several of the sets"):
        cc.align(x, x)


def test_labels_of_all_parts_are_used():
    """Whichever was passed last used to win."""
    left = made_up("x", [1], labels={3: "P"}, name="left")
    right = made_up("x", [2], labels={5: "Q"}, name="right")
    none = made_up("x", [2], labels={}, name="none")
    assert cc.align(left, none, verbose=False).mapping.id.tolist() == [3]
    for order in ((left, right), (right, left)):
        p = cc.align(*order, verbose=False)
        assert dict(zip(p.mapping.id, p.mapping.label)) == {3: "P", 5: "Q"}


def test_large_tables_are_counted_in_slices(monkeypatch):
    from cocoa import edges, neurons
    from cocoa.edges import slices

    whole = cc.align(made_up("x"), verbose=False)
    assert [len(part) for part in slices(EDGES, 2)] == [2, 2, 1]
    for module in (edges, neurons):
        monkeypatch.setattr(module, "slices", lambda table: slices(table, 2))
    parts = cc.align(made_up("x"), verbose=False)
    pd.testing.assert_frame_equal(table(whole), table(parts))
    pd.testing.assert_frame_equal(whole.neurons, parts.neurons)


def test_a_mapping_of_your_own():
    mapping = pd.DataFrame({"dataset": ["x"] * 2 + ["y"] * 2, "id": [3, 4, 3, 4], "label": "partner"})
    p = cc.align(made_up("x"), made_up("y"), mapper=mapping, verbose=False)
    assert table(p).to_dict("list") == {"down partner": [3, 0, 3, 0]}


def test_a_mapping_is_enough():
    """There is no need for labels of the neurons themselves then."""
    x = cc.Neurons("x", [1, 2], edges=made_up("x").edges)
    mapping = pd.DataFrame({"dataset": "x", "id": [3, 4], "label": "P"})
    p = cc.align(x, mapper=mapping, verbose=False)
    assert table(p).to_dict("list") == {"down P": [3, 0]} and p.neurons.label.isna().all()

    ann = pd.DataFrame({"id": [1, 2], "side": ["left", "right"]})
    known = cc.Neurons("malecns", [1, 2], edges=made_up("x").edges, annotations=ann)
    p = cc.align(known, split_by="side", mapper=mapping.assign(dataset="malecns"), verbose=False)
    assert p.neurons.group.tolist() == ["malecns_left", "malecns_right"]


def test_a_dataset_without_labels():
    """Its neurons cannot match. Those of the others used to be compared among themselves."""
    with pytest.raises(ValueError, match="There are no labels for y"):
        cc.align(made_up("x"), made_up("y", labels={}))
    y = made_up("y", labels={1: "KC"})
    with pytest.raises(ValueError, match="No label is shared"):
        cc.align(made_up("x"), y, mapper=GraphMapper(exclude="KC"))


def test_mistakes_when_aligning():
    with pytest.raises(ValueError, match="nothing to compare"):
        cc.align()
    with pytest.raises(TypeError, match="got str"):
        cc.align("hemibrain")
    with pytest.raises(ValueError, match="No label is shared by x and y"):
        cc.align(made_up("x"), made_up("y", labels={1: "Z"}))


def test_neurons_without_connections():
    alone = made_up("x", [1, 6])
    with pytest.warns(UserWarning, match="1 of 2 neurons in 'x' have no connections"):
        p = cc.align(alone, verbose=False)
    assert p.neurons.cn_frac.isna().tolist() == [False, True]
    assert p.features["connectivity"].X.shape[0] == 2


@pytest.mark.network
def test_live():
    hb = cc.Neurons(co.Hemibrain(), "/FC1.*")
    mcns = cc.Neurons(co.MaleCNS(), "/FC1.*")
    p = cc.align(hb, mcns, split_by="side")
    assert len(p.neurons.group.unique()) == 4
    assert p.neurons.cn_frac.min() > 0.5
    assert (p.neurons.shared_label.str.startswith("FC1")).all()


# --------------------------------------------------------- recipes of the datasets


def sources(ann, dataset):
    """`{source: labels}` for a table of annotations."""
    found = cc.make_labels(pd.DataFrame(ann), cc.RECIPES[dataset], dataset)
    return found.groupby("source", sort=False).label.apply(list).to_dict()


@pytest.mark.parametrize("own, other", [("cell_type", "hemibrain_type"), ("type", "hemibrainType")])
def test_flywire_from_github_and_neuprint(own, other):
    ann = {"id": [1, 2, 3], own: ["PS008", "mAL", None], other: ["PS008,PS009", None, "PS009"]}
    assert sources(ann, "flywire") == {"cell_type": ["PS008"], "hemibrain_type": ["PS008,PS009", "PS009"]}
    assert cc.RECIPES["flywire-production"] is cc.RECIPES["flywire"]


def test_the_first_name_of_a_column_wins():
    """GitHub's `type` is what connecto made of several columns."""
    ann = {"id": [1, 2], "type": ["A", "B"], "cell_type": ["A", None]}
    assert sources(ann, "flywire") == {"cell_type": ["A"]}


def test_columns_that_only_members_have_are_not_missed():
    ann = pd.DataFrame({"id": [1], "cell_type": "A", "hemibrain_type": "A"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(cc.Neurons("flywire", annotations=ann).labels) == 2
    with pytest.warns(UserWarning, match="flywire have no hemibrain_type, so fewer labels will match"):
        assert len(cc.Neurons("flywire", annotations=ann.drop(columns="hemibrain_type")).labels) == 1


def test_banc_without_guesses_and_leftovers():
    ann = {
        "id": [1, 2, 3], "cell_type": ["DNp01", "sensory_fragment", "KC"],
        "manc_121_cell_type": ["DNp01", "SNxxxx", None],
    }
    assert sources(ann, "banc") == {"cell_type": ["DNp01"], "manc_121_cell_type": ["DNp01"]}
    ann = {"id": [1, 2], "cell_type": ["DNp01", None], "fafb_cell_type": ["DNp01", "auto:DNp01"]}
    assert sources(ann, "banc") == {"cell_type": ["DNp01"], "fafb_783_cell_type": ["DNp01"]}


def test_manc_with_groups():
    ann = {"id": [10, 11, 12], "type": ["DNp01", "TBD", "TBD"], "group": [10, 11, 11]}
    assert sources(ann, "manc") == {"type": ["DNp01"], "unnamed group": ["manc_group_11"] * 2}


def test_groups_of_aedes_have_ids_of_their_own():
    """As text, and the neuron that gives a group its name is not always marked."""
    ann = {"id": [901, 902, 903], "serial_id": ["7", "8", "9"], "type": None, "group": [None, "7", "9"]}
    assert sources(ann, "aedes") == {"unnamed group": ["aedes_group_7"] * 2}
    del ann["serial_id"]
    ann["type"] = ["KC1", None, None]
    assert sources(ann, "aedes") == {"type": ["KC1"]}


@pytest.mark.network
@pytest.mark.parametrize("dataset, source", [
    *((name, "auto") for name in ("hemibrain", "malecns", "manc", "banc")),
    ("flywire", "neuprint"), ("flywire", "public"),
])
def test_recipes_fit_the_servers(dataset, source):
    ds = co.get_dataset(dataset, annotations=source)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*so fewer labels will match")
        found = cc.Neurons(ds, ds.spec.example_ids).labels
    assert set(cc.RECIPES[ds.name]._vocabularies) - cc.RECIPES[ds.name].optional <= set(found.source)
    assert found[found.own].id.nunique() > 20_000
