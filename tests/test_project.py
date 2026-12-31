"""Projects: neighbours, embeddings, dendrograms, clusters, and saving them."""

import io
import json
import shutil
import urllib.error
import urllib.request

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.cluster.hierarchy as sch

from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist, squareform

import cocoa as cc

from cocoa import viewer
from cocoa.clusters import EqualBalance, ProportionalBalance, cut, cut_balanced, mark_unlinked
from cocoa.project import Project
from helpers import made_up
from reference_data import MAX_DIST, read

N = 20  # neurons of each type per group


def project(types=("A", "B", "C"), groups=("x", "y"), n=N, seed=0, **kwargs):
    """Neurons of clearly different types, which are the same in all groups."""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame(
        [(g, t) for g in groups for t in types for _ in range(n)], columns=["dataset", "label"]
    )
    table["id"] = np.arange(len(table)) + 100
    table["group"] = table.dataset
    center = {t: rng.poisson(3, 40) * (rng.random(40) < 0.4) for t in types}
    X = np.array([rng.poisson(center[t] * 5) for t in table.label])
    p = Project(table, verbose=False, **kwargs)
    columns = pd.DataFrame({"direction": "upstream", "label": [f"T{i}" for i in range(40)]})
    return p.add("connectivity", features=X, columns=columns)


def same_clusters(a, b):
    pairs = pd.DataFrame({"a": np.asarray(a), "b": np.asarray(b)}).drop_duplicates()
    return pairs.a.is_unique and pairs.b.is_unique


# ------------------------------------------------------------------------- steps


def test_types_are_found():
    p = project()
    assert p.find_neighbors(k=5).embed().build_dendrogram().cluster() is p
    # Clusters are as small as possible, but never of several types
    assert p.table().groupby("cluster").label.nunique().max() == 1
    p.cluster(n=3, column="three")
    assert same_clusters(p.clusters["three"], p.neurons.label)
    xy = p.embeddings["connectivity"]
    center = np.array([xy[p.neurons.label == t].mean(axis=0) for t in "ABC"])
    assert (cdist(xy, center).argmin(axis=1) == p.neurons.label.map({"A": 0, "B": 1, "C": 2})).all()
    assert [h["step"] for h in p.history] == [
        "add", "find_neighbors", "embed", "build_dendrogram", "cluster", "cluster"
    ]


def test_missing_steps_are_made(capsys):
    p = project()
    p.verbose = True
    p.cluster()
    out = capsys.readouterr().out
    assert "Building the dendrogram" in out and "Finding neighbours" in out
    assert p.history[1] == {"step": "find_neighbors", "name": "connectivity", "k": 10, "per": "group", "metric": "cosine"}


def test_neighbours_in_every_group():
    p = project().find_neighbors(k=3)
    group = p.neurons.group.to_numpy()[p.neighbors["connectivity"].indices]
    assert ((group == "x").sum(axis=1) == 3).all() and ((group == "y").sum(axis=1) == 3).all()
    assert p.find_neighbors(k=3, per=None).neighbors["connectivity"].indices.shape == (120, 3)


def test_repeating_a_step_removes_what_was_made_from_it(capsys):
    """Clusters came from an old dendrogram, together with new neighbours."""
    p = project().embed().cluster().cluster(n=3, column="three")
    p.add("nblast", neighbors=shape(p)).cluster("nblast", height=0.5, column="shape")
    p.verbose = True
    p.build_dendrogram()
    assert list(p.clusters) == ["shape"] and p.embeddings
    p.cluster().find_neighbors(k=3)
    assert "embedding, dendrogram, clusters 'cluster'" in capsys.readouterr().out
    assert not p.embeddings and list(p.clusters) == ["shape"]
    assert list(p.dendrograms) == ["nblast"]


def test_unrelated_neurons_are_not_neighbours():
    p = project()
    p.add("two", features=[[1, 0]] * 60 + [[0, 1]] * 60)
    p.find_neighbors("two", k=5)
    indices = p.neighbors["two"].indices
    # All neurons of group y have the other feature, so there are no neighbours in the other group
    assert (indices[:60] < 60).all() and (indices[60:][indices[60:] >= 0] >= 60).all()
    assert np.isinf(p.neighbors["two"].distances[indices < 0]).all()


def test_only_metrics_that_all_steps_can_use():
    p = project()
    with pytest.raises(ValueError, match="must be cosine or euclidean"):
        p.find_neighbors(metric="cityblock")
    p.find_neighbors(metric="euclidean").build_dendrogram()
    # All heights were 1, as larger distances count as unrelated
    with pytest.raises(ValueError, match="distances from 0 to 1"):
        p.build_dendrogram(method="average")
    p.add("nblast", neighbors=shape(p))
    with pytest.raises(ValueError, match="those of 'connectivity' do not. For features, use cosine"):
        p.combine(["connectivity", "nblast"])


def test_embeddings_that_can_be_compared():
    p = project().embed()
    p.add("other", features=p.features["connectivity"])
    p.embed("other", init="connectivity", epochs=1)
    a, b = p.embeddings["connectivity"], p.embeddings["other"]
    assert min(np.corrcoef(a[:, i], b[:, i])[0, 1] for i in (0, 1)) > 0.95
    with pytest.raises(ValueError, match="no embedding called 'nothing'"):
        p.embed("other", init="nothing")


def test_dendrogram_of_all_neighbours_is_that_of_scipy():
    p = project().find_neighbors(k=119, per=None)
    Z = p.build_dendrogram().dendrograms["connectivity"]
    # Ward's method on rows of length 1, where the squared distance is twice the cosine distance
    want = sch.linkage(squareform(np.sqrt(2 * p.distances()), checks=False), "ward")
    np.testing.assert_allclose(Z[:, 2], want[:, 2], rtol=1e-3, atol=1e-3)


def test_distances():
    p = project()
    X = p.features["connectivity"].X.toarray()
    for metric in ("cosine", "euclidean"):
        np.testing.assert_allclose(p.distances(metric=metric), cdist(X, X, metric), atol=1e-3)
    with pytest.raises(ValueError, match="between 120 neurons would take .* GB"):
        p.distances(limit=100)


def test_distances_are_as_before(reference):
    """The old code used Ward's method on all cosine distances."""
    Z = sch.linkage(squareform(reference.distances(), checks=False), "ward")
    # One neuron has another label now, see test_align.py
    np.testing.assert_allclose(Z[:, 2], read("expected_linkage").height, atol=2e-3)


# ---------------------------------------------------------------------- clusters


@pytest.mark.parametrize("rule", ["equal", "proportional"])
def test_clusters_are_as_before(rule):
    Z, groups = read("expected_linkage").to_numpy(), read("expected_neurons").dataset
    found = cut_balanced(Z, groups, rule, max_height=MAX_DIST)
    assert same_clusters(found, read("expected_clusters")[rule])
    # Numbered in the order of the dendrogram
    assert (np.diff(found[sch.leaves_list(Z)]) >= 0).all() and found.min() == 1


@pytest.mark.parametrize("balance, fine", [
    (EqualBalance(), [1, 0, 0, 1, 0]),
    (EqualBalance(require_all=False), [1, 0, 1, 1, 0]),
    (EqualBalance(max_diff=10), [1, 1, 0, 1, 0]),
    (ProportionalBalance(), [0, 1, 0, 1, 0]),
    # The chance that 12 neurons are all from group 1 is 0.8%
    (ProportionalBalance(require_all=False), [0, 1, 0, 1, 0]),
    (ProportionalBalance(require_all=False, min_chance=1e-3), [0, 1, 1, 1, 0]),
])
def test_balance_rules(balance, fine):
    """Group 1 has twice as many neurons as group 2."""
    counts = np.array([[8, 8], [16, 8], [12, 0], [2, 2], [5, 40]])
    found = balance(counts, np.array([2 / 3, 1 / 3]))
    assert found.tolist() == [bool(f) for f in fine]


def test_heights_limit_clusters():
    p = project().find_neighbors(k=60).build_dendrogram()  # so that all neurons are linked
    top = p.dendrograms["connectivity"][-1, 2]
    p.cluster(min_height=top, column="all").cluster(max_height=0, column="none")
    p.cluster(column="own", balance=lambda counts, shares: counts.sum(axis=1) >= 30)
    assert len(np.unique(p.clusters["all"])) == 1 and len(np.unique(p.clusters["none"])) > 100
    assert np.bincount(p.clusters["own"])[1:].min() >= 30
    p.cluster(height=top - 1e-6, column="cut")
    assert len(np.unique(p.clusters["cut"])) == 2


def test_neurons_without_links_are_never_together():
    """A few neurons that are like no others used to keep all types in one cluster."""
    p = project()
    odd = np.zeros((3, 40))
    X = np.vstack([p.features["connectivity"].X.toarray(), odd])
    table = pd.concat([p.neurons, p.neurons.iloc[:3].assign(id=[1, 2, 3], label="odd")], ignore_index=True)
    q = Project(table, verbose=False).add("connectivity", features=X).cluster()
    assert q.table().groupby("cluster").label.nunique().max() == 1
    # Also for those who cut it themselves
    Z = q.dendrograms["connectivity"]
    assert np.isinf(Z[:, 2]).sum() >= 3
    assert sch.fcluster(Z, 1e9, "distance").max() == 1 + np.isinf(Z[:, 2]).sum()


def test_neurons_without_links_are_apart_however_they_are_cut():
    """This was only so for balanced clusters."""
    Z = np.array([[0, 1, 0.1, 2], [2, 3, 0.2, 2], [4, 5, 0.9, 4]])
    assert cut(Z, height=1).tolist() == [1, 1, 1, 1]
    Z = mark_unlinked(Z, np.array([7, 7, 5, 5]))
    assert Z[:, 2].tolist() == [0.1, 0.2, np.inf]
    assert cut(Z, height=1).tolist() == cut(Z, height=np.inf).tolist() == [1, 1, 2, 2]
    assert cut(Z, n=2).tolist() == [1, 1, 2, 2]
    assert cut(Z, n=3).tolist() == [1, 1, 2, 3]
    assert cut_balanced(Z, list("xyxy"), min_height=np.inf).tolist() == [1, 1, 2, 2]
    with pytest.raises(ValueError, match="2 groups of neurons without any neighbours in common"):
        cut(Z, n=1)


def test_one_cluster_with_most_neurons_is_reported():
    p = project().find_neighbors(k=60)
    with pytest.warns(UserWarning, match="One cluster has 120 of the 120 neurons.*max_height"):
        p.cluster(balance=lambda counts, shares: counts.sum(axis=1) == 120)


def test_a_tiny_group_is_named_as_the_reason():
    """Such as midline neurons, of which there are too few for all clusters."""
    p = project(types=[f"T{i}" for i in range(8)])
    p.neurons.loc[[0], "group"] = "x_center"
    with pytest.warns(UserWarning, match="One cluster has") as found:
        p.cluster()
    text = str(found[0].message)
    assert "due to the group 'x_center', which has only 1 of the 320 neurons" in text
    query = text.split('p.subset("')[1].split('")')[0]
    q = p.subset(query)
    assert len(q) == len(p) - 1 and q.cluster().clusters["cluster"].max() > 5
    # But nobody should remove a whole dataset
    p = project(types=[f"T{i}" for i in range(8)])
    p = p.subset((p.neurons.dataset == "x") | (p.neurons.index == len(p) - 1))
    with pytest.warns(UserWarning, match="One cluster has") as found:
        p.cluster()
    assert "p.subset" not in str(found[0].message)


@pytest.mark.parametrize("settings, error", [
    ({"balance": "fair"}, "must be one of equal, proportional"),
    ({"by": "side"}, "no column 'side'"),
    ({"n": 3, "height": 1}, "Set either `n` or `height`"),
    ({"n": 3, "max_height": 1}, "balanced clusters only"),
    ({"column": "label"}, "has a column 'label' already"),
    ({"name": "shape"}, "no dendrogram called 'shape'"),
])
def test_wrong_settings_for_clusters(settings, error):
    with pytest.raises(ValueError, match=error):
        project().cluster(**settings)


def test_one_group_has_nothing_to_balance():
    p = project(groups=["x"])
    with pytest.raises(ValueError, match="same group, so there is nothing to balance.*n=.*height="):
        p.cluster()
    assert same_clusters(p.cluster(n=3).clusters["cluster"], p.neurons.label)


# ------------------------------------------------------------------- own results


def shape(p, k=5):
    """Neighbours as from NBLAST: some neurons of the same type."""
    D = (p.neurons.label.to_numpy()[:, None] != p.neurons.label.to_numpy()) * 0.9 + 0.05
    np.fill_diagonal(D, np.inf)
    indices = np.argsort(D, axis=1, kind="stable")[:, :k]
    return indices, np.take_along_axis(D, indices, axis=1)


def test_neighbours_of_your_own():
    p = project()
    indices, distances = shape(p, k=39)
    p.add("nblast", neighbors=(indices, distances)).embed("nblast")
    p.cluster("nblast", height=0.5)
    assert p.history[-2]["method"] == "average"
    assert same_clusters(p.clusters["cluster"], p.neurons.label)
    with pytest.raises(ValueError, match="needs features"):
        p.build_dendrogram("nblast", method="ward")
    wide = {f"nn_idx_{i + 1}": indices[:, i] for i in range(39)}
    wide |= {f"nn_dist_{i + 1}": distances[:, i] for i in range(39)}
    p.add("table", neighbors=pd.DataFrame(wide))
    assert (p.neighbors["table"].indices == p.neighbors["nblast"].indices).all()


@pytest.mark.parametrize("change, error", [
    (lambda i, d: (i + 100, d), "by their row in the project, from 0 to 119"),
    (lambda i, d: (i[:5], d[:5]), "one row for each of the 120"),
    (lambda i, d: (i, d - 1), "Turn similarities into distances"),
    (lambda i, d: (i.astype(float), d), "by their row"),
])
def test_wrong_neighbours(change, error):
    p = project()
    with pytest.raises(ValueError, match=error):
        p.add("nblast", neighbors=change(*shape(p)))


def test_features_of_your_own():
    p = project()
    table = pd.DataFrame({"a": np.arange(120.0), "b": 1}, index=p.neurons.id)
    p.add("size", features=table)
    assert p.features["size"].columns.label.tolist() == ["a", "b"]
    # In another order, and with others
    mixed = pd.concat([table, pd.DataFrame({"a": [7], "b": [7]}, index=[5])]).sample(frac=1, random_state=1)
    p.add("mixed", features=mixed, ids=mixed.index)
    assert (p.features["mixed"].X != p.features["size"].X).nnz == 0
    for features, ids, error in [
        (table.iloc[:5], None, "120 neurons, but 5 rows"),
        (table.iloc[:5], table.index[:5], "115 of the project's neurons are not among"),
        (table.assign(a=np.nan), None, "missing or infinite"),
    ]:
        with pytest.raises(ValueError, match=error):
            p.add("wrong", features=features, ids=ids)


def test_combining_with_neurons_that_have_no_neighbours():
    p = project()
    none = np.full((120, 2), -1), np.zeros((120, 2))
    p.add("none", neighbors=none).add("nblast", neighbors=shape(p)).combine(["none", "nblast"])
    assert (p.neighbors["combined"].indices >= 0).sum() == (p.neighbors["nblast"].indices >= 0).sum()


def test_replacing_features_removes_what_was_made_from_them():
    p = project().embed().build_dendrogram()
    p.add("connectivity", features=np.ones((120, 1)))
    assert not (p.neighbors or p.embeddings or p.dendrograms)


def test_replacing_features_removes_combinations_with_them(capsys):
    """These have another name, so they were kept."""
    p = project().add("one", features=np.eye(120)[:, :3] + 1)
    p.add("nblast", neighbors=shape(p))
    p.combine(["connectivity", "one"], name="both").cluster("both", n=3)
    p.combine(["both", "nblast"], name="all").cluster("all", n=6, column="six")
    p.verbose = True
    p.find_neighbors("one", k=3)  # does not matter, as features were combined
    assert not capsys.readouterr().out and {"both", "all"} <= set(p.dendrograms)
    p.find_neighbors("both", k=3)
    assert "all" not in p.neighbors and "both" in p.features and list(p.clusters) == []
    p.combine(["both", "nblast"], name="all").add("one", features=np.ones((120, 1)))
    assert "features 'both'" in (said := capsys.readouterr().out) and "neighbors 'all'" in said
    assert list(p.features) == ["connectivity", "one"] and list(p.neighbors) == ["nblast"]
    # A name can be used again for something that was made from it
    p.combine(["connectivity", "one"], name="one").embed("one")
    assert "one" in p.features and "one" in p.embeddings


def test_neighbours_that_do_not_say_their_distances():
    """As in projects made by bigclust."""
    p = project().find_neighbors()
    want = p.build_dendrogram().dendrograms["connectivity"]
    p.neighbors["connectivity"] = p.neighbors["connectivity"]._replace(metric="unknown")
    assert (p.build_dendrogram().dendrograms["connectivity"] == want).all()
    indices, distances = shape(p)
    with pytest.raises(ValueError, match="needs distances from 0 to 1"):
        p.add("far", neighbors=(indices, distances * 99)).build_dendrogram("far")


def test_combining_features():
    p = project()
    p.add("one", features=np.eye(120)[:, :3] + 1)
    p.combine(["connectivity", "one"], weights=[3, 1])
    want = 0.75 * p.distances() + 0.25 * p.distances("one")
    np.testing.assert_allclose(p.distances("combined"), want, atol=1e-5)
    assert set(p.features["combined"].columns.kind) == {"connectivity", "one"}


def test_combining_with_neighbours():
    p = project().find_neighbors(k=3)
    indices, distances = shape(p)
    p.add("nblast", neighbors=(indices, distances)).combine(["connectivity", "nblast"], name="both")
    both = p.neighbors["both"]
    D = p.distances()
    N = np.ones_like(D)
    np.put_along_axis(N, indices, distances, axis=1)
    listed = both.indices >= 0
    row = np.nonzero(listed)[0]
    # Exact for connectivity, and 1 where NBLAST has nothing
    np.testing.assert_allclose(both.distances[listed], ((D + N) / 2)[row, both.indices[listed]], atol=1e-5)
    finite = np.where(np.isinf(both.distances), 9, both.distances)
    assert (np.diff(finite, axis=1) >= 0).all()
    assert p.embed("both").cluster("both", height=0.6).history[-1]["name"] == "both"
    with pytest.raises(ValueError, match="at least two different"):
        p.combine(["nblast", "nblast"])


def test_two_hops():
    edges = pd.DataFrame({"pre": [1, 1, 2, 3], "post": [2, 3, 4, 4], "weight": [2, 3, 5, 7]})
    f = cc.two_hop(cc.Neurons("x", [1, 2, 3, 4], edges=edges))
    X = pd.DataFrame(f.X.toarray(), index=[1, 2, 3, 4], columns=f.columns.direction + " " + f.columns.label)
    assert X.loc[1].to_dict() == {"downstream 4": 31, "upstream 1": 0}
    assert X.loc[4].to_dict() == {"downstream 4": 0, "upstream 1": 31}
    # Neuron 9 has no connections, and must not count as a stop
    with pytest.warns(UserWarning, match="no connections"):
        more = cc.two_hop(cc.Neurons("x", [1, 2, 3, 4, 9], edges=edges))
    assert more.X.toarray().tolist() == [*f.X.toarray().tolist(), [0, 0]]


def test_subset():
    p = project().cluster(n=3)
    q = p.subset("dataset == 'x' and label != 'A'")
    assert len(q) == 40 and q.features["connectivity"].X.shape[0] == 40 and not q.clusters
    cluster = p.clusters["cluster"][0]
    assert len(p.subset(f"cluster == {cluster}")) == 40
    assert p.subset([100, 101]).neurons.id.tolist() == [100, 101]
    assert len(p.subset(p.neurons.label == "B")) == 40
    assert len(p) == 120
    with pytest.raises(ValueError, match="None of the neurons match"):
        p.subset([5])


def test_a_subset_keeps_neighbours_of_your_own():
    """They cannot be made again."""
    p = project().find_neighbors()
    p.add("nblast", neighbors=shape(p, k=10))
    keep = np.arange(0, 120, 2)
    q = p.subset(p.neurons.id.to_numpy()[keep])
    assert list(q.neighbors) == ["nblast"]
    old, new = p.neighbors["nblast"], q.neighbors["nblast"]
    for row in range(60):
        want = {int(i): d for i, d in zip(old.indices[keep[row]], old.distances[keep[row]]) if i % 2 == 0}
        found = {int(keep[i]): d for i, d in zip(new.indices[row], new.distances[row]) if i >= 0}
        assert found == want
    assert (np.diff(new.indices >= 0, axis=1).astype(int) >= 0).all() and q.embed("nblast")


# ------------------------------------------------------------- saving and showing


@pytest.fixture
def full():
    p = project(info={"neuroglancer": {"source": {"x": "precomputed://gs://x"}}})
    p.add("nblast", neighbors=shape(p)).embed("nblast").embed().cluster()
    p.mapping = pd.DataFrame({"dataset": ["x"], "id": [7], "label": ["T1"]})
    return p


def same_project(p, q):
    pd.testing.assert_frame_equal(p.table(), q.table())
    pd.testing.assert_frame_equal(p.mapping, q.mapping)
    assert p.history == q.history
    for kind in ("features", "neighbors", "embeddings", "dendrograms", "clusters"):
        assert getattr(p, kind).keys() == getattr(q, kind).keys(), kind
    for name, f in p.features.items():
        assert (f.X != q.features[name].X).nnz == 0
        pd.testing.assert_frame_equal(f.columns, q.features[name].columns)
    for kind in ("embeddings", "dendrograms"):
        for name, x in getattr(p, kind).items():
            np.testing.assert_array_equal(x, getattr(q, kind)[name])
    for name, nb in p.neighbors.items():
        np.testing.assert_array_equal(nb.indices, q.neighbors[name].indices)
        np.testing.assert_array_equal(nb.distances, q.neighbors[name].distances)
        assert nb.metric == q.neighbors[name].metric


def test_saving_and_opening(full, tmp_path):
    full.save(tmp_path / "p")
    same_project(full, cc.open(tmp_path / "p"))


@pytest.mark.parametrize("values", ["large", "decimals", "negative"])
def test_features_are_saved_in_parts(values, tmp_path, monkeypatch):
    monkeypatch.setattr("cocoa.storage.PART", 3000)
    p = project()
    X = p.features["connectivity"].X.toarray()
    X[5, 5], X[6, 6] = {"large": (300, 70_000), "decimals": (0.5, 0.25), "negative": (-1, -2)}[values]
    p.add("connectivity", features=X, columns=p.features["connectivity"].columns).embed()
    p.save(tmp_path / "p")
    q = cc.open(tmp_path / "p")
    np.testing.assert_array_equal(q.features["connectivity"].X.toarray(), X.astype("float32"))
    table = pd.read_parquet(tmp_path / "p" / "features_0.parquet")
    assert table.index.tolist() == p.neurons.id.tolist() and table.columns.nlevels == 2


def test_columns_of_features_come_back_as_they_were(tmp_path):
    """They were called direction and label, whatever they had been."""
    p = project()
    columns = pd.DataFrame({"roi": ["A", None], "layer": [1, 2], "text": ["(1, 2)", "(3, 4)"]})
    p.add("own", features=np.ones((120, 2)), columns=columns).embed()
    p.save(tmp_path / "p")
    pd.testing.assert_frame_equal(cc.open(tmp_path / "p").features["own"].columns, columns)
    # A copy made by bigclust still has their names
    (tmp_path / "p" / "features_1_columns.parquet").unlink()
    assert cc.open(tmp_path / "p").features["own"].columns.columns.tolist() == ["roi", "layer", "text"]


def test_settings_of_bigclust_are_kept(full, tmp_path):
    """Opening and saving a project lost all of them but the source of meshes."""
    (tmp_path / "brain.ply").write_text("brain")
    full.info |= {"description": "Mine", "meta": {"sources": {"x": {"backend": "Clio"}}, "color": "red"}}
    full.save(tmp_path / "p", neuropil=tmp_path / "brain.ply", name="First")
    cc.open(tmp_path / "p").save(tmp_path / "q")
    first, second = (json.loads((tmp_path / f / "info").read_text()) for f in "pq")
    for info in (first, second):
        assert info["name"] == "First" and info["description"] == "Mine"
        assert info["meta"]["sources"]["x"]["backend"] == "Clio" and info["meta"]["color"] == "red"
        assert info["neuroglancer"]["neuropil_mesh"] == "brain.ply"
        assert info["neuroglancer"]["source"] == {"x": "precomputed://gs://x"}
    assert (tmp_path / "q" / "brain.ply").read_text() == "brain"


def test_the_format_of_bigclust(full, tmp_path):
    full.save(tmp_path / "p", name="Mine", neuropil="https://x/brain.ply", meshes={"y": "precomputed://y"})
    info = json.loads((tmp_path / "p" / "info").read_text())
    assert info["name"] == "Mine" and info["meta"]["file"] == "meta.parquet"
    assert [e["name"] for e in info["embeddings"]] == ["nblast", "connectivity"]
    assert "features" not in info["embeddings"][0] and info["embeddings"][0]["distances"]["type"] == "knn"
    assert info["neuroglancer"]["source"] == {"x": "precomputed://gs://x", "y": "precomputed://y"}
    meta = pd.read_parquet(tmp_path / "p" / "meta.parquet")
    assert {"id", "label", "dataset", "cluster"} <= set(meta) and set(info["meta"]["color"]) == {"x", "y"}


def test_projects_are_not_overwritten_by_accident(full, tmp_path):
    full.save(tmp_path / "p")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        full.save(tmp_path / "p")
    (tmp_path / "p" / "thesis.txt").touch()
    full.clusters.clear()
    full.dendrograms.clear()
    full.save(tmp_path / "p", overwrite=True)
    # Files that are not needed any more are gone, but not those of the user
    assert (tmp_path / "p" / "thesis.txt").exists() and not (tmp_path / "p" / "dendrogram_0.parquet").exists()
    assert len(list(tmp_path.iterdir())) == 1  # nothing is left behind
    for folder, file in [("elsewhere", "a.ply"), ("elsewhere", "b.ply"), ("p", "mine.ply"), ("elsewhere", "a.ply")]:
        (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / folder / file).touch()
        full.save(tmp_path / "p", neuropil=tmp_path / folder / file, overwrite=True)
    assert {f.name for f in (tmp_path / "p").glob("*.ply")} == {"a.ply", "mine.ply"}
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "thesis.txt").touch()
    with pytest.raises(FileExistsError, match="has other files"):
        full.save(tmp_path / "notes", overwrite=True)


def test_an_interrupted_save_leaves_the_old_project(full, tmp_path, monkeypatch):
    """It left some files of the new one, which then belonged to other neurons."""
    full.save(tmp_path / "p")
    monkeypatch.setattr("cocoa.storage._write_features", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        full.subset(np.arange(120) < 30).embed().save(tmp_path / "p", overwrite=True)
    same_project(full, cc.open(tmp_path / "p"))


def test_part_of_a_project_can_be_saved(full, tmp_path):
    """There are meshes for a dataset without neurons."""
    full.subset("dataset == 'y'").embed().save(tmp_path / "y")
    assert len(cc.open(tmp_path / "y")) == 60
    with pytest.raises(ValueError, match="meshes for z, but only neurons of x, y"):
        full.save(tmp_path / "z", meshes={"z": "precomputed://z"})
    assert not (tmp_path / "z").exists()


def test_projects_changed_by_bigclust(full, tmp_path):
    """It adds columns, and does not copy files that it does not know."""
    full.save(tmp_path / "p")
    meta = pd.read_parquet(tmp_path / "p" / "meta.parquet")
    meta.assign(bigclust_cluster=1, note="hm").to_parquet(tmp_path / "p" / "meta.parquet")
    (tmp_path / "p" / "dendrogram_0.parquet").unlink()
    with pytest.warns(UserWarning, match="dendrogram_0.parquet is missing"):
        q = cc.open(tmp_path / "p")
    assert (q.clusters["bigclust_cluster"] == 1).all() and (q.neurons.note == "hm").all()
    assert not q.dendrograms and q.features


def test_projects_of_others(tmp_path):
    meta = pd.DataFrame({"id": [1, 2], "label": ["a", "b"], "dataset": "x", "u": [0.0, 1], "v": [2.0, 3]})
    meta.to_feather(tmp_path / "meta.feather")
    pd.DataFrame({"T1": [1, 0], "T2": [0, 2]}).to_csv(tmp_path / "f.csv", index=False)
    info = {"meta": {"file": "meta.feather"}, "embeddings": {"columns": ["u", "v"]}, "features": {"file": "f.csv"}}
    (tmp_path / "info").write_text(json.dumps(info))
    p = cc.open(tmp_path)
    assert p.embeddings["embedding 1"].tolist() == [[0, 2], [1, 3]]
    assert p.features["embedding 1"].X.toarray().tolist() == [[1, 0], [0, 2]]
    assert p.neurons.group.tolist() == ["x", "x"]
    with pytest.raises(FileNotFoundError, match="no file called `info`"):
        cc.open(tmp_path / "nothing")


@pytest.fixture
def address(full, tmp_path, monkeypatch):
    """The address of a shown project. The website is made up."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("bigclust")
    monkeypatch.setattr(viewer, "SITE", site.as_uri() + "/")
    full.save(tmp_path / "p")
    (tmp_path / "secret").write_text("secret")
    url = cc.show(tmp_path / "p", browser=False)
    assert "/#from=http://127.0.0.1:" in url and url.endswith("/project/")
    return url.split("/#")[0]


def get(url, **headers):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def test_showing(address, tmp_path):
    assert get(f"{address}/index.html") == (200, b"bigclust")
    whole = (tmp_path / "p" / "meta.parquet").read_bytes()
    file = f"{address}/project/meta.parquet"
    assert get(file) == (200, whole)
    # Browsers read large files in parts
    assert get(file, Range="bytes=4-9") == (206, whole[4:10])
    assert get(file, Range="bytes=-8") == (206, whole[-8:])
    assert get(file, Range=f"bytes={len(whole) - 2}-") == (206, whole[-2:])
    assert get(file, Range=f"bytes={len(whole)}-")[0] == 416
    assert get(f"{address}/project/nothing")[0] == 404


def test_showing_what_is_not_saved(full, address):
    """Always the project as it is, and not an older copy."""
    full.cluster(n=3, column="new")
    url = full.show(browser=False).split("/#")[0]
    status, meta = get(f"{url}/project/meta.parquet")
    assert status == 200 and "new" in pd.read_parquet(io.BytesIO(meta))
    with pytest.raises(FileNotFoundError, match="no project in"):
        cc.show("nowhere", browser=False)


def test_only_the_project_is_served(address):
    for path in ("project/../secret", "project/%2e%2e/secret", "project//etc/hosts", "../secret"):
        assert get(f"{address}/{path}")[0] == 404
    # Another website that points its name to this computer
    assert get(f"{address}/project/info", Host="evil.example")[0] == 403


# ------------------------------------------------------------------- from align


def test_annotations_come_along():
    ann = made_up("x").annotations.assign(superclass=["s", None, *"pppp"], hemibrain="H1", note="n")
    recipe = cc.Recipe({"type": "x", "hemibrain": "hemibrain"})
    x = made_up("x", annotations=ann, labels=recipe)
    p = cc.align(x, verbose=False)
    assert p.neurons.side.tolist() == ["left", "right"] and p.neurons.superclass.tolist()[0] == "s"
    assert p.neurons.label_hemibrain.tolist() == ["H1", "H1"] and "note" not in p.neurons
    assert p.history[0]["step"] == "align" and p.history[0]["mapper"]["strict"] is False
    json.dumps(p.history)


def test_the_whole_way(reference, tmp_path):
    p = reference.subset(np.ones(len(reference), bool))
    p.find_neighbors().embed().build_dendrogram().cluster()
    # Clusters hold neurons of one type, or of types that are hard to tell apart
    table = p.table()
    same = table.groupby("cluster").shared_label.agg(lambda x: x.value_counts().iloc[0]).sum()
    assert same / table.shared_label.notna().sum() > 0.8
    p.save(tmp_path / "p")
    same_project(p, cc.open(tmp_path / "p"))


def test_sparse_tables_stay_sparse():
    p = project()
    X = csr_matrix((120, 10))
    p.add("empty", features=X).add("frame", features=pd.DataFrame.sparse.from_spmatrix(X))
    assert p.features["frame"].X.nnz == 0
    with pytest.raises(ValueError, match="either `features` or `neighbors`"):
        p.add("both", features=X, neighbors=shape(p))


# ----------------------------------------------- found in review: own neighbours


def test_neurons_are_not_their_own_neighbours(tmp_path):
    """NBLAST lists them. Together with features, their distance was a little below 0."""
    p = project()
    D = cdist(p.features["connectivity"].X.toarray(), p.features["connectivity"].X.toarray(), "cosine")
    indices = np.argsort(D, axis=1, kind="stable")[:, :5].astype(np.uint32)
    p.add("nblast", neighbors=(indices, np.take_along_axis(D, indices.astype(int), axis=1).clip(0)))
    assert not (p.neighbors["nblast"].indices == np.arange(120)[:, None]).any()
    p.combine(["connectivity", "nblast"]).embed("combined").build_dendrogram("combined")
    p.save(tmp_path / "p")
    cc.open(tmp_path / "p")


def test_listed_but_unrelated_neurons_are_not_linked():
    p = project()
    p.add("nblast", neighbors=shape(p, k=119))
    indices, distances, _ = p.neighbors["nblast"]
    p.add("nblast", neighbors=(indices, np.where(distances > 0.9, 1, distances))).cluster("nblast", height=1)
    assert same_clusters(p.clusters["cluster"], p.neurons.label)


def test_features_with_negative_values_can_be_combined_with_neighbours():
    p = project().add("shape", features=np.random.default_rng(0).normal(size=(120, 4)))
    p.add("nblast", neighbors=shape(p)).combine(["shape", "nblast"], name="both").build_dendrogram("both")
    listed = p.neighbors["both"].distances[p.neighbors["both"].indices >= 0]
    assert 0 <= listed.min() and listed.max() < 1


# --------------------------------------------------- found in review: features


def test_other_kinds_of_sparse_tables():
    p = project()
    X, columns = p.features["connectivity"].X, p.features["connectivity"].columns
    p.add("other", features=cc.Features(X.tocsc().astype(float), columns))
    np.testing.assert_allclose(p.distances("other"), p.distances())


def test_missing_features_are_reported():
    p = project()
    size = np.ones((120, 1))
    size[:2] = 0
    with pytest.warns(UserWarning, match="2 neurons have no 'size' features"):
        p.add("size", features=size).combine(["connectivity", "size"])


def test_repeated_names_of_features(tmp_path):
    p = project().add("a", features=np.eye(120)[:, :3], columns=["x", "x", "y"])
    p.add("b", features=np.eye(120)[:, 3:5] + 1)
    with pytest.warns(UserWarning, match="no 'a' features"):
        p.combine(["a", "b"], name="ab")
    p.combine(["ab", "connectivity"], name="all").embed("all").save(tmp_path / "p")
    q = cc.open(tmp_path / "p")
    assert q.features["a"].columns.label.tolist() == ["x", "x", "y"]
    assert set(q.features["all"].columns.kind) == {"ab/a", "ab/b", "connectivity"}
    np.testing.assert_allclose(q.distances("all"), p.distances("all"), atol=1e-6)


# ---------------------------------------------------- found in review: results


def test_an_embedding_that_came_without_neighbours_is_kept():
    p = project().embed()
    p.neighbors.clear()
    p.cluster()
    assert p.embeddings and p.neighbors


def test_a_combination_combined_again_keeps_its_ingredients():
    p = project().add("a", features=np.eye(120) + 1).add("b", features=np.eye(120) + 1)
    p.combine(["connectivity", "a"]).combine(["combined", "b"])
    p.add("a", features=np.ones((120, 1)))
    assert "combined" not in p.features
    # Also if what was in between is gone
    p.combine(["connectivity", "a"], name="x").combine(["x", "b"], name="y")
    p.add("x", features=np.ones((120, 1))).combine(["connectivity", "b"], name="y")
    p.add("a", features=np.ones((120, 1)))
    assert {"x", "y"} <= set(p.features)


def test_a_subset_has_its_own_settings():
    p = project()
    p.info["neuroglancer"] = {"source": "x"}
    p.subset("label == 'A'").info["neuroglancer"]["source"] = "y"
    assert p.info["neuroglancer"]["source"] == "x"


def test_clusters_with_gaps_can_be_shown():
    p = project()
    p.clusters["mine"] = np.array(["a"] * 100 + [None] * 20, dtype=object)
    assert "mine (1)" in repr(p)


def test_annotations_are_not_needed_for_labels_of_your_own():
    """Without a login, they cannot be fetched."""
    class Offline:
        name = "x"
        spec = SimpleNamespace(segmentation_source=None)
        annotations = SimpleNamespace(get=lambda **_: (_ for _ in ()).throw(ConnectionError("no login")))

    edges = pd.DataFrame({"pre": [1, 2], "post": [3, 3], "weight": 5})
    a = cc.Neurons(Offline(), [1, 2], edges=edges, labels={1: "A", 2: "A", 3: "P"})
    b = made_up("y")
    with pytest.warns(UserWarning, match="no annotations for 'x', as this failed: no login"):
        p = cc.align(a, b, verbose=False)
    assert len(p) == 4 and p.neurons.label.tolist() == ["A", "A", "A", "B"]


# ----------------------------------------------------- found in review: saving


def test_a_failed_save_leaves_the_old_project(full, tmp_path):
    full.save(tmp_path / "p")
    full.info["mine"] = {np.int64(1): np.arange(2), (1, 2): np.float32(1)}
    full.cluster(n=5, column="five").cluster(height=np.inf, column="parts")
    full.save(tmp_path / "p", overwrite=True)

    def refuse(constant):
        raise AssertionError(constant)

    info = json.loads((tmp_path / "p" / "info").read_text(), parse_constant=refuse)
    assert info["mine"] == {"1": [0, 1], "(1, 2)": 1}
    full.info["mine"] = loop = {}
    loop["loop"] = loop
    with pytest.raises((RecursionError, ValueError)):
        full.save(tmp_path / "p", overwrite=True)
    assert len(cc.open(tmp_path / "p")) == 120


def test_files_of_the_user_are_not_replaced(full, tmp_path):
    full.save(tmp_path / "p")
    (tmp_path / "p" / "features_1.parquet").write_text("mine")
    full.add("size", features=np.ones((120, 1)))
    with pytest.raises(FileExistsError, match="features_1.parquet is not part of the project"):
        full.save(tmp_path / "p", overwrite=True)
    assert (tmp_path / "p" / "features_1.parquet").read_text() == "mine"
    assert len(cc.open(tmp_path / "p")) == 120


def test_files_for_the_viewer_come_along(full, tmp_path):
    for name in "xy":
        (tmp_path / name).mkdir()
        (tmp_path / name / "t.txt").write_text(name)
    full.info["neuroglancer"] = {
        "transforms": [{"file": str(tmp_path / name / "t.txt")} for name in "xy"],
        "source": {"x": "skeletons://swc/", "y": "precomputed://y"},
        "parts": {"index": "map/index.parquet", "files": "map/{shard}.parquet"},
    }
    full.save(tmp_path / "p")
    (tmp_path / "p" / "map").mkdir()
    (tmp_path / "p" / "swc").mkdir()
    (tmp_path / "p" / "map" / "index.parquet").touch()
    viewer = cc.open(tmp_path / "p").info["neuroglancer"]
    assert [open(t["file"]).read() for t in viewer["transforms"]] == ["x", "y"]
    assert viewer["source"] == {"x": f"skeletons://{tmp_path / 'p' / 'swc'}", "y": "precomputed://y"}
    assert viewer["parts"]["files"] == str(tmp_path / "p" / "map" / "{shard}.parquet")
    assert viewer["parts"]["index"] == str(tmp_path / "p" / "map" / "index.parquet")
    # In its own folder, the project can still be moved
    cc.open(tmp_path / "p").save(tmp_path / "p", overwrite=True)
    viewer = json.loads((tmp_path / "p" / "info").read_text())["neuroglancer"]
    assert viewer["source"]["x"] == "skeletons://swc"
    assert viewer["parts"] == {"index": "map/index.parquet", "files": "map/{shard}.parquet"}
    assert [t["file"] for t in viewer["transforms"]] == ["t.txt", "t_1.txt"]


@pytest.mark.parametrize("source", ["skeletons://https://x.org/swc/", "precomputed://gs://x", "column"])
def test_other_sources_of_shapes_stay(full, tmp_path, source):
    full.info["neuroglancer"]["source"] = source
    cc.open(full.save(tmp_path / "p") and tmp_path / "p").save(tmp_path / "q")
    assert json.loads((tmp_path / "q" / "info").read_text())["neuroglancer"]["source"] == source


def test_meshes_for_one_dataset_only(full, tmp_path):
    full.info["neuroglancer"]["source"] = "precomputed://all"
    full.save(tmp_path / "p", meshes={"y": "precomputed://y"})
    source = cc.open(tmp_path / "p").info["neuroglancer"]["source"]
    assert source == {"x": "precomputed://all", "y": "precomputed://y"}
    full.info["neuroglancer"]["source"] = "label"
    with pytest.raises(ValueError, match="given by the column 'label'"):
        full.save(tmp_path / "q", meshes={"y": "precomputed://y"})


def test_versions_of_the_meshes(full, tmp_path):
    full.neurons["old_id"] = full.neurons.id.astype(str)
    versions = {
        "v2": {"x": "precomputed://gs://x2", "y": "precomputed://y"},
        "v1": {"x": "precomputed://gs://x1"},
        "v0": {"x": "skeletons://swc"},
    }
    full.save(tmp_path / "p", meshes=versions, mesh_ids={"v1": "old_id"})
    (tmp_path / "p" / "swc").mkdir()
    viewer = json.loads((tmp_path / "p" / "info").read_text())["neuroglancer"]
    assert viewer["source"] == versions["v2"] and viewer["source_name"] == "v2"
    assert viewer["alternatives"] == [
        {"name": "v1", "source": versions["v1"], "id_column": "old_id"},
        {"name": "v0", "source": versions["v0"]},
    ]
    # They stay when the project is saved elsewhere, also with another source for the first version
    p = cc.open(tmp_path / "p")
    p.save(tmp_path / "q", meshes={"x": "precomputed://new"})
    viewer = json.loads((tmp_path / "q" / "info").read_text())["neuroglancer"]
    assert viewer["source"] == {"x": "precomputed://new", "y": "precomputed://y"}
    assert [v["name"] for v in viewer["alternatives"]] == ["v1", "v0"]
    assert viewer["alternatives"][1]["source"]["x"] == f"skeletons://{tmp_path / 'p' / 'swc'}"
    # New versions replace all
    p.save(tmp_path / "r", meshes={"b": {"x": "precomputed://b"}, "a": {"x": "precomputed://a"}})
    viewer = json.loads((tmp_path / "r" / "info").read_text())["neuroglancer"]
    assert viewer["source_name"] == "b" and [v["name"] for v in viewer["alternatives"]] == ["a"]


def test_one_source_for_a_version_of_the_meshes(full, tmp_path):
    """The format also allows one for all datasets, or the name of a column."""
    (tmp_path / "p").mkdir()
    alternatives = [{"name": n, "source": s} for n, s in {"a": "skeletons://swc", "b": "label"}.items()]
    full.info["neuroglancer"]["alternatives"] = alternatives
    full.save(tmp_path / "p")
    (tmp_path / "p" / "swc").mkdir()
    viewer = cc.open(tmp_path / "p").info["neuroglancer"]
    assert [v["source"] for v in viewer["alternatives"]] == [f"skeletons://{tmp_path / 'p' / 'swc'}", "label"]


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"meshes": {"v1": {"x": "a"}, "y": "b"}}, "both sources and versions"),
        ({"meshes": {"v2": {"x": "a"}, "v1": {"z": "b"}}}, "meshes for z, but only neurons of x, y"),
        ({"meshes": {"v2": {"x": "a"}, "v1": {"x": "b"}}, "mesh_ids": {"v1": "no"}}, "no column no"),
        ({"meshes": {"v2": {"x": "a"}, "v1": {"x": "b"}}, "mesh_ids": {"v2": "label"}}, "further versions"),
        ({"mesh_ids": {"v1": "label"}}, "further versions"),
    ],
)
def test_wrong_versions_of_the_meshes(full, tmp_path, settings, message):
    with pytest.raises(ValueError, match=message):
        full.save(tmp_path / "p", **settings)
    assert not (tmp_path / "p").exists()


def test_files_with_annotations_come_along(full, tmp_path):
    (tmp_path / "ann.csv").write_text("id")
    config = {"filepath": str(tmp_path / "ann.csv")}
    full.info["meta"] = {"sources": {"x": {"backend": "CSV", "config": config}, "y": {"backend": "Clio"}}}
    full.save(tmp_path / "p")
    cc.open(tmp_path / "p").save(tmp_path / "q")
    info = json.loads((tmp_path / "q" / "info").read_text())
    assert info["meta"]["sources"]["x"]["config"]["filepath"] == "ann.csv"
    assert (tmp_path / "q" / "ann.csv").read_text() == "id"


def test_numbers_and_text_in_one_column(full, tmp_path):
    full.neurons["class"] = np.array([1, None] * 30 + ["a"] * 60, dtype=object)
    full.save(tmp_path / "p")
    assert cc.open(tmp_path / "p").neurons["class"].iloc[[0, 1, 60]].tolist() == ["1", None, "a"]


@pytest.mark.parametrize("kind", ["parquet", "feather"])
def test_ids_are_not_features(tmp_path, kind):
    """In files made by others, they can be the first or last column."""
    meta = pd.DataFrame({"id": [1, 2], "label": ["a", "b"], "dataset": "x", "u": [0.0, 1], "v": [2.0, 3]})
    meta.to_parquet(tmp_path / "meta.parquet")
    f = pd.DataFrame({"id": [10**9, 10**9 + 1], "f1": [1, 0], "f2": [0, 1]})
    getattr(f, f"to_{kind}")(tmp_path / f"f.{kind}")
    info = {"meta": "meta.parquet", "embeddings": {"columns": ["u", "v"]}, "features": f"f.{kind}"}
    (tmp_path / "info").write_text(json.dumps(info))
    p = cc.open(tmp_path)
    assert p.features["embedding 1"].columns.label.tolist() == ["f1", "f2"]
    assert p.distances("embedding 1")[0, 1] == 1
    (tmp_path / "info").write_text(json.dumps(info | {"features": "https://x.org/f.parquet"}))
    with pytest.warns(UserWarning, match="f.parquet is on the web"):
        assert not cc.open(tmp_path).features
    (tmp_path / "info").write_text(json.dumps(info | {"meta": "https://x.org/m.parquet"}))
    with pytest.raises(ValueError, match="Download https://x.org/m.parquet first"):
        cc.open(tmp_path)


def others_project(folder, **info):
    """As made by bigclust, with all distances."""
    pd.DataFrame({"id": [1, 2], "label": ["a", "b"], "dataset": "x"}).to_parquet(folder / "meta.parquet")
    pd.DataFrame({"x": [0.0, 1], "y": [2.0, 3]}).to_parquet(folder / "emb.parquet")
    pd.DataFrame(np.eye(2)).to_parquet(folder / "dist.parquet")
    (folder / "info").write_text(json.dumps({"meta": "meta.parquet", "embeddings": "emb.parquet"} | info))


def test_files_that_cocoa_did_not_write_stay(tmp_path):
    others_project(tmp_path, distances={"file": "dist.parquet", "type": "nblast"})
    with pytest.warns(UserWarning, match="distances between all neurons in dist.parquet are not read"):
        p = cc.open(tmp_path)
    p.save(tmp_path, overwrite=True)
    assert (tmp_path / "dist.parquet").exists()
    assert cc.open(tmp_path).embeddings["embedding 1"].tolist() == [[0, 2], [1, 3]]


@pytest.mark.parametrize("entry", ["emb.parquet", ["emb.parquet"], {"file": "emb.parquet"}])
def test_older_ways_to_name_embeddings(tmp_path, entry):
    others_project(tmp_path, embeddings=entry)
    p = cc.open(tmp_path)
    p.save(tmp_path, overwrite=True)
    assert p.embeddings["embedding 1"].tolist() == [[0, 2], [1, 3]]


@pytest.mark.parametrize("after", [0, 5, 12, None])
def test_saving_that_stops_half_way_leaves_the_old_project(full, tmp_path, monkeypatch, after):
    full.save(tmp_path / "p")
    (tmp_path / "p" / "mine.txt").write_text("mine")
    before = {f.name: f.read_bytes() for f in (tmp_path / "p").iterdir()}
    move, calls = shutil.move, []

    def stop(a, b):
        calls.append(a)
        last = a.name == "info" and a.parent != tmp_path / "p"
        if len(calls) - 1 == after or (after is None and last):
            monkeypatch.undo()
            raise KeyboardInterrupt
        return move(a, b)

    new = full.subset(np.arange(120) < 30).add("size", features=np.ones((30, 1))).embed()
    monkeypatch.setattr("cocoa.storage.shutil.move", stop)
    with pytest.raises(KeyboardInterrupt):
        new.save(tmp_path / "p", overwrite=True)
    assert {f.name: f.read_bytes() for f in (tmp_path / "p").iterdir()} == before
    assert [f.name for f in tmp_path.iterdir()] == ["p"]


def test_columns_can_have_numbers_as_names(full, tmp_path):
    full.neurons[0] = "x"
    full.add("two", features=np.eye(120)[:, :2], columns=pd.DataFrame([["a", "b"], ["c", "d"]]))
    full.save(tmp_path / "p")
    assert cc.open(tmp_path / "p").features["two"].columns.to_numpy().tolist() == [["a", "b"], ["c", "d"]]


# -------------------------------------------- found in the second review: results


def test_combining_only_what_can_be_combined():
    p = project()
    indices, distances = shape(p)
    p.add("n", neighbors=(indices, distances)).add("far", neighbors=(indices, distances + 50))
    with pytest.raises(ValueError, match="must go from 0 to 1, but those of 'far'"):
        p.combine(["n", "far"])
    with pytest.raises(ValueError, match="each of them once"):
        p.combine(["n", "n", "connectivity"], weights=[1, 2, 5])


def test_clusters_of_a_dendrogram_that_is_missing():
    p = project().cluster()
    p.dendrograms.clear()
    p.build_dendrogram(method="average")
    assert not p.clusters


def test_a_subset_by_a_column_with_gaps():
    p = project()
    p.neurons["class"] = np.array(["FC"] * 30 + [None] * 30 + ["PB"] * 60, dtype=object)
    for mask in (p.neurons["class"].str.startswith("FC"), p.neurons["class"].astype("string").eq("FC")):
        assert mask.isna().any() and p.subset(mask).neurons.id.tolist() == p.neurons.id[:30].tolist()
    assert len(p.subset({100, 101})) == len(p.subset([100, 101])) == 2


def test_places_that_are_listed_twice(tmp_path):
    X = csr_matrix((np.ones(121), np.zeros(121, int), [0, 2, *range(3, 122)]), (120, 1))
    p = project().add("size", features=X).embed("size")
    p.save(tmp_path / "p")
    assert cc.open(tmp_path / "p").features["size"].X.toarray()[:2, 0].tolist() == [2, 1]
    assert X.nnz == 121  # the given table is as before
