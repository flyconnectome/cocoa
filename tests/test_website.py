"""The interactive tools of the website, and the files for coding agents."""

import ast
import inspect
import json
import random
import re
import shutil
import subprocess
import sys

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scipy.cluster.hierarchy import is_monotonic

import cocoa as cc

ROOT = Path(__file__).parent.parent
STATIC = ROOT / "docs" / "_static"

if not STATIC.exists():
    pytest.skip("only in the repository", allow_module_level=True)
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")


def node(script, data):
    """Run a script on some data, which it finds in `data`. It prints JSON."""
    script = f"const data = JSON.parse(require('fs').readFileSync(0)); const print = x => console.log(JSON.stringify(x)); {script}"
    done = subprocess.run(["node", "-e", script], input=json.dumps(data), text=True, capture_output=True, cwd=STATIC)
    assert not done.returncode, done.stderr
    return json.loads(done.stdout)


# --------------------------------------------------------------- aligning labels


def in_python(rows, min_share):
    """The neurons of each shared label, with IDs as align.js numbers them."""
    labels, i = [], 10_000
    for r in rows:
        other = {"hemibrain": "malecns", "malecns": "hemibrain"}[r["dataset"]]
        for _ in range(r["n"]):
            names = ((r["type"], r["dataset"], True), (r["other"], other, False))
            labels += [(r["dataset"], i, label, "type", vocabulary, own) for label, vocabulary, own in names if label]
            i += 1
    labels = pd.DataFrame(labels, columns=["dataset", "id", "label", "source", "vocabulary", "own"])
    return sorted(map(list, cc.GraphMapper(min_share=min_share).map(labels)[["id", "label"]].to_numpy()))


def random_rows(rng):
    names = ["PS1", "PS2", "PS3", "FB4", "FB5", "KC1", "KC2"]

    def label():
        x = rng.random()
        return "" if x < 0.12 else ",".join(rng.sample(names, 2)) if x < 0.27 else rng.choice(names)

    rows = [
        {"dataset": rng.choice(["hemibrain", "malecns"]), "n": rng.choice([1, 1, 2, 2, 3, 4, 10, 40]),
         "type": label(), "other": label() if rng.random() < 0.7 else ""}
        for _ in range(rng.randint(0, 10))
    ]
    # Both datasets have something, as there is nothing to match otherwise
    return rows + [{"dataset": d, "n": 2, "type": rng.choice(names), "other": ""} for d in ("hemibrain", "malecns")]


@needs_node
@pytest.mark.filterwarnings("ignore")
def test_the_illustration_does_what_cocoa_does():
    rng = random.Random(0)
    cases = [(random_rows(rng), rng.choice([0, 0.05, 0.2])) for _ in range(300)]
    found = node("""
        const { align } = require("./align.js")
        print(data.map(([rows, minShare]) => {
            const r = align(rows, minShare), first = new Map()
            let id = 10000
            for (const row of rows) { first.set(row, id); id += row.n }
            return r.groups.flatMap(g => g.nodes.flatMap(n => r.graph.rowsOf.get(n) ?? []).flatMap(
                row => Array.from({ length: row.n }, (_, i) => [first.get(row) + i, g.name])))
        }))""", cases)
    for case, groups in zip(cases, found):
        assert sorted(groups) == in_python(*case), case


# ----------------------------------------------------------------- code builder


def write_code(**choices):
    return node('print(require("./builder.js").writeCode(data))', choices)


def tables(dataset, sides=True):
    """Two clearly different types with 20 neurons per side, and their partners."""
    rng = np.random.default_rng(sum(map(ord, dataset)))
    ann = pd.DataFrame({"id": range(1, 101)})
    ann["type"] = ["A"] * 40 + ["B"] * 40 + [f"P{i}" for i in range(20)]
    if sides:
        ann["side"] = np.where(ann.id % 2, "left", "right")
        ann.loc[ann.id == 1, "side"] = "center"
    pre, post = np.meshgrid(range(81, 101), range(1, 81))
    edges = pd.DataFrame({"pre": pre.ravel(), "post": post.ravel()})
    fits = (edges.pre > 90) == (edges.post > 40)
    return ann, edges.assign(weight=rng.poisson(np.where(fits, 20, 1)))[lambda x: x.weight > 0]


ALL = ["clusters", "map", "dendrogram", "table", "save", "show"]
FC1 = [{"key": k, "by": "prefix", "value": "FC1", "file": False} for k in ("flywire", "malecns")]
MINE = {"key": "mine", "by": "prefix", "value": ""}


@needs_node
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("choices, files", [
    ({"datasets": FC1, "sides": True, "outputs": ALL}, 3),
    ({"datasets": FC1, "outputs": ["dendrogram"]}, 1),
    ({"datasets": [*FC1, MINE], "n": 3, "outputs": ["clusters", "table"]}, 1),
    ({"datasets": [MINE], "outputs": ALL}, 3),
    ({"datasets": [MINE], "sides": True, "outputs": ["show"]}, 0),
])
def test_written_code_runs(choices, files, tmp_path, monkeypatch):
    import matplotlib

    matplotlib.use("agg")
    monkeypatch.chdir(tmp_path)
    ann, edges = tables("mine", choices.get("sides", False))
    ann.to_csv("my_neurons.csv", index=False)
    edges.to_csv("my_edges.csv", index=False)
    real, shown = cc.Neurons, []

    def neurons(dataset, *args, **kwargs):
        inspect.signature(real).bind(dataset, *args, **kwargs)
        if dataset == "mine":
            return real(dataset, *args, **kwargs)
        assert args == ("/FC1.*",)
        ann, edges = tables(dataset)
        return real(dataset, range(1, 81), annotations=ann, edges=edges, labels="type")

    monkeypatch.setattr(cc, "Neurons", neurons)
    monkeypatch.setattr("cocoa.viewer.show_project", lambda p, **_: shown.append(p))
    monkeypatch.setitem(sys.modules, "connecto", SimpleNamespace(FlyWire=lambda: "flywire", MaleCNS=lambda: "malecns"))
    result = {}
    exec(write_code(**choices)["code"], result)
    p, outputs = result["p"], choices["outputs"]
    assert len(p.neurons) == sum(
        (100 if d["key"] == "mine" else 80) - choices.get("sides", False) for d in choices["datasets"]
    )
    assert ("cluster" in p.clusters) == ("clusters" in outputs)
    if "dendrogram" in outputs:
        assert np.isfinite(result["Z"]).all() and is_monotonic(result["Z"])
    assert len(shown) == ("show" in outputs) and (tmp_path / "my_project").exists() == ("save" in outputs)
    assert len(set(tmp_path.glob("*.*")) - {tmp_path / "my_neurons.csv", tmp_path / "my_edges.csv"}) == files


@needs_node
def test_choices_of_neurons():
    def call(key="malecns", **choice):
        code = write_code(datasets=[{"key": key, **choice}])["code"]
        calls = [x for x in ast.walk(ast.parse(code)) if isinstance(x, ast.Call) and ast.unparse(x.func) == "cc.Neurons"]
        return [ast.unparse(x) for x in calls[0].args[1:]], {k.arg: ast.unparse(k.value) for k in calls[0].keywords}

    assert call(by="type", value=" FC1A ") == (["'FC1A'"], {})
    assert call(by="superclass", value="cb_intrinsic", file=True) == (["'superclass:cb_intrinsic'"], {"edges": "'file'"})
    # BANC has no such file, and its IDs are larger than numbers in JavaScript
    assert call("banc", by="ids", value="720575941569191101, 7\n8", file=True) == (["[720575941569191101, 7, 8]"], {})
    # Whatever is typed stays text, and only the end of a type is a pattern
    (text,), _ = call(by="type", value='"); import os #\\')
    assert ast.literal_eval(text) == '"); import os #\\'
    (text,), _ = call(by="prefix", value="(PS1.a")
    assert re.fullmatch(ast.literal_eval(text)[1:], "(PS1.a,b)") and not re.match(ast.literal_eval(text)[1:], "(PS1xa")
    # Only the right side of the hemibrain, unless IDs are given
    assert call("hemibrain", by="prefix", value="FC1") == (["co.Hemibrain().ids('/FC1.*', side='right')"], {})
    assert call("hemibrain", by="type", value="", file=True) == (["co.Hemibrain().ids('/.*', side='right')"], {"edges": "'file'"})
    assert call("hemibrain", by="ids", value="1") == (["[1]"], {})
    # connecto would read these as a pattern, a column and an ID
    for by, value, want in (
        ("type", "/KC", "type://KC$"), ("type", "auto:X", "type:/auto:X$"), ("type", "123", "type:/123$"),
        ("prefix", "/KC", "//KC.*"), ("prefix", "auto:X", "type:/auto:X.*"), ("prefix", "123", "/123.*"),
    ):
        assert call(by=by, value=value) == ([repr(want)], {})
    assert call(by="type", value="") == ([], {}) and call(by="ids", value="DNa01") == ([], {})
    assert call(by="ids", value="[007, FC1, 8]") == (["[7, 8]"], {})


@needs_node
def test_advice():
    def notes(*datasets, **choices):
        return " ".join(write_code(datasets=[{"by": "type", "value": "A", **d} for d in datasets], **choices)["notes"])

    big = {"by": "superclass", "value": "ol_intrinsic"}
    assert "much faster" in notes({"key": "malecns", **big}) and "many" not in notes({"key": "malecns", **big, "file": True})
    assert "combines brain and nerve cord" in notes({"key": "manc"}, {"key": "flywire"}, {"key": "malecns"})
    assert "nerve cord" not in notes({"key": "manc"}, {"key": "malecns"})
    assert "at least two groups" in notes({"key": "manc"}, outputs=["clusters"])
    assert "at least two groups" in notes({"key": "hemibrain"}, outputs=["clusters"], sides=True)
    assert "at least two groups" not in notes({"key": "manc"}, outputs=["clusters"], sides=True)
    assert "not IDs (MANC): DNa01." in notes({"key": "manc", "by": "ids", "value": "DNa01, 3"})
    assert "No neurons selected" in notes({"key": "manc", "value": ""})
    assert "Add a dataset" in notes()


def test_datasets_of_the_builder_exist():
    connecto = pytest.importorskip("connecto")
    written = re.findall(r'make: "(\w+)"', (STATIC / "builder.js").read_text())
    assert len(written) == 5 and all(hasattr(connecto, name) for name in written)


# ----------------------------------------------------------- for coding agents


def test_files_for_coding_agents(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import make_llms
    finally:
        sys.path.pop(0)
    make_llms.main(tmp_path)
    short, full = ((tmp_path / f"{name}.txt").read_text() for name in ("llms", "llms-full"))
    for file in re.findall(r"\(https://flyconnectome.github.io/cocoa/([^)]+)\)", short):
        assert (tmp_path / file).exists(), file
    for page in tmp_path.glob("*.md"):
        for file in re.findall(r"\]\(([\w.]+\.md)", page.read_text()):
            assert (tmp_path / file).exists(), f"{page.name} links to {file}"
    # New pages have to be described
    assert {file for _, file in make_llms.pages()} == {*make_llms.PAGES, *make_llms.OPTIONAL}
    # The reference is written out, with everything that can be used
    assert ":::" not in full and "#### cocoa.Project.cluster" in full
    for name in set(cc.__all__) - {"__version__", "RECIPES", "noise"}:
        assert f"### cocoa.{name}\n" in full, name
    for code in re.findall(r"```python\n(.*?)```", short, flags=re.S):
        ast.parse(code)
