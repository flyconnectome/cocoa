"""Projects as folders, in the format of bigclust.

The format is described at https://flyconnectome.github.io/bigclust2/reference/data-format/. What
bigclust does not know, such as dendrograms, goes into files of its own, which are listed under
"cocoa" in the file `info`.
"""

import ast
import json
import warnings

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scipy.sparse import csc_matrix, hstack

from .__version__ import __version__
from .features import Features
from .neighbors import Neighbors
from .project import Project

__all__ = ["save", "open"]

COLORS = ["#e8a33d", "#3fb6c6", "#c65ba6", "#7bbf5a", "#8f7be0", "#d9694a", "#9aa5b1"]
# Memory for the part of a table that is being written
PART = 500_000_000
ID = "__index_level_0__"


def save(
    project: Project,
    path: str | Path,
    *,
    name: str | None = None,
    description: str = "",
    meshes: dict[str, str] | None = None,
    neuropil: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Save a project as a folder that bigclust and `cocoa.open` can read.

    Args:
        project: What to save. Without any embedding, one is made first, as bigclust needs one.
        path: The folder.
        name: Shown in bigclust. The name of the folder by default.
        description: Also shown in bigclust.
        meshes: For each dataset, where bigclust finds the shapes of neurons, in the notation of
            Neuroglancer. By default those of connecto, in the space of each dataset. Use others
            to show datasets in the same space.
        neuropil: The outline of the brain, in the same notation or as a web address.
        overwrite: Replace the project in this folder, if there is one.
    """
    path = Path(path).expanduser()
    if path.is_file():
        raise FileExistsError(f"{path} is a file, not a folder.")
    if path.exists() and any(path.iterdir()):
        if not (path / "info").is_file():
            raise FileExistsError(f"{path} has other files in it. Choose a new folder.")
        if not overwrite:
            raise FileExistsError(f"There is a project in {path}. Use `overwrite=True` to replace it.")
    if not project.embeddings:
        source = next(iter([*project.features, *project.neighbors]), None)
        if source is None:
            raise ValueError("The project has neither features nor neighbours, so there is nothing to show.")
        project._say("Making an embedding first, with default settings")
        project.embed(source)

    path.mkdir(parents=True, exist_ok=True)
    now = datetime.now().isoformat(timespec="seconds")
    table = project.table()
    table.to_parquet(path / "meta.parquet", index=False)

    own = {"version": __version__, "history": project.history, "clusters": list(project.clusters)}
    files = {kind: {} for kind in ("features", "neighbors", "dendrograms")}
    for i, (key, f) in enumerate(project.features.items()):
        files["features"][key] = {"type": key, "file": f"features_{i}.parquet"}
        _write_features(f, project.neurons.id, path / f"features_{i}.parquet")
    for i, (key, nb) in enumerate(project.neighbors.items()):
        files["neighbors"][key] = {"type": "knn", "file": f"neighbors_{i}.parquet", "metric": nb.metric}
        _write_neighbors(nb, path / f"neighbors_{i}.parquet")
    for i, (key, Z) in enumerate(project.dendrograms.items()):
        files["dendrograms"][key] = {"file": f"dendrogram_{i}.parquet"}
        columns = ["a", "b", "height", "size"]
        pd.DataFrame(Z, columns=columns).to_parquet(path / f"dendrogram_{i}.parquet", index=False)
    if project.mapping is not None:
        own["mapping"] = "mapping.parquet"
        project.mapping.to_parquet(path / "mapping.parquet", index=False)

    embeddings = []
    for i, (key, xy) in enumerate(project.embeddings.items()):
        entry = {"name": key, "file": f"embedding_{i}.parquet"}
        pd.DataFrame(xy, columns=["x", "y"]).to_parquet(path / entry["file"], index=False)
        if key in project.features:
            entry["features"] = files["features"][key]
        if key in project.neighbors:
            entry["distances"] = files["neighbors"][key]
        embeddings.append(entry)

    datasets = list(dict.fromkeys(project.neurons.dataset))
    colors = {d: COLORS[i % len(COLORS)] for i, d in enumerate(datasets)}
    meshes = project.meshes | (meshes or {})
    if unknown := set(meshes) - set(datasets):
        raise ValueError(f"There are meshes for {', '.join(unknown)}, but only neurons of {', '.join(datasets)}.")
    viewer = {"source": meshes, "color": colors} if meshes else {}
    if neuropil:
        viewer["neuropil_mesh"] = neuropil
    info = {
        "name": name or path.name,
        "description": description,
        "dataset": ", ".join(datasets),
        "date_created": now,
        "meta": {"file": "meta.parquet", "color": colors, "last_updated": now},
        "embeddings": embeddings,
        **({"neuroglancer": viewer} if viewer else {}),
        "cocoa": own | files,
    }
    # Last, so that a project that could not be saved completely is not taken for one
    (path / "info").write_text(json.dumps(info, indent=2))
    return path


def open(path: str | Path) -> Project:
    """Open a project that was saved by cocoa, or by bigclust.

    Clusters and annotations that were added in bigclust are there, too.

    Args:
        path: The folder.
    """
    path = Path(path).expanduser()
    if not (path / "info").is_file():
        raise FileNotFoundError(f"There is no project in {path}: it has no file called `info`.")
    info = json.loads((path / "info").read_text())
    if not isinstance(info, dict):
        raise ValueError(f"{path} is a collection. Open one of its projects: {', '.join(map(str, info))}.")
    own = info.get("cocoa", {})
    entries = info.get("embeddings") or []
    entries = [entries] if isinstance(entries, dict) else entries
    for i, e in enumerate(entries, start=1):
        e.setdefault("name", f"embedding {i}")

    def read(spec):
        """Copies made by bigclust do not have the files that it does not know."""
        file = path / (spec if isinstance(spec, str) else spec["file"])
        if file.is_file():
            return file
        warnings.warn(f"{file.name} is missing, so this part of the project is, too.", stacklevel=3)

    neurons = _read_table(path / _file(info["meta"]))
    clusters = {c: neurons.pop(c).to_numpy() for c in own.get("clusters", []) if c in neurons}
    if "bigclust_cluster" in neurons:
        clusters["bigclust_cluster"] = neurons.pop("bigclust_cluster").to_numpy()
    if "group" not in neurons:
        neurons["group"] = neurons["dataset"]

    p = Project(neurons, clusters=clusters, history=own.get("history", []))
    # Projects of others have features and neighbours only as part of an embedding
    features = own.get("features") or _parts(info, entries, "features")
    neighbors = own.get("neighbors") or {
        name: spec for name, spec in _parts(info, entries, "distances").items()
        if isinstance(spec, dict) and str(spec.get("type")).endswith("knn")
    }
    for name, spec in features.items():
        if file := read(spec):
            p.features[name] = _read_features(file)
    for name, spec in neighbors.items():
        if file := read(spec):
            nb = _read_table(file)
            k = nb.shape[1] // 2
            columns = [[f"nn_{w}_{i}" for i in range(1, k + 1)] for w in ("idx", "dist")]
            p.neighbors[name] = Neighbors(
                nb[columns[0]].to_numpy(np.int32), nb[columns[1]].to_numpy(np.float32),
                spec.get("metric", "unknown"),
            )
    for e in entries:
        xy = neurons[e["columns"]] if e.get("columns") else _read_table(path / e["file"])
        p.embeddings[e["name"]] = xy.to_numpy(np.float32)
    for name, spec in own.get("dendrograms", {}).items():
        if file := read(spec):
            p.dendrograms[name] = pd.read_parquet(file).to_numpy()
    if "mapping" in own and (file := read(own["mapping"])):
        p.mapping = pd.read_parquet(file)
    source = info.get("neuroglancer", {}).get("source")
    p.meshes = source if isinstance(source, dict) else {}
    return p


def _file(spec) -> str:
    return spec if isinstance(spec, str) else spec["file"]


def _parts(info, entries, kind) -> dict:
    found = {e["name"]: e.get(kind, info.get(kind)) for e in entries}
    return {name: spec for name, spec in found.items() if spec}


def _read_table(file) -> pd.DataFrame:
    kind = file.suffix.removeprefix(".")
    if kind not in ("parquet", "feather", "csv", "json"):
        raise ValueError(f"Cannot read {file.name}.")
    return getattr(pd, f"read_{kind}")(file).reset_index(drop=True)


def _write_neighbors(nb, file):
    k = nb.indices.shape[1]
    columns = {f"nn_idx_{i + 1}": nb.indices[:, i] for i in range(k)}
    columns |= {f"nn_dist_{i + 1}": nb.distances[:, i] for i in range(k)}
    pd.DataFrame(columns).to_parquet(file, index=False)


def _write_features(features, ids, file):
    """Write a sparse table as Parquet, which has no notion of sparse tables.

    The full table can be larger than the memory, so it is written in parts. Zeros take up hardly
    any space in the file.
    """
    X = features.X
    names = pd.MultiIndex.from_frame(features.columns.astype(str))
    if features.columns.shape[1] == 1:
        names = names.get_level_values(0)
    types = _smallest_types(X)
    row = sum(np.dtype(t).itemsize for t in types)
    n = max(PART // max(row, 1), 1)

    # An empty table, for pandas to describe names and types, so that it reads back the same
    empty = pd.DataFrame({i: np.empty(0, t) for i, t in enumerate(types)}, index=pd.Index([], dtype=np.int64))
    empty.columns = names
    schema = pa.Schema.from_pandas(empty, preserve_index=True)
    with pq.ParquetWriter(file, schema, compression="zstd") as writer:
        for start in range(0, X.shape[0], n):
            part = X[start : start + n].tocsc()
            columns = [
                np.zeros(part.shape[0], t) for t in types
            ]
            for i, column in enumerate(columns):
                a, b = part.indptr[i : i + 2]
                column[part.indices[a:b]] = part.data[a:b]
            index = pa.array(ids.iloc[start : start + n].to_numpy(np.int64))
            arrays = [*map(pa.array, columns), index]
            writer.write_table(pa.Table.from_arrays(arrays, schema=schema), row_group_size=n)


def _smallest_types(X) -> list:
    """The smallest type for the values of each column."""
    if X.nnz and ((X.data < 0).any() or (X.data != np.round(X.data)).any()):
        return [np.float32] * X.shape[1]
    most = np.asarray(X.max(axis=0).todense()).ravel() if X.nnz else np.zeros(X.shape[1])
    return [np.uint8 if m < 2**8 else np.uint16 if m < 2**16 else np.uint32 for m in most]


def _read_features(file, size=500) -> Features:
    """Read a table with mostly zeros, some columns at a time."""
    if file.suffix != ".parquet":
        return _from_table(_read_table(file))
    source = pq.ParquetFile(file)
    index = (source.schema_arrow.pandas_metadata or {}).get("index_columns", [])
    names = [n for n in source.schema_arrow.names if n not in (ID, *map(str, index))]
    blocks = []
    for start in range(0, len(names), size):
        part = source.read(columns=names[start : start + size])
        blocks.append(csc_matrix(np.column_stack([c.to_numpy() for c in part.columns]), dtype=np.float32))
    return Features(hstack(blocks, format="csr"), _names_of_columns(names))


def _from_table(table):
    from .features import as_features

    return as_features(table.select_dtypes("number"), None, len(table))


def _names_of_columns(names) -> pd.DataFrame:
    """Names with several parts are saved as text, such as "('upstream', 'DA1_lPN')"."""
    try:
        parts = [ast.literal_eval(n) if n.startswith("(") else (n,) for n in names]
    except (ValueError, SyntaxError):
        parts = [(n,) for n in names]
    if len({len(p) for p in parts}) != 1:
        parts = [(n,) for n in names]
    titles = {1: ["label"], 2: ["direction", "label"], 3: ["direction", "label", "kind"]}
    width = len(parts[0]) if parts else 1
    return pd.DataFrame(parts, columns=titles.get(width, [f"level_{i}" for i in range(width)]), dtype=object)
