"""Projects as folders, in the format of bigclust.

The format is described at https://flyconnectome.github.io/bigclust2/reference/data-format/. What
bigclust does not know, such as dendrograms, goes into files of its own, which are listed under
"cocoa" in the file `info`.
"""

import filecmp
import json
import shutil
import tempfile
import warnings

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scipy.sparse import csc_matrix

from .__version__ import __version__
from .features import Features, as_features
from .neighbors import as_neighbors, as_table
from .project import Project

__all__ = ["save", "open"]

COLORS = ["#e8a33d", "#3fb6c6", "#c65ba6", "#7bbf5a", "#8f7be0", "#d9694a", "#9aa5b1"]
# Memory for the part of a table that is being written
PART = 500_000_000
ID = "__index_level_0__"
# Where settings for bigclust can have files
FILES = [
    ("neuroglancer", "neuropil_mesh"),
    ("neuroglancer", "transforms", "*", "file"),
    ("neuroglancer", "parts", "index"),
    ("neuroglancer", "parts", "files"),
    ("neuroglancer", "source", "*"),
    ("neuroglancer", "alternatives", "*", "source", "*"),
    ("meta", "sources", "*", "config", "filepath"),
]


def save(
    project: Project,
    path: str | Path,
    *,
    name: str | None = None,
    description: str | None = None,
    meshes: dict[str, str] | dict[str, dict[str, str]] | None = None,
    mesh_ids: dict[str, str] | None = None,
    neuropil: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Save a project as a folder that bigclust and `cocoa.open` can read.

    Args:
        project: What to save. Without any embedding, one is made first, as bigclust needs one.
        path: The folder.
        name: Name to show in bigclust. By default, the name of the folder.
        description: Description to show in bigclust.
        meshes: Source of the neuron meshes for each dataset, as a Neuroglancer URL. By default, the meshes
            from connecto, in the space of each dataset. Use transformed meshes to show all datasets in
            the same space. For several versions of the meshes, such as before and after a new
            segmentation, give the name of each version and its sources:
            `{"v2": {"flywire": "precomputed://…"}, "v1": {"flywire": "precomputed://…"}}`. The first one is
            shown at the start, and the others only need the datasets that differ from it.
        mesh_ids: If neurons have other IDs in a version of the meshes, the column with them for that version,
            such as `{"v1": "old_id"}`. This is not possible for the first version.
        neuropil: Mesh of the brain: a file, a URL, or a Neuroglancer source.
        overwrite: Replace the project in this folder, if there is one. Files that were not
            written by cocoa are kept.
    """
    path = Path(path).expanduser().absolute()
    datasets = list(dict.fromkeys(project.neurons.dataset))
    if path.is_file():
        raise FileExistsError(f"{path} is a file, not a folder.")
    if path.exists() and any(path.iterdir()):
        if not (path / "info").is_file():
            raise FileExistsError(f"{path} has other files in it. Choose a new folder.")
        if not overwrite:
            raise FileExistsError(f"There is a project in {path}. Use `overwrite=True` to replace it.")
    versions = _mesh_versions(project, meshes or {}, mesh_ids or {})
    if not project.embeddings:
        source = next(iter([*project.features, *project.neighbors]), None)
        if source is None:
            raise ValueError("The project has neither features nor neighbours, so there is nothing to show.")
        project._say("Making an embedding first, with default settings")
        project.embed(source)

    path.parent.mkdir(parents=True, exist_ok=True)
    # Somewhere else first. A mix of old and new files would give neurons the wrong features
    with tempfile.TemporaryDirectory(prefix=f".{path.name}_", dir=path.parent) as folder:
        folder = Path(folder)
        info = _write(project, folder)
        info["name"] = name or info.get("name") or path.name
        if description is not None:
            info["description"] = description
        viewer = dict(info.get("neuroglancer") or {})
        if None not in versions:
            main, *others = versions
            viewer["source_name"] = main
            viewer["alternatives"] = [
                {"name": name, "source": versions[name]}
                | ({"id_column": mesh_ids[name]} if name in (mesh_ids or {}) else {})
                for name in others
            ]
        if meshes := next(iter(versions.values())):
            known = viewer.get("source") or {}
            if isinstance(known, str):
                if known in project.neurons:
                    raise ValueError(f"The shapes are given by the column {known!r}. Change them there.")
                known = dict.fromkeys(datasets, known)
            viewer["source"] = known | meshes
        if neuropil:
            viewer["neuropil_mesh"] = str(neuropil)
        if viewer:
            info["neuroglancer"] = {"color": info["meta"]["color"]} | viewer

        ours, tables = _files_of(path)

        def bring(file):
            """Copy a file, so that the project is complete. What is in its folder already can stay."""
            if Path(file).is_relative_to(path) and (there := str(Path(file).relative_to(path))) not in ours:
                return there
            return _bring(file, folder)

        info = _with_files(info, bring)
        new = {file.name for file in folder.iterdir()}
        for file in sorted(new - ours - tables):
            if (path / file).exists():
                if not _same(path / file, folder / file):
                    raise FileExistsError(f"{path / file} is not part of the project, but would be replaced.")
                new.remove(file)
        info["cocoa"]["files"] = sorted(new)
        (folder / "info").write_text(json.dumps(_plain(info), indent=2, default=repr, allow_nan=False))
        _replace(path, folder, old=["info", *ours, *(tables & new)], new=[*sorted(new), "info"])
    return path


def _mesh_versions(project, meshes, mesh_ids) -> dict[str | None, dict[str, str]]:
    """The sources of each version of the meshes. A single version without a name has the key None."""
    named = [isinstance(sources, dict) for sources in meshes.values()]
    if any(named) and not all(named):
        raise ValueError("`meshes` has both sources and versions. Give one source per dataset, or versions of them.")
    versions = meshes if any(named) else {None: meshes}
    datasets = list(dict.fromkeys(project.neurons.dataset))
    if unknown := {dataset for sources in versions.values() for dataset in sources} - set(datasets):
        raise ValueError(f"There are meshes for {', '.join(unknown)}, but only neurons of {', '.join(datasets)}.")
    if unknown := set(mesh_ids) - set(list(versions)[1:]):
        raise ValueError(f"`mesh_ids` is for further versions of the meshes, and {', '.join(unknown)} is none of them.")
    if unknown := set(mesh_ids.values()) - set(project.neurons):
        raise ValueError(f"There is no column {', '.join(unknown)} with IDs of the meshes.")
    return versions


def _replace(path, folder, old, new):
    """Move new files into a project, in place of the old ones. If anything fails, all is as before."""
    path.mkdir(exist_ok=True)
    aside = Path(tempfile.mkdtemp(dir=folder))
    try:
        for file in old:
            if (path / file).exists():
                shutil.move(path / file, aside / file)
        for file in new:
            shutil.move(folder / file, path / file)
    except BaseException:
        for file in new:
            if not (folder / file).exists():
                (path / file).unlink(missing_ok=True)
        for file in aside.iterdir():
            shutil.move(file, path / file.name)
        raise


def _same(a, b) -> bool:
    return a.is_file() and filecmp.cmp(a, b, shallow=False)


def _plain(x):
    """Settings as JSON has them. It knows no infinity, and nothing of NumPy."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (np.ndarray, np.generic)):
        return _plain(x.tolist())
    if isinstance(x, (list, tuple, set)):
        return [_plain(v) for v in x]
    return repr(x) if isinstance(x, float) and not np.isfinite(x) else x


def _write(project, folder) -> dict:
    """Write all tables, and return what goes into the file `info`."""

    def write(table, stem) -> str:
        table = table.copy(deep=False)
        for c in table:
            if table[c].dtype == object:
                table[c] = _of_one_kind(table[c])
        table.to_parquet(folder / f"{stem}.parquet", index=False)
        return f"{stem}.parquet"

    now = datetime.now().isoformat(timespec="seconds")
    own = {
        "version": __version__,
        "history": project.history,
        "clusters": list(project.clusters),
        "features": {},
        "neighbors": {},
        "dendrograms": {},
    }
    for i, (key, f) in enumerate(project.features.items()):
        _write_features(f, project.neurons.id, folder / f"features_{i}.parquet")
        columns = write(f.columns, f"features_{i}_columns")
        own["features"][key] = {"type": key, "file": f"features_{i}.parquet", "columns": columns}
    for i, (key, nb) in enumerate(project.neighbors.items()):
        file = write(as_table(nb), f"neighbors_{i}")
        own["neighbors"][key] = {"type": "knn", "file": file, "metric": nb.metric}
    for i, (key, Z) in enumerate(project.dendrograms.items()):
        own["dendrograms"][key] = write(pd.DataFrame(Z, columns=["a", "b", "height", "size"]), f"dendrogram_{i}")
    if project.mapping is not None:
        own["mapping"] = write(project.mapping, "mapping")

    embeddings = []
    for i, (key, xy) in enumerate(project.embeddings.items()):
        entry = {"name": key, "file": write(pd.DataFrame(xy, columns=["x", "y"]), f"embedding_{i}")}
        if key in project.features:
            entry["features"] = own["features"][key]
        if key in project.neighbors:
            entry["distances"] = own["neighbors"][key]
        embeddings.append(entry)

    datasets = list(dict.fromkeys(project.neurons.dataset))
    colors = {d: COLORS[i % len(COLORS)] for i, d in enumerate(datasets)}
    meta = {"color": colors, **project.info.get("meta", {}), "last_updated": now}
    return {
        "dataset": ", ".join(datasets),
        "date_created": now,
        **project.info,
        "meta": meta | {"file": write(project.table(), "meta")},
        "embeddings": embeddings,
        "cocoa": own,
    }


def _of_one_kind(column) -> pd.Series:
    """Text if there are different kinds of values, such as numbers in only one of the datasets."""
    try:
        pa.array(column, from_pandas=True)
    except (pa.ArrowInvalid, pa.ArrowTypeError):
        return column.where(column.isna(), column.astype(str))
    return column


def _files_of(path) -> tuple[set[str], set[str]]:
    """The files that cocoa wrote for the project in a folder, and all tables that are part of it."""
    if not (path / "info").is_file():
        return set(), set()
    info = json.loads((path / "info").read_text())
    if not isinstance(info, dict):
        return set(), set()
    entries = _embeddings(info)
    specs = [info.get("meta"), *entries, *(x.get(kind) for x in (info, *entries) for kind in ("features", "distances"))]
    files = [x.get("file") if isinstance(x, dict) else x for x in specs]
    ours, tables = (
        {file for file in some if isinstance(file, str) and file == Path(file).name}
        for some in (info.get("cocoa", {}).get("files", []), files)
    )
    return ours, tables


def _embeddings(info) -> list[dict]:
    """The format of bigclust also allows one instead of a list, and only the name of its file."""
    entries = info.get("embeddings") or []
    entries = entries if isinstance(entries, list) else [entries]
    return [{"file": e} if isinstance(e, str) else e for e in entries]


def _with_files(info, change) -> dict:
    """Settings for bigclust, with every file or folder in them replaced by `change(file)`."""

    def at(settings, *keys):
        """Change what is at some place in the settings, where "*" is for all there."""
        key, *rest = keys
        if keys == ("*",) and isinstance(settings, str):
            return one(settings)
        if not isinstance(settings, (dict, list)):
            return settings
        every = settings.items() if isinstance(settings, dict) else enumerate(settings)
        new = {k: (at(v, *rest) if rest else one(v)) if key in ("*", k) else v for k, v in every}
        return new if isinstance(settings, dict) else list(new.values())

    def one(file):
        if not isinstance(file, str) or not file:
            return file
        # Shapes are elsewhere, unless they are in a folder
        scheme = "skeletons://" if file.startswith("skeletons://") else ""
        rest = file.removeprefix(scheme)
        return file if "://" in rest else scheme + change(rest)

    for keys in FILES:
        info = at(info, *keys)
    return info


def _bring(file, folder):
    """Copy a local file into the project, so that it is complete."""
    source = Path(file).expanduser()
    if not source.is_file():
        return file
    name, i = source.name, 1
    while (folder / name).exists() and not _same(folder / name, source):
        name, i = f"{source.stem}_{i}{source.suffix}", i + 1
    shutil.copy(source, folder / name)
    return name


def open(path: str | Path) -> Project:
    """Open a project that was saved by cocoa, or by bigclust.

    This includes clusters and annotations that were added in bigclust.

    Args:
        path: The folder.
    """
    path = Path(path).expanduser().absolute()
    if not (path / "info").is_file():
        raise FileNotFoundError(f"There is no project in {path}: it has no file called `info`.")
    info = json.loads((path / "info").read_text())
    if not isinstance(info, dict):
        raise ValueError(f"{path} is a collection. Open one of its projects: {', '.join(map(str, info))}.")
    own = info.pop("cocoa", {})
    entries = _embeddings(info)
    info.pop("embeddings", None)
    for i, e in enumerate(entries, start=1):
        e.setdefault("name", f"embedding {i}")
    # Projects of others have features and neighbours only as part of an embedding
    everywhere = {kind: info.pop(kind, None) for kind in ("features", "distances")}
    features, distances = (
        {e["name"]: spec for e in entries if (spec := e.get(kind, everywhere[kind]))} for kind in everywhere
    )
    neighbors = {
        name: spec for name, spec in distances.items()
        if isinstance(spec, dict) and str(spec.get("type")).endswith("knn")
    }

    if "neighbors" not in own:
        for file in {_file(spec) for name, spec in distances.items() if name not in neighbors}:
            warnings.warn(
                f"The distances between all neurons in {file} are not read, as cocoa works with "
                "neighbours. `find_neighbors` finds them if there are features.",
                stacklevel=2,
            )

    def find(spec):
        """Copies made by bigclust do not have the files that it does not know."""
        file = _file(spec)
        if (path / file).is_file():
            return path / file
        why = "is on the web, which cocoa cannot read" if "://" in file else "is missing"
        warnings.warn(f"{file} {why}, so this part of the project is missing, too.", stacklevel=3)

    def need(spec):
        if "://" in (file := _file(spec)):
            raise ValueError(f"cocoa cannot read projects with files on the web. Download {file} first.")
        return path / file

    neurons = _read_table(need(info["meta"]))
    if "group" not in neurons:
        neurons["group"] = neurons["dataset"]
    clusters = {c: neurons.pop(c).to_numpy() for c in own.get("clusters", []) if c in neurons}
    if "bigclust_cluster" in neurons:
        clusters["bigclust_cluster"] = neurons.pop("bigclust_cluster").to_numpy()

    p = Project(neurons, clusters=clusters, history=own.get("history", []), info=_absolute(info, path))
    for name, spec in own.get("features", features).items():
        if file := find(spec):
            columns = path / str(spec.get("columns")) if isinstance(spec, dict) else path
            p.features[name] = _read_features(file, len(p), with_ids=not columns.is_file())
            if columns.is_file():
                p.features[name] = Features(p.features[name].X, pd.read_parquet(columns))
    for name, spec in own.get("neighbors", neighbors).items():
        if file := find(spec):
            metric = spec.get("metric", "unknown")
            p.neighbors[name] = as_neighbors(_read_table(file), len(p))._replace(metric=metric)
    for e in entries:
        xy = neurons[e["columns"]] if e.get("columns") else _read_table(need(e))
        p.embeddings[e["name"]] = xy.to_numpy(np.float32)
    for name, spec in own.get("dendrograms", {}).items():
        if file := find(spec):
            p.dendrograms[name] = pd.read_parquet(file).to_numpy()
    if "mapping" in own and (file := find(own["mapping"])):
        p.mapping = pd.read_parquet(file)
    return p


def _file(spec) -> str:
    return spec if isinstance(spec, str) else spec["file"]


def _absolute(info, path) -> dict:
    """Settings for bigclust that still hold when the project is saved elsewhere."""
    info = {k: v for k, v in info.items() if k not in ("dataset", "date_created")}
    meta = info.pop("meta")
    if isinstance(meta, dict):
        info["meta"] = {k: v for k, v in meta.items() if k not in ("file", "last_updated")}

    def absolute(file):
        # Some stand for several files, with {shard} in their name
        return str(path / file) if (path / file).exists() or "{" in file else file

    return _with_files(info, absolute)


def _read_table(file) -> pd.DataFrame:
    kind = file.suffix.removeprefix(".")
    if kind not in ("parquet", "feather", "csv", "json"):
        raise ValueError(f"Cannot read {file.name}.")
    return getattr(pd, f"read_{kind}")(file).reset_index(drop=True)


def _write_features(features, ids, file):
    """Write a sparse table as Parquet, which has no notion of sparse tables.

    The full table can be larger than the memory, so it is written in parts. Zeros take up hardly
    any space in the file.
    """
    X = features.X
    names = pd.MultiIndex.from_frame(features.columns.astype(str))
    if features.columns.shape[1] == 1:
        names = names.get_level_values(0)
    if names.has_duplicates:
        # Not allowed in Parquet. The file with the columns has the original names
        names = pd.Index([f"{'/'.join(np.atleast_1d(name))} ({i})" for i, name in enumerate(names)])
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
            columns = [np.zeros(part.shape[0], t) for t in types]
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
    most = X.max(axis=0).toarray().ravel() if X.nnz else np.zeros(X.shape[1])
    return [np.min_scalar_type(int(m)) for m in most]


def _read_features(file, n, size=500, with_ids=False) -> Features:
    """Read a table with mostly zeros, some columns at a time.

    `with_ids` if the first or last column can have the IDs, as the format of bigclust allows.
    """
    if file.suffix != ".parquet":
        table = _read_table(file)
        return as_features(table[_no_ids(list(table))].select_dtypes("number"), None, n)
    source = pq.ParquetFile(file)
    index = (source.schema_arrow.pandas_metadata or {}).get("index_columns", [])
    names = [name for name in source.schema_arrow.names if name not in (ID, *map(str, index))]
    names = _no_ids(names) if with_ids else names
    rows, values, ends = [], [], [0]
    for start in range(0, len(names), size):
        for column in source.read(columns=names[start : start + size]).columns:
            column = column.to_numpy()
            row = np.flatnonzero(column)
            rows.append(row.astype(np.int32))
            values.append(column[row].astype(np.float32))
            ends.append(ends[-1] + len(row))
    entries = [np.concatenate(x) if x else np.empty(0, t) for x, t in ((values, np.float32), (rows, np.int32))]
    X = csc_matrix((*entries, ends), (source.metadata.num_rows, len(names))).tocsr()
    # How pandas would name them. Names can have several levels, such as direction and label
    columns = source.schema_arrow.empty_table().select(names).to_pandas().columns.to_frame(index=False)
    if columns.shape[1] == 1:
        columns.columns = ["label"]
    return as_features(Features(X, columns), None, n)


def _no_ids(names) -> list:
    ends = {0, len(names) - 1}
    return [name for i, name in enumerate(names) if not (i in ends and name in ("id", "index", ID))]
