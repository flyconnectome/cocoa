import os
import clio
import hashlib
import logging
import requests

import numpy as np
import pandas as pd
import datetime as dt
import neuprint as neu
import seaserpent as ss
import caveclient as cc

from pathlib import Path
from fafbseg import flywire
from urllib.parse import urlparse
from functools import lru_cache
from contextlib import contextmanager

CACHE_DIR = "~/.cocoa/cache/"
# Side annotations for neurons on the midline
MIDLINE_SIDES = ("center", "C", "M")
FLYWIRE_ANNOT_URL = "https://github.com/flyconnectome/flywire_annotations/raw/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv"
HEMIBRAIN_ANNOT_URL = "https://github.com/flyconnectome/flywire_annotations/raw/main/supplemental_files/Supplemental_file5_hemibrain_meta.csv"
ANNOT_REPO_URL = "https://api.github.com/repos/flyconnectome/flywire_annotations"
BANC_CAVE_TABLE = "codex_annotations"
BANC_CAVE_DATASTACK = "brain_and_nerve_cord_public"


MCNS_BAD_TYPES = (
    "",
    " ",
    "Lamina_R1-R6",
    "Descending",
    "KC",
    "ER",
    "LC",
    "PB",
    "Ascending Interneuron",
    "Delta",
    "P1_L candidate",
    "P1",
    "LT",
    "mAL",
    "MeMe",
    "Mi",
    "ML",
    "FB",
    "Dm",
    "DNp",
    "FC",
    "FS",
    "OL",
    "T",
    "Y",
    "TuBu",
)

FLYWIRE_BAD_TYPES = (
    "mAL",
    "mAL1,mAL2A,mAL2B,mAL3A,mAL3B,mAL4,mAL5A,mAL5B,mAL6",
    "",
    " ",
)

FLYWIRE_LIVE_COLUMNS = [
    "flow",
    "root_id",
    "supervoxel_id",
    "super_class",
    "cell_class",
    "supertype",
    "cell_type",
    "hemibrain_type",
    "malecns_type",
    "ito_lee_hemilineage",
    "side",
    "nerve",
    "status",
    "dimorphism",
    "top_nt",
    "top_nt_conf",
    "matching_notes",
    "synonyms",
]

BANC_LIVE_COLUMNS = [
    "root_id",
    "supervoxel_id",
    "superclass",
    "class",
    "type",
    "hemilineage",
    "side",
    "region",
]

HEMIBRAIN_LIVE_COLUMNS = [
    "bodyId",
    "super_class",
    "cell_class",
    "type",
    "instance",
    "side",
    "morphology_type",
    "cellBodyFiber",
    "ito_lee_hemilineage",
]

CLIO_MCNS_DATASET = "CNS"
CLIO_MANC_DATASET = "VNC"  # 'VNC' is the production dataset

NEUPRINT_URL = "https://neuprint.janelia.org"
NEUPRINT_MCNS_DATASET = "male-cns:latest"


def download_cache_file(url, force_reload=False, verbose=True):
    """Load file from URL and cache locally.

    Parameters
    ----------
    url :           str
                    URL to file.
    force_reload :  bool
                    If True, will force downloading file again even if it
                    already exists locally.
    verbose :       bool

    Returns
    -------
    path :          pathlib.Path
                    Path to the locally stored file.

    """
    if not isinstance(url, str):
        raise TypeError(f"Expected `url` of type str, got {type(url)}")

    fp = _url_to_cache_path(url)

    if not fp.exists() or force_reload:
        if verbose:
            parsed = urlparse(url)
            print(f"Caching {fp.name} from {parsed.netloc}... ", end="", flush=True)
        r = requests.get(url, allow_redirects=True)
        r.raise_for_status()
        content_type = r.headers.get("content-type", "").lower()
        is_text = "text" in content_type or "html" in content_type
        mode = "w" if is_text else "wb"
        with open(fp, mode) as f:
            if is_text:
                f.write(r.text)
            else:
                f.write(r.content)
        if verbose:
            print("Done.")
    return fp


def download_cache_cave_table(
    table, client, materialization, force_reload=False, chunked=False, verbose=True
):
    """Load cave table and cache locally.

    Parameters
    ----------
    table :         str
                    Name of the table in cave to load.
    client :        caveclient.CAVEclient
                    Client to use.
    materialization : int
                    Which materialization to use when fetching data.
    force_reload :  bool
                    If True, will force downloading file again even if it
                    already exists locally.
    chunked :       bool
                    If True, will fetch the table in chunks. Use this for big
                    tables that fail to load in one go.
    verbose :       bool

    Returns
    -------
    path :          pathlib.Path
                    Path to the locally stored file.

    """
    available_tables = client.materialize.get_tables()
    if table not in available_tables:
        raise ValueError(
            f"Table '{table}' not found in cave. Available tables: {available_tables}"
        )

    available_mats = client.materialize.get_versions()
    if materialization not in available_mats:
        raise ValueError(
            f"Materialization '{materialization}' not found in cave. Available materializations: {available_mats}"
        )

    # Get last modified timestamp
    meta = client.materialize.get_table_metadata(table)
    last_modified_hash = hashlib.sha256(
        meta["last_modified"].encode("utf-8")
    ).hexdigest()[:10]

    # N.B. "v2" invalidates files from the old offset paging, which could
    # contain duplicated rows (and miss others)
    cache_name = f"{table}_{materialization}_{last_modified_hash}_v2.feather"
    fp = _cache_dir() / cache_name

    if not fp.exists() or force_reload:
        if verbose:
            print(
                f"Caching {table} (materialization: {materialization}; hash: {last_modified_hash})... ",
                end="",
                flush=True,
            )
        if not chunked:
            data = client.materialize.query_table(
                table, materialization_version=materialization
            )
        else:
            data = query_table_chunked(
                client, table, materialization, verbose=verbose
            )
        data.to_feather(fp)
        if verbose:
            print("Done.")
    return fp


class CaveQueryTruncatedError(RuntimeError):
    """Raised when the CAVE server truncated a query result."""


class _WarningCollector(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@contextmanager
def _check_cave_truncation():
    """Raise if the CAVE server truncated a query made inside this context.

    The server caps the number of rows returned per query and only signals
    this via a "Limited query to N rows" warning header, which caveclient
    merely logs. We capture that log message and turn it into an error.
    """
    logger = logging.getLogger("caveclient.base")
    collector = _WarningCollector()
    logger.addHandler(collector)
    try:
        yield
    finally:
        logger.removeHandler(collector)
    truncated = [m for m in collector.messages if "limited query" in m.lower()]
    if truncated:
        raise CaveQueryTruncatedError(truncated[0])


def _max_annotation_id(client, table, materialization, resolution):
    """Find an upper bound for the annotation IDs in `table`.

    Returns `hi` such that no annotation has an ID >= `hi` and (unless the table
    is empty) some annotation has an ID >= `hi - resolution`. Uses cheap
    `limit=1` probes: doubling until we overshoot, then bisecting.
    """

    def exists(x):
        return (
            len(
                client.materialize.query_table(
                    table,
                    materialization_version=materialization,
                    filter_greater_equal_dict={"id": x},
                    limit=1,
                    log_warning=False,  # suppresses the "Limited query to 1 rows" warning
                )
            )
            > 0
        )

    lo, hi = 0, resolution
    while exists(hi):
        lo, hi = hi, hi * 2
        # Safeguard against e.g. a server that ignores the ID filter
        if hi > 2**63:
            raise ValueError(f"Unable to determine the largest annotation ID in {table}")
    while hi - lo > resolution:
        mid = (lo + hi) // 2
        if exists(mid):
            lo = mid
        else:
            hi = mid
    return hi


def query_table_chunked(client, table, materialization, chunk_size=100_000, verbose=True):
    """Query a cave table in chunks and return a concatenated DataFrame.

    N.B. we page through windows of annotation IDs rather than via offset/limit:
    the server doesn't guarantee a stable row order between queries, so offset
    paging can return some rows twice and miss others entirely.

    Parameters
    ----------
    client :        caveclient.CAVEclient
                    Client to use.
    table :         str
                    Name of the table in cave to load.
    materialization : int
                    Which materialization to use when fetching data.
    chunk_size :    int
                    Width of the annotation ID window fetched per query. Must
                    not exceed the server's row limit per query.
    verbose :       bool

    Returns
    -------
    df :            pd.DataFrame
                    Concatenated DataFrame with all rows from the table.

    """
    # Get total number of rows in the table (at the requested materialization)
    total_rows = client.materialize.get_annotation_count(table, version=materialization)
    if verbose:
        print(f"Total rows in {table}: {total_rows:,}")

    # N.B. annotation IDs are unique but not contiguous -> find the largest ID
    # so we know which ID windows to fetch
    max_id = _max_annotation_id(client, table, materialization, resolution=chunk_size)

    dfs, n_rows = [], 0
    for start in range(0, max_id, chunk_size):
        if verbose:
            print(
                f"Fetching IDs {start:,} to {start + chunk_size:,} "
                f"({n_rows:,} / {total_rows:,} rows)... ",
                end="",
                flush=True,
            )
        with _check_cave_truncation():
            chunk_df = client.materialize.query_table(
                table,
                materialization_version=materialization,
                filter_greater_equal_dict={"id": start},
                filter_less_dict={"id": start + chunk_size},
            )
        if verbose:
            print("Done.")
        n_rows += len(chunk_df)
        dfs.append(chunk_df)

    data = pd.concat(dfs, ignore_index=True)
    if len(data) != total_rows:
        print(
            f"Warning: expected {total_rows:,} rows in {table} but fetched {len(data):,}."
        )

    return data


def _url_to_cache_path(url):
    """Convert URL to cache path."""
    parsed = urlparse(url)
    basename = Path(parsed.path).name or parsed.netloc or "download"
    hash_suffix = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
    stem, suffix = Path(basename).stem, Path(basename).suffix
    cache_name = f"{stem}_{hash_suffix}{suffix}"
    return _cache_dir() / cache_name


def _cache_dir():
    """Return the (existing) cache directory."""
    cache_dir = Path(CACHE_DIR).expanduser().absolute()
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


@lru_cache
def _load_static_flywire_annotations(mat=None, force_reload=False):
    """Download and cache FlyWire annotations from Github repo."""
    print(
        f"Loading FlyWire annotations for materialization '{mat}'... ",
        end="",
        flush=True,
    )
    fp = _url_to_cache_path(FLYWIRE_ANNOT_URL)

    # If file already exists, check if we need to refresh the cache
    if fp.exists():
        r = requests.get(ANNOT_REPO_URL)
        try:
            r.raise_for_status()
        except BaseException:
            print("Failed to check annotation repo for FlyWire annotation updates")
        # Last time anything was committed to the repo
        if "pushed_at" in r.json():
            last_upd = dt.datetime.fromisoformat(r.json()["pushed_at"][:-1])
            # Last time the local file was modified
            last_mod = dt.datetime.fromtimestamp(fp.stat().st_mtime)
            if last_mod < last_upd:
                force_reload = True

    if fp.exists() and not force_reload:
        print("Reading cached copy... ", end="", flush=True)
    else:
        print("Downloading latest version... ", end="", flush=True)

    fp = download_cache_file(
        FLYWIRE_ANNOT_URL, force_reload=force_reload, verbose=False
    )
    table = pd.read_csv(fp, sep="\t", low_memory=False).astype(
        {"root_id": np.int64, "supervoxel_id": np.int64}
    )

    col = f"root_{mat}" if mat not in ("live", "current") else "root_id"

    if mat in ("live", "current") or col not in table.columns:
        if col not in table.columns:
            table[col] = table.root_id

        if mat in ("live", "current"):
            timestamp = None
        else:
            timestamp = f"mat_{mat}"

        to_update = ~flywire.is_latest_root(
            table[col], timestamp=timestamp, progress=False
        )

        table.loc[to_update, col] = flywire.supervoxels_to_roots(
            table.supervoxel_id.values[to_update], timestamp=timestamp, progress=False
        )

        # Save the updated root IDs
        table.to_csv(fp, sep="\t", index=False)

        # Make sure we have a column called `root_id` with the correct values
        if col != "root_id":
            table["root_id"] = table[col]
            table.drop(col, axis=1, inplace=True)

    print("Done.")
    return table


@lru_cache
def _load_live_flywire_annotations(mat=None):
    """Load live FlyWire annotations from SeaTable."""
    print(
        f"Caching live FlyWire annotations for materialization '{mat}'... ",
        end="",
        flush=True,
    )
    info = _get_flywire_table(which="info")
    optic = _get_flywire_table(which="optic")
    cols = FLYWIRE_LIVE_COLUMNS.copy()
    if mat == 783:
        cols.remove("root_id")
        for c in ["root_783", "release_783"]:
            if c not in cols:
                cols += [c]
    table = (
        pd.concat(
            (
                info.loc[info.flow.notnull(), cols],
                optic.loc[optic.flow.notnull(), cols],
            ),
            axis=0,
        )
        .rename({"root_783": "root_id"}, axis=1)
        .astype({c: np.int64 for c in ["root_id", "supervoxel_id"]})
    )

    # Keep only neurons
    table = table[table.flow.notnull()]

    # Drop duplicates
    # First drop those that are marked as duplicates
    table = table[
        ~(
            table.status.isin(["duplicate", "bad_nucleus"])
            & table.root_id.duplicated(keep=False)
        )
    ]
    # Then drop unmarked duplicates
    table = table.drop_duplicates(subset=["root_id"]).copy()

    # Clear all statuses other than the outliers
    table.loc[~table.status.str.contains("outlier"), "status"] = None

    if mat == 783:
        table = table[table.root_id.notnull()].copy()
    elif mat not in ("live", "current", None):
        timestamp = f"mat_{mat}"
        to_update = ~flywire.is_latest_root(
            table.root_id, timestamp=timestamp, progress=False
        )
        table.loc[to_update, "root_id"] = flywire.supervoxels_to_roots(
            table.supervoxel_id.values[to_update], timestamp=timestamp, progress=False
        )
    print("Done.")

    return table


@lru_cache
def _load_live_banc_annotations(mat=None):
    """Load live BANC annotations from SeaTable."""
    print(
        f"Caching live BANC annotations for materialization '{mat}'... ",
        end="",
        flush=True,
    )
    main = _get_banc_table()
    cols = BANC_LIVE_COLUMNS.copy()

    if f"root_{mat}" in main.columns:
        cols.remove("root_id")
        cols += [f"root_{mat}"]
    table = main.loc[:, cols].rename({f"root_{mat}": "root_id"}, axis=1)

    # Neurons may not exist at the given materialization
    table = table[table.root_id.notnull()]
    table = table.astype({"root_id": np.int64, "supervoxel_id": np.int64})

    # Drop duplicates (make sure to keep those rows with more annotations)
    srt = np.argsort(table.notnull().sum(axis=1).values)[::-1]
    table = table.iloc[srt].drop_duplicates(subset=["root_id"]).copy()

    # If we don't have roots for the requested materialization, update them
    if f"root_{mat}" not in main.columns and mat not in ("live", "current", None):
        client = _get_cave_client(BANC_CAVE_DATASTACK)
        timestamp = client.materialize.get_version_metadata(int(mat))["time_stamp"]
        to_update = ~client.chunkedgraph.is_latest_roots(
            table.root_id.values, timestamp=timestamp
        )
        table.loc[to_update, "root_id"] = client.chunkedgraph.get_roots(
            table.supervoxel_id.values[to_update], timestamp=timestamp
        )
    print("Done.")

    return table


@lru_cache
def _load_cave_banc_annotations(mat=None, with_locations=False):
    """Load BANC annotations from CAVE."""
    # This file is in long format: one row per (neuron, classification system)
    fp = download_cache_cave_table(
        table=BANC_CAVE_TABLE,
        client=_get_cave_client(BANC_CAVE_DATASTACK),
        chunked=True,  # this is a big table that frequently fails to load in one go
        materialization=mat,
    )
    columns = ["pt_root_id", "pt_supervoxel_id", "classification_system", "cell_type"]
    if with_locations:
        columns.append("pt_position")
    columns.append("id")
    data = pd.read_feather(fp, columns=columns)

    # N.B. some neurons have multiple annotations for the same classification
    # system -> sort by annotation ID so that the most recent one wins
    data = data.sort_values("id")
    neurons = data.drop_duplicates("pt_root_id", keep="last")
    ann = pd.DataFrame(
        {
            "root_id": neurons.pt_root_id.values,
            "supervoxel_id": neurons.pt_supervoxel_id.values,
        }
    )
    if with_locations:
        locs = np.vstack(neurons.pt_position.values)
        ann["loc_x"] = locs[:, 0]
        ann["loc_y"] = locs[:, 1]
        ann["loc_z"] = locs[:, 2]

    # Pivot to wide format: one column per classification system
    cols = ["super_class", "class", "cell_type", "hemilineage", "side", "region"]
    labels = (
        data.drop_duplicates(["pt_root_id", "classification_system"], keep="last")
        .pivot(index="pt_root_id", columns="classification_system", values="cell_type")
        .reindex(columns=cols)
    )
    ann = ann.join(labels, on="root_id")

    # Align with the format of the flytable annotations
    ann = ann.rename({"cell_type": "type", "super_class": "superclass"}, axis=1)

    return ann


@lru_cache
def _get_flywire_table(which="info"):
    """Initialize connection to annotation table."""
    if which == "info":
        return ss.Table("info", base="main", read_only=True)
    elif which in ("optic", "optic_lobes"):
        return ss.Table("optic", base="optic_lobes", read_only=True)
    else:
        raise ValueError(f"Unknown table {which}")


@lru_cache
def _get_banc_table():
    """Initialize connection to BANC annotation table."""
    return ss.Table("banc_meta", base="banc_meta", server="https://cloud.seatable.io/", read_only=True)


@lru_cache
def _load_static_hemibrain_annotations(force_reload=False):
    """Download and cache hemibrain annotations from Github repo."""
    print(
        "Caching hemibrain annotations... ",
        end="",
        flush=True,
    )
    fp = _url_to_cache_path(HEMIBRAIN_ANNOT_URL)

    # If file already exists, check if we need to refresh the cache
    if fp.exists():
        r = requests.get(ANNOT_REPO_URL)
        try:
            r.raise_for_status()
        except BaseException:
            print("Failed to check annotation repo for hemibrain annotation updates")
        # Last time anything was committed to the repo
        if "pushed_at" in r.json():
            last_upd = dt.datetime.fromisoformat(r.json()["pushed_at"][:-1])
            # Last time the local file was modified
            last_mod = dt.datetime.fromtimestamp(fp.stat().st_mtime)
            if last_mod < last_upd:
                force_reload = True

    fp = download_cache_file(
        HEMIBRAIN_ANNOT_URL, force_reload=force_reload, verbose=False
    )
    table = pd.read_csv(fp)
    print("Done.")
    return table


@lru_cache
def _load_live_hemibrain_annotations():
    """Load live hemibrain annotations from SeaTable."""
    print(
        "Caching live hemibrain annotations... ",
        end="",
        flush=True,
    )

    table = ss.Table("hb_info", "hemibrain")[HEMIBRAIN_LIVE_COLUMNS]
    print("Done.")

    return table


@lru_cache
def _get_hemibrain_meta(live=False):
    if live:
        meta = _load_live_hemibrain_annotations()
    else:
        meta = _load_static_hemibrain_annotations()
    return meta.astype({"bodyId": np.int64})


@lru_cache
def _get_mcns_meta(source):
    assert isinstance(source, str)
    if source.startswith("clio"):
        if "/" in source:
            dataset = source.split("/")[-1]
        else:
            dataset = CLIO_MCNS_DATASET
        client = _get_clio_client(dataset=dataset)
        return _align_columns(clio.fetch_annotations(None, client=client))
    elif source.startswith("neuprint"):
        if "/" in source:
            if source.count("/") != 1:
                raise ValueError(
                    f"Invalid neuPrint source '{source}'. Expected format 'server/dataset' or 'server/dataset:version'."
                )
            server, dataset = source.split("/")
            if not server.startswith("http"):
                server = f"https://{server}"
            if not server.endswith(".janelia.org"):
                server += ".janelia.org"
        else:
            server = NEUPRINT_URL
            dataset = NEUPRINT_MCNS_DATASET

        dataset = _parse_neuprint_dataset(dataset, server=server)
        client = _get_neuprint_mcns_client(dataset=dataset, server=server)
        return neu.fetch_neurons(
            neu.NeuronCriteria(client=client),
            omit_rois=True,
            client=client,
        )
    else:
        raise ValueError(f"Unknown male CNS source: {source}. ")


@lru_cache
def _get_manc_meta(source, server=None):
    assert source in ("clio", "neuprint")
    if source == "clio":
        client = _get_clio_client(CLIO_MANC_DATASET)
        return _align_columns(clio.fetch_annotations(None, client=client))
    else:
        client = _get_neuprint_manc_client(server=server)
        return neu.fetch_neurons(
            neu.NeuronCriteria(client=client),
            omit_rois=True,
            client=client,
        )


@lru_cache
def _get_neuprint_datasets(server=None):
    """Get available neuPrint datasets."""
    token = os.environ.get("NEUPRINT_APPLICATION_CREDENTIALS")
    headers = {"Authorization": f"Bearer {token}"}
    server = server or NEUPRINT_URL
    r = requests.get(f"{server}/api/dbmeta/datasets", headers=headers)
    r.raise_for_status()
    return list(r.json())


@lru_cache
def _parse_neuprint_dataset(dataset, server=None):
    """Find neuPrint dataset and version.

    Parameters
    ----------
    dataset :   str
                Can be just a name (e.g. "male-cns") in which case we will find the latest version,
                or "name:version" (e.g. "male-cns:v0.9") or "name:latest".

    """
    if ":" in dataset:
        dataset, version = dataset.split(":")
    else:
        dataset, version = dataset, "latest"

    available = _get_neuprint_datasets(server=server)
    versions = [d.split(":")[-1] for d in available if d.startswith(dataset)]
    if not versions:
        raise ValueError(
            f"No neuPrint dataset matching '{dataset}' found among the available neuPrint datasets: {available}"
        )

    if version == "latest":
        try:
            versions_srt = _semantic_version_sort(versions)
        except BaseException:
            print(
                f"Failed to parse semantic versions for dataset '{dataset}': {versions}.\nFalling back to lexicographic sorting."
            )
            versions_srt = sorted(versions)
        version = versions_srt[-1]
        print(f"Using latest version of dataset '{dataset}': {version}")
    elif version not in versions:
        raise ValueError(
            f"Dataset {dataset} does not have version '{version}'. Available versions: {versions}"
        )

    return f"{dataset}:{version}"


def _semantic_version_sort(versions):
    """Sort versions in the format v0.9, v0.13, v1.0."""

    def version_key(v):
        return [int(x) for x in v.lstrip("v").split(".")]

    return sorted(versions, key=version_key)


@lru_cache
def _get_neuprint_hemibrain_client(version="1.2.1", server=None):
    version = version[1:] if version.startswith("v") else version
    return neu.Client(dataset=f"hemibrain:v{version}", server=server or NEUPRINT_URL)


@lru_cache
def _get_neuprint_mcns_client(dataset, server=None):
    dataset = _parse_neuprint_dataset(dataset, server=server)
    return neu.Client(dataset=dataset, server=server or NEUPRINT_URL)


@lru_cache
def _get_neuprint_manc_client(version="1.2.1", server=None):
    version = version[1:] if version.startswith("v") else version
    return neu.Client(dataset=f"manc:v{version}", server=server or NEUPRINT_URL)


@lru_cache
def _get_clio_client(dataset):
    return clio.Client(dataset=dataset)


@lru_cache
def _get_cave_client(dataset):
    return cc.CAVEclient(datastack_name=dataset)


@lru_cache
def _get_fw_types(mat, add_side=False, live=False, exclude_bad_types=True):
    """Fetch types from `info`.

    - cached
    - uses `cell_type` first and then falls back to `hemibrain_type`;
      if available, will also use `malecns_type`.
    - maps to given materialization version

    """
    if not live:
        table = _load_static_flywire_annotations(mat=mat)
    else:
        table = _load_live_flywire_annotations(mat=mat)

    # Do not modify the original table
    table = table.copy()

    type_cols = ("cell_type", "malecns_type", "hemibrain_type")

    # Sanitize type columns
    if exclude_bad_types:
        for col in type_cols:
            if col not in table.columns:
                continue
            table.loc[table[col].isin(FLYWIRE_BAD_TYPES), col] = None

    # Backfill types
    table["type"] = None
    for col in type_cols:
        if col in table.columns:
            table["type"] = table["type"].fillna(table[col])
    typed = table[table.type.notnull()]

    if add_side:
        typed = typed.copy()  # Avoid SettingWithCopyWarnings
        # Add side to type
        typed["type"] = [
            f"{t}_{s}" for t, s in zip(typed.type.values, typed.side.values)
        ]

    return typed.set_index("root_id").type.to_dict()


@lru_cache
def _get_hemibrain_types(add_side=False, use_morphology_type=False, live=False):
    """Fetch hemibrain types from flytable."""
    meta = _get_hemibrain_meta(live=live)
    meta["bodyId"] = meta.bodyId.astype(int)

    # Overwrite cell type
    if use_morphology_type and "morphology_type" in meta.columns:
        meta = meta.copy()
        meta["type"] = meta.morphology_type

    # Drop untyped
    meta = meta[meta.type.notnull()]

    if add_side:
        meta["type"] = [f"{t}_{s}" for t, s in zip(meta.type.values, meta.side.values)]
    return meta.set_index("bodyId").type.to_dict()


@lru_cache
def _get_mcns_types(
    add_side=False,
    backfill_types=False,
    exclude_bad_types=True,
    source="clio",
):
    """Fetch male CNS types from /neuPrint.

    Parameters
    ----------
    add_side :      bool
                    If True, will add soma side to the type.
    backfill_types : list, optional
                    List of columns to backfill types from.
    exclude_bad_types : bool
                    If True, will exclude known bad types.
    source :        "clio" | "neuprint"
                    Source of the annotations.

    """
    print(f"Caching male CNS `type` annotations from {source}... ", end="", flush=True)

    # This function makes sure that columns have the same name regardless of source
    # N.B. copy because we modify the (cached!) meta below
    meta = _get_mcns_meta(source=source).copy()

    # Drop some known bad types
    if exclude_bad_types:
        meta.loc[meta.type.isin(MCNS_BAD_TYPES), "type"] = None

    if backfill_types:
        _backfill_types(meta, backfill_types)

    # Drop untyped
    meta = meta[meta.type.notnull()]

    if add_side:
        meta["type"] = [
            f"{t}_{s}" for t, s in zip(meta.type.values, meta.soma_side.values)
        ]
    print("Done.")
    return meta.set_index("bodyId").type.to_dict()


@lru_cache
def _get_manc_types(
    add_side=False,
    backfill_types=False,
    source="clio",
):
    """Fetch maleVNC types from clio/neuPrint.

    Parameters
    ----------
    add_side :      bool
                    If True, will add soma side to the type.
    backfill_types : list, optional
                    List of columns to backfill types from.
    source :        "clio" | "neuprint"
                    Source of the annotations.

    """
    assert source in (
        "clio",
        "neuprint",
    ), f'`source` must be clio or neuprint, got "{source}"'
    print(f"Caching male VNC `type` annotations from {source}... ", end="", flush=True)

    # This function makes sure that columns have the same name regardless of source
    # N.B. copy because we modify the (cached!) meta below
    meta = _get_manc_meta(source=source).copy()

    if backfill_types:
        _backfill_types(meta, backfill_types, prefix="manc")

    # Drop untyped
    meta = meta[meta.type.notnull()]

    if add_side:
        meta["type"] = [
            f"{t}_{s}" for t, s in zip(meta.type.values, meta.soma_side.values)
        ]
    print("Done.")
    return meta.set_index("bodyId").type.to_dict()


def _align_columns(df):
    """
    Align columns between different data sources:

     1. Drop empty strings (from e.g. `type` column)
     2. Turn column names from snake_case to camelCase
    """
    new_col_names = {}
    for c in df.columns:
        df[c] = df[c].replace("", np.nan).replace(" ", np.nan)
        if "_" in c:
            new_col_names[c] = "".join(
                [w.capitalize() if i > 0 else w for i, w in enumerate(c.split("_"))]
            )

    # Rename columns
    new_col_names["bodyid"] = "bodyId"

    return df.rename(
        new_col_names,
        axis=1,
    )


def _split_compound(label, strict=False):
    """Split a compound label such as "PS008,PS009" into its parts.

    If `strict`, a dataset prefix (e.g. "flywire:" in "flywire:PS008,PS009") is
    applied to every part, not just the first.
    """
    parts = [p.strip() for p in label.split(",")]
    if strict and ":" in parts[0]:
        prefix = parts[0].split(":")[0] + ":"
        parts = [p if p.startswith(prefix) else prefix + p for p in parts]
    return parts


def _add_compound_edges(G, labels, col, strict=False):
    """Connect compound labels (e.g. "PS008,PS009") to their parts in label graph `G`.

    Labels where any part is a single letter (e.g. "P1_17a,b") are not split.
    """
    for c, count in zip(*np.unique(labels, return_counts=True)):
        if any(len(s.strip()) == 1 for s in c.split(",")):
            continue
        c = c.strip()
        for part in _split_compound(c, strict):
            G.add_edge(c, part, weight=count)
            G.edges[c, part][col] = True


def _combine_directions(us, ds, aggregate=True):
    """Combine up- and downstream edge lists (either may be None).

    If `aggregate`, each direction is summed by pre/post(/roi) first: after IDs
    have been replaced by types, different partners of the same type produce
    identical rows that must be summed rather than de-duplicated.
    N.B. edges between query neurons show up in both directions.
    """
    parts = [e for e in (us, ds) if e is not None]
    if not parts:
        raise ValueError("`upstream` and `downstream` must not both be False")
    if aggregate:
        cols = [c for c in ["pre", "post", "roi"] if c in parts[0].columns]
        parts = [e.groupby(cols, as_index=False).weight.sum() for e in parts]
    return pd.concat(parts, axis=0).drop_duplicates()


def _group_instance_labels(meta, prefix):
    """Turn `group` and numeric `instance` annotations into labels.

    `group` is the body ID of one of the neurons in that group (e.g. 10063) and
    numeric instances look like "{bodyId}_L". Both are turned into labels such as
    "{prefix}_group_10063" / "{prefix}_instance_10063". Since the identity neuron
    often doesn't carry the annotation itself, it is added manually.

    Returns
    -------
    groups, instances : dict
                    `{bodyId: label}` (empty if the column doesn't exist).

    """
    groups, instances = {}, {}
    if "group" in meta.columns:
        groups = (
            meta[meta.group.notnull()]
            .set_index("bodyId")["group"]
            .astype(int)
            .astype(str)
            .to_dict()
        )

    if "instance" in meta.columns:
        # Instance is a bit of a mixed bag: we can get things like `{bodyID}_L`
        # or `({type})_L`, where the latter is a tentative type which we ignore
        num_inst = meta.instance.str.extract("^([0-9]+)_[LRM]$")[0]
        num_inst.index = meta.bodyId.values
        instances = num_inst[num_inst.notnull()].to_dict()

    def to_labels(d, kind):
        # Also add the identity neuron (i.e. {group: group})
        d = {**d, **{int(v): v for v in d.values()}}
        return {k: f"{prefix}_{kind}_{v}" for k, v in d.items()}

    return to_labels(groups, "group"), to_labels(instances, "instance")


def _backfill_types(meta, backfill_types, prefix="mcns"):
    """Backfill types from other columns.

    N.B. `group` and numeric `instance` values are turned into labels via
    `_group_instance_labels` - the same naming the label graphs use.
    """
    groups, instances = _group_instance_labels(meta, prefix)
    for col in backfill_types:
        # Map column to the correct column in the annotation
        col = _find_column(col, meta)
        if not col:
            continue

        if col in ("group", "instance"):
            labels = {"group": groups, "instance": instances}[col]
            miss = meta.type.isnull()
            meta.loc[miss, "type"] = meta.loc[miss, "bodyId"].map(labels)

        meta["type"] = meta.type.fillna(meta[col])


@lru_cache
def _get_fw_sides(mat, live=False):
    """Fetch side annotations for Flywire."""
    if not live:
        sides = _load_static_flywire_annotations(mat=mat)
    else:
        sides = _load_live_flywire_annotations(mat=mat)

    return sides.set_index("root_id").side.to_dict()


@lru_cache
def _get_hb_sides(live=False):
    """Fetch hemibrain sides from flytable."""
    meta = _get_hemibrain_meta(live=live)
    meta["bodyId"] = meta.bodyId.astype(int)

    # Drop neurons without a side
    meta = meta[meta.side.notnull()]

    return meta.set_index("bodyId").side.to_dict()


@lru_cache
def _get_mcns_sides(source="clio", backfill_from_root=True):
    """Fetch male CNS sides."""
    meta = _get_mcns_meta(source=source).rename(
        {"soma_side": "side", "somaSide": "side", "bodyid": "bodyId"}, axis=1
    )

    if backfill_from_root and "rootSide" in meta.columns:
        meta["side"] = meta.side.fillna(meta.rootSide)

    # Drop neurons without a side
    meta = meta[meta.side.notnull()]

    return meta.set_index("bodyId").side.to_dict()


@lru_cache
def _get_manc_sides(source="clio", backfill_from_root=True):
    """Fetch male VNC sides."""
    meta = _get_manc_meta(source=source).rename(
        {"soma_side": "side", "somaSide": "side", "bodyid": "bodyId"}, axis=1
    )

    if backfill_from_root and "rootSide" in meta.columns:
        meta["side"] = meta.side.fillna(meta.rootSide)

    # Drop neurons without a side
    meta = meta[meta.side.notnull()]

    return meta.set_index("bodyId").side.to_dict()


def _is_int(x):
    """Check if `x` is integer."""
    try:
        int(x)
        return True
    except BaseException:
        return False


def _add_types(
    edges,
    types,
    col,
    drop_untyped=False,
    sides=None,
    sides_rel=False,
    expand_morphology_types=False,
    ignore_cn_types=False,
    inplace=True,
):
    """Add types to edge list.

    Parameters
    ----------
    edges :     pd.DataFrame
                Edge list. Must contains columns 'pre', 'post' and 'weight'.
    types :     dict
                Dictionary mapping ID -> type.
    col :       'pre' | 'post' | tuple thereof
                Which column(s) to modify.
    expand_morphology_types : bool
                If True, will expand morphology types into connectivity types
                (e.g. "AVLP524" -> "AVLP524_a,AVLP524_b"). This makes aligning
                with the hemibrain much easier.
    ignore_cn_type :  bool
                If True, will collapse connectivity types.
    sides :     dict, optional
                Dictionary mapping ID -> side (left/right/center).
                If provided, will add side to type - e.g. as "SAD003_right".
    sides_rel : bool
                If True, will record `side` relative to the other neuron, i.e.
                e.g. as "SAD003_ipsi" or "SAD003_contra". If either neuron is on
                the midline (or has no side), the plain type is used.

    Returns
    -------
    edges

    """
    cols = [col] if isinstance(col, str) else list(col)
    assert all(c in ("pre", "post") for c in cols)

    # This removes the connectivity suffixes
    if ignore_cn_types:
        types = _collapse_connectivity_types(types)

    # Turn morphology types into connectivity compound types
    if expand_morphology_types:
        keys, values = list(types.keys()), list(types.values())
        types = dict(zip(keys, _morphology_to_connectivity_types(values)))

    if not inplace:
        edges = edges.copy()

    # Sides of the *original* IDs (relative sides need both ends of the edge)
    if sides:
        side_of = {c: edges[c].map(sides) for c in (("pre", "post") if sides_rel else cols)}

    # Work out the new labels for all columns before replacing any of them
    new_labels = {}
    for c in cols:
        labels = edges[c].map(types)
        has_type = labels.notnull()

        if sides:
            side = side_of[c]
            # Neurons on the midline (or without a side) don't get a side suffix
            lateral = side.notnull() & ~side.isin(MIDLINE_SIDES)

            # Make sides relative to the neuron on the other side of the edge
            if sides_rel:
                side_other = side_of[{"pre": "post", "post": "pre"}[c]]
                # Relative side is only defined if both neurons are lateral
                lateral &= side_other.notnull() & ~side_other.isin(MIDLINE_SIDES)
                side = pd.Series(
                    np.where(side == side_other, "ipsi", "contra"), index=edges.index
                )

            # Add side to the type
            to_mod = has_type & lateral
            labels = labels.astype(object)
            labels[to_mod] = labels[to_mod].astype(str) + "_" + side[to_mod].astype(str)

        new_labels[c] = (labels, has_type)

    # Replace IDs with types
    for c, (labels, has_type) in new_labels.items():
        edges[c] = edges[c].astype(object)
        edges.loc[has_type, c] = labels[has_type]

    if drop_untyped:
        keep = np.logical_and.reduce([has_type.values for _, has_type in new_labels.values()])
        edges = edges.loc[keep].copy()

    return edges


def _collapse_connectivity_types(type_dict, live=False):
    """Remove connectivity type suffixes from {ID: type} dictionary."""
    type_dict = type_dict.copy()
    hb_meta = _get_hemibrain_meta(live=live)
    cn2morph = hb_meta.set_index("type").morphology_type.to_dict()
    for k, v in type_dict.items():
        new_v = ",".join([cn2morph.get(t, t) for t in v.split(",")])
        type_dict[k] = new_v
    return type_dict


def _morphology_to_connectivity_types(x, live=False):
    """Translate morphology to connectivity types."""
    hb_meta = _get_hemibrain_meta(live=live).drop_duplicates("type")
    morph2cn = (
        hb_meta[hb_meta.morphology_type.notnull()]
        .groupby("morphology_type")
        .type.apply(lambda x: ",".join(x))
        .to_dict()
    )
    new_labels = []
    for label in x:
        if isinstance(label, str):
            new_labels.append(",".join([morph2cn.get(l, l) for l in label.split(",")]))
        else:
            new_labels.append(morph2cn.get(label, label))

    # N.B. use object dtype so that numpy doesn't turn NaNs into "nan" strings
    return np.array(new_labels, dtype=object)


def _parse_neuprint_roi(roi, client):
    """Parse Neuprint ROI string.

    This function serves two purposes:
     1. Raise an error if the ROI does not exist in the dataset.
     2. If the ROI is a super-ROI (e.g. "brain") it will get parsed into the
        "primary" ROIs that make it up.

    Parameters
    ----------
    roi :   str | list thereof
            Neuprint ROI string(s).
    client : neuprint.Client
            Neuprint client.

    Returns
    -------
    rois :  list
            List of ROIs.

    """
    if isinstance(roi, str):
        roi = [roi]

    def traverse_hierarchy(hierarchy, roi):
        """Find a given ROI among the hierarchy."""
        if hierarchy["name"] == roi:
            return hierarchy
        for sub in hierarchy.get("children", []):
            found = traverse_hierarchy(sub, roi)
            if found:
                return found
        return None

    def collect_primary_rois(hierarchy, rois=[]):
        """Collect primary ROIs from a super-ROI hierarchy."""
        if hierarchy["name"] in client.primary_rois:
            rois.append(hierarchy["name"])

        for sub in hierarchy.get("children", []):
            _ = collect_primary_rois(sub, rois)

        return rois

    rois = []
    for r in roi:
        # If this is a primary ROI, we can just add it
        if r in client.primary_rois:
            rois.append(r)
            continue

        # If it's a super-ROI, we need to parse it
        hierarchy = client.meta["roiHierarchy"]
        found = traverse_hierarchy(hierarchy, r)
        if not found:
            # This really should not happen
            raise ValueError(f"Could not find '{r}' in the ROI hierarchy.")
        rois.extend(collect_primary_rois(found))

    return rois


def _find_column(col, df):
    """Check if a column exists in a DataFrame. Accounts for both snake_case and camelCase.

    If column not present, will return `False`.
    """
    if col in df.columns:
        return col

    # Check snake_case
    if "_" in col:
        alt = "".join(
            [w.capitalize() if i > 0 else w for i, w in enumerate(col.split("_"))]
        )
        if alt in df.columns:
            return alt

    # Check camelCase
    if any([c.isupper() for c in col]):
        alt = "".join([f"_{c.lower()}" if c.isupper() else c for c in col])
        if alt in df.columns:
            return alt

    return False
