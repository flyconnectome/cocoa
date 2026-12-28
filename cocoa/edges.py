"""Reading connections from files and tables, whatever their columns are called."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pads

from scipy.sparse import csr_matrix

from .ids import as_ids

__all__ = ["read_edges"]

# What published files and servers call them
NAMES = {
    "pre": ["pre", "body_pre", "bodyId_pre", "pre_root_id", "pre_pt_root_id"],
    "post": ["post", "body_post", "bodyId_post", "post_root_id", "post_pt_root_id"],
    "weight": ["weight", "syn_count", "n_syn"],
    "roi": ["roi", "neuropil"],
}
FORMATS = {".feather": "feather", ".arrow": "feather", ".parquet": "parquet", ".csv": "csv"}


def read_edges(
    source: str | Path | pd.DataFrame,
    ids: Iterable[int] | None = None,
    *,
    rois: str | Iterable[str] | None = None,
    by_roi: bool = False,
) -> pd.DataFrame:
    """Connections as a table with the columns `pre`, `post` and `weight`.

    Connections of a neuron with itself are left out, as they are nearly always mistakes in the
    reconstruction.

    Args:
        source: A table, or a file in Feather, Parquet or CSV format, which can be larger than
            the memory. Common names of columns are recognised.
        ids: Only connections from or to these neurons.
        rois: Only synapses in these neuropils. Needs a column with neuropils.
        by_roi: Keep one row per neuropil, in a column `roi`, instead of their sum.
    """
    if isinstance(source, pd.DataFrame):
        known = [c for c in source if c in sum(NAMES.values(), [])]
        table = pa.Table.from_pandas(source[known], preserve_index=False)
        data, there = pads.dataset(table), list(map(str, source.columns))
        what = "The table"
    else:
        path = Path(source).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"There is no file {path}.")
        suffix = path.with_suffix("").suffix if path.suffix == ".gz" else path.suffix
        if suffix not in FORMATS:
            raise ValueError(f"Cannot read {path.name}. Use one of: {', '.join(FORMATS)}.")
        data = pads.dataset(path, format=FORMATS[suffix])
        there = data.schema.names
        what = path.name

    found = {
        name: next((c for c in names if c in data.schema.names), None)
        for name, names in NAMES.items()
    }
    if missing := [n for n in ("pre", "post", "weight") if not found[n]]:
        raise ValueError(
            f"{what} has no column for {' and '.join(missing)}. "
            f"It has: {', '.join(there)}. Rename them to pre, post and weight."
        )
    if (rois is not None or by_roi) and not found["roi"]:
        raise ValueError(f"{what} does not say in which neuropil synapses are.")

    for n in ("pre", "post"):
        if pa.types.is_floating(data.schema.field(found[n]).type):
            raise TypeError(
                f"{what} has IDs with decimals in {found[n]}, which cannot hold large ones exactly. "
                'If some are missing, read them as "Int64".'
            )
    columns = {n: pads.field(found[n]).cast(pa.int64()) for n in ("pre", "post")}
    keep = columns["pre"] != columns["post"]
    if ids is not None:
        ids = pa.array(as_ids(ids))
        keep &= columns["pre"].isin(ids) | columns["post"].isin(ids)
    if rois is not None:
        rois = [rois] if isinstance(rois, str) else list(rois)
        keep &= pads.field(found["roi"]).isin(rois)
    columns["weight"] = pads.field(found["weight"])
    if by_roi:
        columns["roi"] = pads.field(found["roi"]).cast(pa.string())

    edges = data.to_table(columns=columns, filter=keep)
    if pc.any(pc.is_null(edges["weight"], nan_is_null=True)).as_py():
        raise ValueError(f"{what} has connections without a {found['weight']}.")
    if len(edges) and pc.min(edges["weight"]).as_py() < 0:
        raise ValueError(f"{what} has connections with a negative number of synapses.")
    if found["roi"]:
        keys = [c for c in columns if c != "weight"]
        edges = edges.group_by(keys).aggregate([("weight", "sum")])
        edges = edges.rename_columns([*keys, "weight"]).select(list(columns))
    # As in connecto. Estimates, such as of synapses that were missed, can have decimals.
    if pa.types.is_integer(edges.schema.field("weight").type):
        i = edges.schema.get_field_index("weight")
        edges = edges.set_column(i, "weight", edges["weight"].cast(pa.int32()))
    # Without a second copy of a large table. A small one could not be changed otherwise.
    small = len(edges) < 1_000_000
    edges = edges.to_pandas(split_blocks=not small, self_destruct=not small)
    return edges.copy() if small else edges


def slices(edges: pd.DataFrame, size: int = 4_000_000):
    """Parts of a table. Calculations on 100 million connections at once need a lot of memory."""
    for start in range(0, len(edges), size):
        yield edges.iloc[start : start + size]


def count_partners(edges, ids, labelled, codes, n_labels):
    """Synapses of each neuron per label of its partners, and its total number of synapses.

    `codes` has the label of each neuron in `labelled`, as a number.
    """
    X = csr_matrix((len(ids), 2 * n_labels), dtype=np.float32)
    total = np.zeros(len(ids))
    for part in slices(edges):
        for own, partner, first in (("pre", "post", 0), ("post", "pre", n_labels)):
            row = ids.get_indexer(part[own])
            mine = row >= 0
            row, weight = row[mine], part["weight"].to_numpy()[mine]
            total += np.bincount(row, weights=weight, minlength=len(ids))
            label = labelled.get_indexer(part[partner].to_numpy()[mine])
            known = label >= 0
            # Whole numbers up to 16 million are exact, and it is what the calculations use
            entries = weight[known].astype(np.float32), (row[known], first + codes[label[known]])
            X += csr_matrix(entries, X.shape)
    return X, total
