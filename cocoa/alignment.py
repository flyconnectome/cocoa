"""One table for neurons of several datasets, with columns that mean the same in all of them."""

import warnings

import numpy as np
import pandas as pd

from scipy.sparse import vstack

from .edges import count_partners
from .features import by_direction
from .labels import as_labels
from .mapping import GraphMapper
from .neurons import Neurons
from .project import Project

__all__ = ["align"]

# Annotations that connecto gives the same names in all datasets
KNOWN = ["side", "superclass", "class", "subclass", "nt"]
# Shared labels with more types than this are worth a look
MANY_TYPES = 10


def align(
    *neurons: Neurons,
    split_by: str | None = None,
    mapper: GraphMapper | pd.DataFrame | None = None,
    verbose: bool = True,
) -> Project:
    """Find shared labels, and count the synapses of each neuron with each of them.

    Args:
        *neurons: Neurons of one or more datasets.
        split_by: An annotation field, such as "side", to split each dataset into groups. For most
            datasets, "side" effectively gives you two replicates (one per hemisphere). Neurons without a
            value are excluded.
        mapper: A `GraphMapper` with your own settings, or your own mapping as a table with the columns
            `dataset`, `id` and `label`.
        verbose: Print a summary.
    """
    table, tables, mapping, mapper = match(neurons, split_by, mapper)
    datasets = list(dict.fromkeys(table.dataset))

    codes, names = pd.factorize(mapping.label, sort=True)
    blocks, totals = [], []
    for n, rows in zip(neurons, tables):
        own = (mapping.dataset == n.dataset).to_numpy()
        labelled = pd.Index(mapping.id[own])
        block, total = count_partners(n.edges, pd.Index(rows.id), labelled, codes[own], len(names))
        blocks.append(block)
        totals.append(total)
    X = vstack(blocks, format="csr")

    with np.errstate(invalid="ignore"):
        table["cn_frac"] = np.asarray(X.sum(axis=1)).ravel() / np.concatenate(totals)
    shared = mapping.rename(columns={"label": "shared_label"})
    table = table.merge(shared, on=["dataset", "id"], how="left")
    first = ["dataset", "id", "group", "label", "shared_label", "cn_frac"]
    table = table[first + [c for c in table if c not in first]]
    meshes = {n.dataset: n._meshes for n in neurons if n._meshes}
    p = Project(
        table,
        features={"connectivity": by_direction(X, names)},
        mapping=mapping,
        info={"neuroglancer": {"source": meshes}} if meshes else {},
        verbose=verbose,
    )
    how = dict(vars(mapper)) if isinstance(mapper, GraphMapper) else "a mapping of your own"
    p._did("align", "connectivity", datasets=datasets, split_by=split_by, mapper=how)
    if verbose:
        _report(p)
        if isinstance(mapper, GraphMapper) and len(datasets) > 1:
            _report_large_labels(mapper, mapping, neurons)
    return p


def match(neurons, split_by, mapper):
    """What is known of the neurons, together and for each set, and the labels that datasets share."""
    if not neurons:
        raise ValueError("There is nothing to compare. Pass at least one `cc.Neurons(...)`.")
    if wrong := [type(n).__name__ for n in neurons if not isinstance(n, Neurons)]:
        raise TypeError(f"Expected `cc.Neurons(...)`, got {', '.join(wrong)}.")
    datasets = list(dict.fromkeys(n.dataset for n in neurons))

    if mapper is None:
        mapper = GraphMapper()
    mapped = not isinstance(mapper, GraphMapper)
    tables = []
    for n in neurons:  # not in a comprehension, which would be one more level for warnings before Python 3.12
        tables.append(_table(n, split_by, mapped))
    table = pd.concat(tables, ignore_index=True)
    if table.duplicated(["dataset", "id"]).any():
        raise ValueError("Some neurons are in several of the sets of neurons. Remove one of them.")
    if "side" in table and (left := ((table.dataset == "hemibrain") & (table.side == "left")).sum()):
        warnings.warn(
            f"{left:,} hemibrain neurons are on the left side, which is mostly missing from this dataset. "
            "To use only the right side, select neurons with `ds.ids(..., side=\"right\")`.",
            stacklevel=3,
        )

    if not mapped:
        # Two sets of neurons from one dataset usually have the same
        labels = pd.concat([n.labels for n in neurons], ignore_index=True).drop_duplicates()
        if none := [d for d in datasets if not (labels.dataset == d).any()]:
            raise ValueError(f"There are no labels for {' and '.join(none)}, so nothing can match.")
        mapping = mapper.map(labels)
    else:
        mapping = pd.concat([as_labels(mapper, d) for d in datasets])
        mapping = mapping[["dataset", "id", "label"]].drop_duplicates(["dataset", "id"])
    if mapping.empty:
        raise ValueError(
            f"No label is shared by {' and '.join(datasets)}. `Neurons.labels` shows what each "
            "of them has."
        )
    return table, tables, mapping, mapper


def _table(neurons: Neurons, split_by, mapped: bool) -> pd.DataFrame:
    table = pd.DataFrame({"dataset": neurons.dataset, "id": neurons.ids, "group": neurons.name})
    table["label"] = None
    known = None
    if neurons._has_annotations:
        try:
            known = _of(table.id, neurons.annotations)
        except Exception as e:
            if split_by is not None or not (mapped or neurons._recipe is None):
                raise
            # Good to have, but not needed if labels are the user's
            warnings.warn(f"There are no annotations for {neurons.name!r}, as this failed: {e}", stacklevel=4)
    if not mapped or ((known is not None or neurons._recipe is None) and neurons._has_labels):
        labels = neurons.labels[neurons.labels.id.isin(neurons.ids)]
        table["label"] = _of(table.id, labels).label
        # What others call it, which helps to judge the results
        for vocabulary, names in labels[~labels.own].groupby("vocabulary"):
            table[f"label_{vocabulary}"] = _of(table.id, names).label
    if known is not None:
        for column in known.columns.intersection(KNOWN):
            table[column] = known[column].astype(object)
    if split_by is None:
        return table

    if split_by not in neurons.annotations:
        raise ValueError(f"The annotations of {neurons.dataset} have no column {split_by!r}.")
    values = known[split_by]
    missing = values.isna()
    if missing.any():
        warnings.warn(
            f"Leaving out {missing.sum():,} of {len(table):,} neurons in {neurons.name!r} "
            f"without a {split_by}.",
            stacklevel=4,
        )
    table["group"] = f"{neurons.name}_" + values.astype(str)
    return table[~missing]


def _of(ids, table):
    """The rows of a table for these neurons, the first if there are several."""
    rows = table.drop_duplicates("id").set_index("id").reindex(ids)
    return rows.set_index(ids.index)


def _report(p):
    print(f"{p!r}\nThe features cover {p.neurons.cn_frac.mean():.0%} of the neurons' synapses on average")
    if (none := (p.neurons.cn_frac.fillna(0) == 0).sum()):
        print(f"  {none:,} neurons have no partners with shared labels")


def _report_large_labels(mapper, mapping, neurons):
    labels = pd.concat([n.labels for n in neurons], ignore_index=True).drop_duplicates()
    types = mapper._types_per_label(mapping, mapper._prepare(labels))  # without those that are excluded
    if len(large := types[types > MANY_TYPES]):
        some = ", ".join(f"{label} ({n:,} types)" for label, n in large.head(3).items())
        print(f"  {len(large):,} shared labels combine more than {MANY_TYPES} types of one dataset: {some}")
