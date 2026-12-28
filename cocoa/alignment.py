"""One table for neurons of several datasets, with columns that mean the same in all of them."""

import warnings

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, vstack

from .edges import slices
from .features import Features
from .labels import as_labels
from .mapping import GraphMapper
from .neurons import Neurons
from .project import Project

__all__ = ["align"]

# Annotations that connecto gives the same names in all datasets
KNOWN = ["side", "superclass", "class", "subclass", "nt"]


def align(
    *neurons: Neurons,
    split_by: str | None = None,
    mapper: GraphMapper | pd.DataFrame | None = None,
    verbose: bool = True,
) -> Project:
    """Describe neurons by their connections to labels that all datasets share.

    Args:
        *neurons: Neurons of one or more datasets.
        split_by: An annotation, such as "side". Neurons are then compared between its values,
            too, for example left with right. Those without a value are left out.
        mapper: How to find shared labels, if the defaults of `GraphMapper` do not suit. Or the
            result: a table with the `label` of each neuron, by `dataset` and `id`.
        verbose: Say how well it went.
    """
    if not neurons:
        raise ValueError("There is nothing to align. Pass at least one `cc.Neurons(...)`.")
    if wrong := [type(n).__name__ for n in neurons if not isinstance(n, Neurons)]:
        raise TypeError(f"Expected `cc.Neurons(...)`, got {', '.join(wrong)}.")
    datasets = list(dict.fromkeys(n.dataset for n in neurons))

    mapped = mapper is not None and not isinstance(mapper, GraphMapper)
    tables = [_table(n, split_by, mapped) for n in neurons]
    table = pd.concat(tables, ignore_index=True)
    if table.duplicated(["dataset", "id"]).any():
        raise ValueError("Some neurons are in several of the sets to align. Remove one of them.")

    if not mapped:
        # Two sets of neurons from one dataset usually have the same
        labels = pd.concat([n.labels for n in neurons], ignore_index=True).drop_duplicates()
        if none := [d for d in datasets if not (labels.dataset == d).any()]:
            raise ValueError(f"There are no labels for {' and '.join(none)}, so nothing can match.")
        mapping = (mapper or GraphMapper()).map(labels)
    else:
        mapping = pd.concat([as_labels(mapper, d) for d in datasets])
        mapping = mapping[["dataset", "id", "label"]].drop_duplicates(["dataset", "id"])
    if mapping.empty:
        raise ValueError(
            f"No label is shared by {' and '.join(datasets)}. `Neurons.labels` shows what each "
            "of them has."
        )

    codes, names = pd.factorize(mapping.label, sort=True)
    blocks, totals = [], []
    for n, rows in zip(neurons, tables):
        own = (mapping.dataset == n.dataset).to_numpy()
        labelled = pd.Index(mapping.id[own])
        block, total = _count(n.edges, pd.Index(rows.id), labelled, codes[own], len(names))
        blocks.append(block)
        totals.append(total)
    X = vstack(blocks, format="csr")

    used = np.flatnonzero(X.getnnz(axis=0))
    columns = pd.DataFrame(
        {
            "direction": np.repeat(["downstream", "upstream"], len(names))[used],
            "label": np.tile(names, 2)[used],
        }
    )
    with np.errstate(invalid="ignore"):
        table["cn_frac"] = np.asarray(X.sum(axis=1)).ravel() / np.concatenate(totals)
    shared = mapping.rename(columns={"label": "shared_label"})
    table = table.merge(shared, on=["dataset", "id"], how="left")
    first = ["dataset", "id", "group", "label", "shared_label", "cn_frac"]
    table = table[first + [c for c in table if c not in first]]
    p = Project(
        table,
        {"connectivity": Features(X[:, used], columns)},
        mapping,
        meshes={n.dataset: n.meshes for n in neurons if n.meshes},
        verbose=verbose,
    )
    how = "a mapping of your own" if mapped else vars(mapper or GraphMapper())
    p._did("align", "connectivity", datasets=datasets, split_by=split_by, mapper=how)
    if verbose:
        _report(p)
    return p


def _table(neurons: Neurons, split_by, mapped: bool) -> pd.DataFrame:
    table = pd.DataFrame({"dataset": neurons.dataset, "id": neurons.ids, "group": neurons.name})
    table["label"] = None
    if neurons.has_labels or not mapped:
        labels = neurons.labels[neurons.labels.id.isin(neurons.ids)]
        table["label"] = table.id.map(labels.drop_duplicates("id").set_index("id").label)
        # What others call it, which helps to judge the results
        for vocabulary, own in labels.groupby("vocabulary"):
            if vocabulary != neurons.dataset:
                own = own.drop_duplicates("id").set_index("id").label
                table[f"label_{vocabulary}"] = table.id.map(own)
    if neurons.has_annotations:
        known = neurons.annotations.drop_duplicates("id").set_index("id")
        for column in known.columns.intersection(KNOWN):
            table[column] = table.id.map(known[column]).astype(object)
    if split_by is None:
        return table

    if split_by not in neurons.annotations:
        raise ValueError(f"The annotations of {neurons.dataset} have no column {split_by!r}.")
    values = neurons.annotations.drop_duplicates("id").set_index("id")[split_by]
    values = table.id.map(values)
    missing = values.isna()
    if missing.any():
        warnings.warn(
            f"Leaving out {missing.sum():,} of {len(table):,} neurons in {neurons.name!r} "
            f"without a {split_by}.",
            stacklevel=3,
        )
    table["group"] = f"{neurons.name}_" + values.astype(str)
    return table[~missing]


def _count(edges, ids, labelled, codes, n_labels):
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


def _report(p):
    print(f"{p!r}\nThe features cover {p.neurons.cn_frac.mean():.0%} of the neurons' synapses on average")
    if (none := (p.neurons.cn_frac.fillna(0) == 0).sum()):
        print(f"  {none:,} neurons have no partners with shared labels")
