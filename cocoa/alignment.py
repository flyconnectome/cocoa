"""One table for neurons of several datasets, with columns that mean the same in all of them."""

import warnings

from dataclasses import dataclass

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack, vstack

from .labels import as_labels
from .mapping import GraphMapper
from .neurons import Neurons

__all__ = ["align", "Features", "Project"]


@dataclass(frozen=True)
class Features:
    """What neurons are compared by: one row per neuron.

    Args:
        X: A sparse matrix. For connectivity, the numbers of synapses.
        columns: What each column is. For connectivity, the `direction` of the connection and the
            `label` of the partners.
    """

    X: csr_matrix
    columns: pd.DataFrame

    def __post_init__(self):
        if self.X.shape[1] != len(self.columns):
            raise ValueError(
                f"The matrix has {self.X.shape[1]:,} columns, but {len(self.columns):,} are named."
            )

    def __repr__(self):
        rows, columns = self.X.shape
        filled = self.X.nnz / max(rows * columns, 1)
        return f"<Features: {rows:,} neurons x {columns:,} columns, {filled:.1%} filled>"


class Project:
    """Neurons, and everything that was computed for them.

    Attributes:
        neurons: One row per neuron, in the order of all results:

            - `dataset` and `id`
            - `group`: which neurons it is from, such as "malecns_left"
            - `label`: the most specific label that its own dataset has for it
            - `shared_label`: the label it shares with the other datasets
            - `cn_frac`: which fraction of its synapses the features cover
        features: What neurons are compared by, by name. `align` makes "connectivity".
        mapping: The shared labels of all neurons in the datasets, including partners.
    """

    def __init__(self, neurons: pd.DataFrame, features: dict[str, Features], mapping: pd.DataFrame):
        self.neurons = neurons
        self.features = features
        self.mapping = mapping

    def __len__(self):
        return len(self.neurons)

    def __repr__(self):
        groups = ", ".join(f"{g} ({n:,})" for g, n in self.neurons.group.value_counts(sort=False).items())
        lines = [f"<Project: {len(self):,} neurons of {groups}"]
        lines += [f"  {name}: {f!r}" for name, f in self.features.items()]
        return "\n".join(lines) + ">"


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
    # Labels are those of the whole dataset, so one of each is enough
    by_dataset = {n.dataset: n for n in neurons}

    tables = [_table(n, split_by) for n in neurons]
    table = pd.concat(tables, ignore_index=True)
    if table.duplicated(["dataset", "id"]).any():
        raise ValueError("Some neurons are in several of the sets to align. Remove one of them.")

    if mapper is None or isinstance(mapper, GraphMapper):
        labels = pd.concat([n.labels for n in by_dataset.values()])
        mapping = (mapper or GraphMapper()).map(labels)
    else:
        mapping = pd.concat([as_labels(mapper, d) for d in by_dataset])
        mapping = mapping[["dataset", "id", "label"]].drop_duplicates(["dataset", "id"])
    if mapping.empty:
        raise ValueError(
            f"No label is shared by {' and '.join(by_dataset)}. `Neurons.labels` shows what each "
            "of them has."
        )

    names = pd.Index(np.sort(mapping.label.unique()))
    blocks, totals = [], []
    for n, rows in zip(neurons, tables):
        own = mapping[mapping.dataset == n.dataset]
        codes = names.get_indexer(own.label)
        block, total = _count(n.edges, pd.Index(rows.id), pd.Index(own.id), codes, len(names))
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
    order = ["dataset", "id", "group", "label", "shared_label", "cn_frac"]
    p = Project(table[order], {"connectivity": Features(X[:, used], columns)}, mapping)
    if verbose:
        _report(p)
    return p


def _table(neurons: Neurons, split_by) -> pd.DataFrame:
    table = pd.DataFrame({"dataset": neurons.dataset, "id": neurons.ids, "group": neurons.name})
    first = neurons.labels.drop_duplicates("id").set_index("id").label
    table["label"] = table.id.map(first)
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
    blocks = []
    total = np.zeros(len(ids))
    for own, partner in (("pre", "post"), ("post", "pre")):
        # Arrays instead of tables, as there can be 100 million connections
        row = ids.get_indexer(edges[own])
        mine = row >= 0
        row, weight = row[mine], edges["weight"].to_numpy()[mine]
        total += np.bincount(row, weights=weight, minlength=len(ids))
        label = labelled.get_indexer(edges[partner].to_numpy()[mine])
        known = label >= 0
        # Whole numbers up to 16 million are exact, and it is what the calculations use
        entries = (weight[known].astype(np.float32), (row[known], codes[label[known]]))
        blocks.append(csr_matrix(entries, (len(ids), n_labels)))
    return hstack(blocks, format="csr"), total


def _report(p):
    print(f"{p!r}\n  covering {p.neurons.cn_frac.mean():.0%} of the neurons' synapses on average")
    if (none := (p.neurons.cn_frac.fillna(0) == 0).sum()):
        print(f"  {none:,} neurons have no partners with shared labels")
