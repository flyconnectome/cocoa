"""Labels of neurons: which annotations of a dataset can be compared with another's.

Labels are a plain table with one row per label of a neuron:

| Column | |
|---|---|
| `dataset`, `id` | The neuron |
| `label` | For example "DA1_lPN" |
| `source` | Where it is from, which is usually a column of the annotations |
| `vocabulary` | Whose name it is, such as FlyWire's. Empty for groups of neurons without a name |

A neuron's most specific label comes first.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["Recipe", "RECIPES", "make_labels"]

COLUMNS = ["dataset", "id", "label", "source", "vocabulary"]


@dataclass(frozen=True)
class Recipe:
    """Which annotations of a dataset are labels.

    Args:
        columns: Columns with labels, most specific first, and whose names they hold.
        too_coarse: Labels to ignore, such as "KC", which stands for thousands of neurons.
        groups: If given, neurons that were grouped but not named get labels that start with
            this. Such a group has the ID of one of its neurons, in the column `group` or as
            an instance such as "10063_L".
        hint: Where to find columns that are missing from some sources of annotations.
    """

    columns: Mapping[str, str]
    too_coarse: frozenset[str] = frozenset()
    groups: str = ""
    hint: str = ""

    def find(self, annotations: pd.DataFrame) -> dict[str, str]:
        """The columns that are there, by their name in the recipe.

        Sources of the same annotations write them as "flywireType" or "flywire_type".
        """
        there = {_plain(c): c for c in annotations.columns} | {c: c for c in annotations.columns}
        found = {c: there.get(c, there.get(_plain(c))) for c in self.columns}
        return {c: column for c, column in found.items() if column is not None}


RECIPES = {
    "hemibrain": Recipe(
        columns={"type": "hemibrain", "morphology_type": "hemibrain"},
        hint='`co.Hemibrain(annotations="github")` has all of them.',
    ),
    "malecns": Recipe(
        columns={
            "type": "malecns",
            "flywireType": "flywire",
            "hemibrainType": "hemibrain",
            "mancType": "manc",
        },
        too_coarse=frozenset(
            "KC ER LC PB Delta P1 LT mAL MeMe Mi ML FB Dm DNp FC FS OL T Y TuBu Descending".split()
            + ["Lamina_R1-R6", "Ascending Interneuron", "P1_L candidate"]
        ),
        groups="mcns",
    ),
}


def make_labels(annotations: pd.DataFrame, recipe: Recipe, dataset: str) -> pd.DataFrame:
    """The labels of all neurons in a table of annotations.

    Args:
        annotations: One row per neuron, with a column `id`.
        recipe: Which columns are labels.
        dataset: Name of the dataset, for the table.
    """
    found = recipe.find(annotations)
    if not found:
        raise ValueError(
            f"The annotations of {dataset} have none of the columns {', '.join(recipe.columns)}. "
            f"Say where the labels are, for example with `labels=\"type\"`. There are: "
            f"{', '.join(map(str, annotations.columns))}."
        )
    parts = {name: annotations[column] for name, column in found.items()}
    vocabulary = {name: recipe.columns[name] for name in found}
    if recipe.groups:
        for name, groups in _group_labels(annotations, recipe.groups).items():
            parts[f"unnamed {name}"] = groups

    table = pd.DataFrame({"id": annotations["id"], **parts})
    table = table.melt("id", var_name="source", value_name="label").dropna(subset="label")
    table["dataset"] = dataset
    table["vocabulary"] = table.source.map(vocabulary)
    table = _clean(table)
    return table[~table.label.isin(recipe.too_coarse)].reset_index(drop=True)


def as_ids(values, what: str) -> np.ndarray:
    """IDs as whole numbers."""
    values = np.asarray(values)
    if values.dtype.kind == "f":
        # A table with missing IDs has decimals, too
        raise TypeError(
            f"{what} must be whole numbers, as decimals cannot hold large ones exactly. Read them "
            'as "Int64" if some are missing.'
        )
    return values.astype(np.int64)


def _clean(table):
    table = table.assign(label=table.label.astype(str).str.strip())
    return table.loc[table.label != "", COLUMNS].reset_index(drop=True)


def _plain(column) -> str:
    return str(column).replace("_", "").lower()


def _group_labels(annotations: pd.DataFrame, prefix: str) -> dict[str, pd.Series]:
    """Labels such as "mcns_group_10063" for neurons that were grouped but not named."""
    ids = annotations["id"].astype("Int64")
    parts = {}
    if "group" in annotations:
        parts["group"] = annotations["group"]
    if "instance" in annotations:
        # Others are "(type)_L", for a tentative type, or "type_L"
        parts["instance"] = (
            annotations["instance"].astype("string").str.extract(r"^([0-9]+)_[LRM]$")[0]
        )

    for kind, groups in parts.items():
        groups = groups.astype("Int64")
        # The neuron that gives a group its name is often not marked as a member
        groups = groups.fillna(ids.where(ids.isin(groups.dropna())))
        # Alone in a group means that nobody knows what it belongs to. On the midline, there
        # is no partner on the other side to expect.
        known = groups.duplicated(keep=False)
        if "side" in annotations:
            known |= (annotations["side"] == "center").fillna(False)
        parts[kind] = (f"{prefix}_{kind}_" + groups.astype("string")).where(known)
    return parts


def as_labels(labels, dataset: str) -> pd.DataFrame:
    """A table of labels from whatever a user has: a table, or a dictionary by neuron."""
    if isinstance(labels, (Mapping, pd.Series)):
        labels = pd.Series(labels, dtype=object).rename_axis("id").reset_index(name="label")
    if missing := {"id", "label"} - set(labels.columns):
        raise ValueError(f"The labels of {dataset} have no column {' or '.join(sorted(missing))}.")
    labels = labels.dropna(subset=["id", "label"])
    if "dataset" in labels:
        labels = labels[labels.dataset == dataset]
        if labels.empty:
            raise ValueError(f"None of the labels are for the dataset {dataset!r}.")
    labels = labels.assign(dataset=dataset, id=as_ids(labels.id, f"The IDs in labels of {dataset}"))
    for column, value in (("source", "user"), ("vocabulary", dataset)):
        if column not in labels:
            labels[column] = value
    return _clean(labels)
