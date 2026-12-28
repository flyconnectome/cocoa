"""Labels of neurons: which annotations of a dataset can be compared with another's.

Labels are a plain table with one row per label of a neuron:

| Column | |
|---|---|
| `dataset`, `id` | The neuron |
| `label` | For example "DA1_lPN" |
| `source` | Where it is from, which is usually a column of the annotations |
| `vocabulary` | Whose name it is, such as FlyWire's. Empty for groups, which have no name |

A neuron's most specific label comes first.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from .ids import with_ids

__all__ = ["Recipe", "RECIPES", "make_labels"]

COLUMNS = ["dataset", "id", "label", "source", "vocabulary"]


@dataclass(frozen=True)
class Recipe:
    """Which annotations of a dataset are labels.

    Args:
        columns: Columns with labels, most specific first, and whose names they hold.
        too_coarse: Labels to ignore, such as "KC", which stands for thousands of neurons.
        groups: If given, groups of neurons get labels that start with this, such as
            "mcns_group_10063". They approximate types within the dataset and are usually finer
            than its types. A group has the ID of one of its neurons, in the column `group` or as
            an instance such as "10063_L".
        fine_suffix: A pattern for endings that tell fine types apart. Labels of the first column
            also count without it: "FB4P_a" is a "FB4P", too.
    """

    columns: Mapping[str, str]
    too_coarse: frozenset[str] = frozenset()
    groups: str = ""
    fine_suffix: str = ""

    def find(self, annotations: pd.DataFrame) -> dict[str, str]:
        """The columns that are there, by their name in the recipe.

        Sources of the same annotations write them as "flywireType" or "flywire_type".
        """
        there = {_plain(c): c for c in annotations.columns} | {c: c for c in annotations.columns}
        found = {c: there.get(c, there.get(_plain(c))) for c in self.columns}
        return {c: column for c, column in found.items() if column is not None}


RECIPES = {
    # The labels without suffix are its morphology types, which neuPrint does not have. The rule
    # holds for all 5,629 types, with aSP-g3A as the only exception.
    "hemibrain": Recipe(
        columns={"type": "hemibrain"}, fine_suffix=r"_[a-z]$|(?<=^aSP-g3)A$"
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
    annotations = with_ids(annotations, f"annotations of {dataset}")
    found = recipe.find(annotations)
    if not found:
        raise ValueError(
            f"The annotations of {dataset} have none of the columns {', '.join(recipe.columns)}. "
            f"Say where the labels are, for example with `labels=\"type\"`. There are: "
            f"{', '.join(map(str, annotations.columns))}."
        )
    parts = {name: annotations[column] for name, column in found.items()}
    vocabulary = {name: recipe.columns[name] for name in found}
    if recipe.fine_suffix:
        first = next(iter(parts))
        name = f"{first} without suffix"
        parts[name] = parts[first].astype("string").str.replace(recipe.fine_suffix, "", regex=True)
        vocabulary[name] = vocabulary[first]
    if recipe.groups:
        for name, groups in _group_labels(annotations, recipe.groups).items():
            parts[f"unnamed {name}"] = groups

    # Numbered, as any name could be that of a column
    table = pd.DataFrame({"id": annotations["id"], **dict(enumerate(parts.values()))})
    table = table.melt("id", var_name="source", value_name="label").dropna(subset="label")
    table["source"] = table.source.map(dict(enumerate(parts)))
    table["dataset"] = dataset
    table["vocabulary"] = table.source.map(vocabulary)
    table = _clean(table)
    coarse = [
        label for label in table.label.unique()
        if not recipe.too_coarse.isdisjoint([label, *split(label)])
    ]
    return table[~table.label.isin(coarse)].reset_index(drop=True)


def split(label: str) -> list[str]:
    """The parts of a compound label: "PS008" and "PS009" for "PS008,PS009".

    Not everything with a comma is one: "(M_adPNm4,M_adPNm5)b", "CB.FB3,4A9" and "P1_17a,b".
    """
    parts = [p.strip() for p in label.split(",") if p.strip()]
    if label.startswith(("(", "CB.")) or any(len(p) == 1 for p in parts):
        return []
    return parts


def _clean(table):
    table = table.assign(label=table.label.astype(str).str.strip())
    return table.loc[table.label != "", COLUMNS].reset_index(drop=True)


def _plain(column) -> str:
    return str(column).replace("_", "").lower()


def _group_labels(annotations: pd.DataFrame, prefix: str) -> dict[str, pd.Series]:
    """Labels such as "mcns_group_10063" for groups of neurons."""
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
    if "label" not in labels:
        raise ValueError(f"The labels of {dataset} have no column `label`.")
    labels = with_ids(labels, f"labels of {dataset}").dropna(subset="label")
    if "dataset" in labels:
        labels = labels[labels.dataset == dataset]
        if labels.empty:
            raise ValueError(f"None of the labels are for the dataset {dataset!r}.")
    labels = labels.assign(dataset=dataset)
    for column, value in (("source", "user"), ("vocabulary", dataset)):
        if column not in labels:
            labels[column] = value
    return _clean(labels)
