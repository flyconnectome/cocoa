"""Labels of neurons: which annotations of a dataset can be compared with another's.

Labels are a plain table with one row per label of a neuron:

| Column | |
|---|---|
| `dataset`, `id` | The neuron |
| `label` | For example "DA1_lPN" |
| `source` | Where it is from, which is usually a column of the annotations |
| `vocabulary` | Whose name it is. The male CNS, for one, also has FlyWire's names for its neurons |

A neuron's most specific label comes first. Change the table, or make your own, to change how
neurons are matched.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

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
    """

    columns: Mapping[str, str]
    too_coarse: frozenset[str] = field(default_factory=frozenset)
    groups: str = ""


RECIPES = {
    "hemibrain": Recipe(columns={"type": "hemibrain", "morphology_type": "hemibrain"}),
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
    parts = {c: annotations[c] for c in recipe.columns if c in annotations}
    if not parts:
        raise ValueError(
            f"The annotations of {dataset} have none of the columns {', '.join(recipe.columns)}. "
            f"Say where the labels are, for example with `labels=\"type\"`. There are: "
            f"{', '.join(map(str, annotations.columns))}."
        )
    if recipe.groups:
        parts |= _group_labels(annotations, recipe.groups)

    table = pd.concat(
        [
            pd.DataFrame(
                {
                    "dataset": dataset,
                    "id": annotations["id"].to_numpy(),
                    "label": labels.to_numpy(),
                    "source": column,
                    "vocabulary": recipe.columns.get(column, dataset),
                }
            )
            for column, labels in parts.items()
        ],
        ignore_index=True,
    )
    table = table[table.label.notna()]
    table["label"] = table.label.astype(str).str.strip()
    bad = table.label.isin(recipe.too_coarse) | (table.label == "")
    return table[~bad].reset_index(drop=True)


def _group_labels(annotations: pd.DataFrame, prefix: str) -> dict[str, pd.Series]:
    """Labels such as "mcns_group_10063" for neurons that were grouped but not named."""
    ids = annotations["id"]
    parts = {}
    if "group" in annotations:
        parts["group"] = annotations["group"].astype("Int64")
    if "instance" in annotations:
        # Others are "(type)_L", for a tentative type, or "type_L"
        number = annotations["instance"].astype("string").str.extract(r"^([0-9]+)_[LRM]$")[0]
        parts["instance"] = number.astype("Int64")

    for kind, groups in parts.items():
        # The neuron that gives a group its name is often not marked as a member
        groups = groups.where(groups.notna() | ~ids.isin(groups.dropna()), ids.astype("Int64"))
        # Alone in a group means that nobody knows what it belongs to. On the midline, there
        # is no partner on the other side to expect.
        alone = ~groups.duplicated(keep=False)
        if "side" in annotations:
            alone &= (annotations["side"] != "center").fillna(True)
        parts[kind] = (f"{prefix}_{kind}_" + groups.astype("string")).where(~alone)
    return parts


def as_labels(labels, dataset: str) -> pd.DataFrame:
    """A table of labels from whatever a user has: a table, or a dictionary by neuron."""
    if isinstance(labels, (Mapping, pd.Series)):
        labels = pd.Series(labels, dtype=object).rename_axis("id").reset_index(name="label")
    if missing := {"id", "label"} - set(labels.columns):
        raise ValueError(f"The labels of {dataset} have no column {' or '.join(sorted(missing))}.")
    labels = labels[labels.label.notna()].copy()
    if "dataset" in labels:
        labels = labels[labels.dataset == dataset]
        if labels.empty:
            raise ValueError(f"None of the labels are for the dataset {dataset!r}.")
    labels["dataset"] = dataset
    for column, value in (("source", "user"), ("vocabulary", dataset)):
        if column not in labels:
            labels[column] = value
    labels["id"] = labels.id.astype(np.int64)
    labels["label"] = labels.label.astype(str)
    return labels[COLUMNS].reset_index(drop=True)
