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
        columns: Columns with labels, most specific first, and whose names they hold. A column can
            have several names, as sources of annotations differ. The first one found is used.
        optional: Columns that only some sources have, so that nobody has to be told.
        exclude: Labels to ignore, such as "KC", which stands for thousands of neurons, or "TBD".
            With a star at the end, all that start like this, such as "auto:*".
        groups: If given, groups of neurons get labels that start with this, such as
            "mcns_group_10063". They approximate types within the dataset and are usually finer
            than its types. A group has the ID of one of its neurons, in the column `group` or as
            an instance such as "10063_L".
        group_ids: The column with the IDs that groups use, if they have their own.
        fine_suffix: A pattern for endings that tell fine types apart. Labels of the first column
            also count without it: "FB4P_a" is a "FB4P", too.
    """

    columns: Mapping[str | tuple[str, ...], str]
    optional: frozenset[str] = frozenset()
    exclude: frozenset[str] = frozenset()
    groups: str = ""
    group_ids: str = "id"
    fine_suffix: str = ""

    @property
    def names(self) -> list[tuple[str, ...]]:
        """All names of each column."""
        return [(c,) if isinstance(c, str) else tuple(c) for c in self.columns]

    @property
    def vocabularies(self) -> dict[str, str]:
        """Whose names each column has, by the first of its own names."""
        return {names[0]: vocabulary for names, vocabulary in zip(self.names, self.columns.values())}

    def find(self, annotations: pd.DataFrame) -> dict[str, str]:
        """The columns that are there, by their first name in the recipe.

        Sources of the same annotations write them as "flywireType" or "flywire_type".
        """
        there = {_plain(c): c for c in annotations.columns} | {c: c for c in annotations.columns}
        found = {}
        for names in self.names:
            columns = [there.get(c, there.get(_plain(c))) for c in names]
            if column := next(filter(None, columns), None):
                found[names[0]] = column
        return found


# For sensory neurons and others without a type
UNKNOWN = frozenset("TBD SNxxxx SNppxx SNxxx SAxxxx SAxxx undefined".split())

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
        exclude=frozenset(
            "KC ER LC PB Delta P1 LT mAL MeMe Mi ML FB Dm DNp FC FS OL T Y TuBu Descending".split()
            + ["Lamina_R1-R6", "Ascending Interneuron", "P1_L candidate"]
        )
        | UNKNOWN,
        groups="mcns",
    ),
    "flywire": Recipe(
        columns={
            ("cell_type", "type"): "flywire",  # `type` on neuPrint
            "malecns_type": "malecns",
            "hemibrain_type": "hemibrain",
        },
        optional=frozenset({"malecns_type"}),  # only in FlyTable
        exclude=frozenset({"mAL", "mAL1,mAL2A,mAL2B,mAL3A,mAL3B,mAL4,mAL5A,mAL5B,mAL6"}),
    ),
    "manc": Recipe(columns={"type": "manc"}, exclude=UNKNOWN, groups="manc"),
    # Names as in CAVE, in FlyTable and in neuPrint
    "banc": Recipe(
        columns={
            ("cell_type", "type"): "banc",
            ("fafb_783_cell_type", "fafb_cell_type"): "flywire",
            ("malecns_09_cell_type", "malecns_cell_type"): "malecns",
            ("manc_121_cell_type", "manc_cell_type"): "manc",
            ("hemibrain_121_cell_type", "hemibrain_cell_type"): "hemibrain",
        },
        exclude=frozenset(
            "KC ORN PAM JO CS FS sensory_fragment unknown_sensory unknown_antennal_sensory".split()
            + ["unknown_maxillary-labial_sensory", "auto:*"]
        )
        | UNKNOWN,
    ),
    "aedes": Recipe(
        columns={"type": "aedes", "flywire_type": "flywire"},
        exclude=frozenset({"JO", "LHN"}) | UNKNOWN,
        groups="aedes",
        group_ids="serial_id",
    ),
}
RECIPES["flywire-production"] = RECIPES["flywire"]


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
            f"The annotations of {dataset} have none of the columns {', '.join(recipe.vocabularies)}. "
            f"Say where the labels are, for example with `labels=\"type\"`. There are: "
            f"{', '.join(map(str, annotations.columns))}."
        )
    parts = [(name, recipe.vocabularies[name], annotations[column]) for name, column in found.items()]
    if recipe.fine_suffix:
        name, vocabulary, fine = parts[0]
        coarse = fine.astype("string").str.replace(recipe.fine_suffix, "", regex=True)
        parts.append((f"{name} without suffix", vocabulary, coarse))
    if recipe.groups:
        parts += [(f"unnamed {kind}", None, x) for kind, x in _group_labels(annotations, recipe).items()]

    table = pd.concat([
        pd.DataFrame({
            "dataset": dataset, "id": annotations["id"], "label": label.astype("string"),
            "source": source, "vocabulary": vocabulary,
        })
        for source, vocabulary, label in parts
    ])
    table = _clean(table.dropna(subset="label"))
    starts = tuple(x[:-1] for x in recipe.exclude if x.endswith("*"))
    ignored = [
        label for label in table.label.unique()
        if label.startswith(starts) or not recipe.exclude.isdisjoint([label, *split(label)])
    ]
    return table[~table.label.isin(ignored)].reset_index(drop=True)


def are_own(labels: pd.DataFrame) -> pd.Series:
    """Which labels are what neurons are called in their own dataset."""
    # Two datasets can be of the same brain, and then have the same names
    known = {dataset: next(iter(recipe.columns.values())) for dataset, recipe in RECIPES.items()}
    return (labels.vocabulary == labels.dataset) | (labels.vocabulary == labels.dataset.map(known))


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


def _group_labels(annotations: pd.DataFrame, recipe: Recipe) -> dict[str, pd.Series]:
    """Labels such as "mcns_group_10063" for groups of neurons."""
    if recipe.group_ids not in annotations:
        return {}
    ids = _whole(annotations[recipe.group_ids])
    parts = {}
    if "group" in annotations:
        parts["group"] = annotations["group"]
    if "instance" in annotations:
        # Others are "(type)_L", for a tentative type, or "type_L"
        parts["instance"] = (
            annotations["instance"].astype("string").str.extract(r"^([0-9]+)_[LRM]$")[0]
        )

    for kind, groups in parts.items():
        groups = _whole(groups)
        # The neuron that gives a group its name is often not marked as a member
        groups = groups.fillna(ids.where(ids.isin(groups.dropna())))
        # Alone in a group means that nobody knows what it belongs to. On the midline, there
        # is no partner on the other side to expect.
        known = groups.duplicated(keep=False)
        if "side" in annotations:
            known |= (annotations["side"] == "center").fillna(False)
        parts[kind] = (f"{recipe.groups}_{kind}_" + groups.astype("string")).where(known)
    return parts


def _whole(numbers) -> pd.Series:
    """Also if they are text, as in FlyTable."""
    return pd.to_numeric(numbers).astype("Int64")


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
