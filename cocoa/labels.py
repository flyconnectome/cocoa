"""Labels of neurons: which annotations of a dataset can be compared with another's.

Labels are a plain table with one row per label of a neuron:

| Column | |
|---|---|
| `dataset`, `id` | The neuron |
| `label` | For example "DA1_lPN" |
| `source` | Where it is from, which is usually a column of the annotations |
| `vocabulary` | Whose name it is, such as FlyWire's. Empty for groups, which have no name |
| `own` | Whether it is what neurons are called in their own dataset |

A neuron's most specific label comes first.
"""

import re

from collections.abc import Iterable, Mapping
from dataclasses import KW_ONLY, dataclass

import numpy as np
import pandas as pd

from .ids import with_ids

__all__ = ["Recipe", "RECIPES", "make_labels"]

COLUMNS = ["dataset", "id", "label", "source", "vocabulary", "own"]


def as_list(x) -> list:
    return [x] if isinstance(x, str) else list(x)


@dataclass(frozen=True)
class Recipe:
    """Defines which annotation fields of a dataset are used as labels.

    Args:
        columns: Annotation fields with labels, most specific first, and the dataset that defined their
            names. The first field contains the types of the dataset itself. Give several names for a field
            if they differ between sources of annotations. The first name that exists is used.
        optional: Fields that only exist in some sources. There is no warning if they are missing.
        exclude: Labels to ignore, for example because they are too broad ("KC") or placeholders ("TBD").
            Also patterns, which start with a slash as in connecto: "/auto:" for all labels that
            start with "auto:".
        groups: Prefix for the labels of groups, such as "mcns_group_10063". Groups approximate cell types
            within the dataset, and are usually finer. By default, groups are not used.
            The ID of a group is the ID of one of its neurons. It is stored in the column `group`, or as
            part of an instance name such as "10063_L".
        group_ids: The column with the IDs that groups use, if they have their own.
        fine_suffix: A pattern for the suffix of subtypes. Labels of the first field are also used without
            this suffix: "FB4P_a" is also labelled "FB4P".
    """

    columns: Mapping[str | tuple[str, ...], str]
    _: KW_ONLY
    optional: Iterable[str] = ()
    exclude: Iterable[str] = ()
    groups: str = ""
    group_ids: str = "id"
    fine_suffix: str = ""

    def __post_init__(self):
        for name in ("optional", "exclude"):
            object.__setattr__(self, name, frozenset(as_list(getattr(self, name))))

    @property
    def _names(self) -> list[tuple[str, ...]]:
        """All names of each column."""
        return [(c,) if isinstance(c, str) else tuple(c) for c in self.columns]

    @property
    def _vocabularies(self) -> dict[str, str]:
        """Whose names each column has, by the first of its own names."""
        return {names[0]: vocabulary for names, vocabulary in zip(self._names, self.columns.values())}

    def _find(self, annotations: pd.DataFrame) -> dict[str, str]:
        """The columns that are there, by their first name in the recipe.

        Sources of the same annotations write them as "flywireType" or "flywire_type".
        """
        there = {_plain(c): c for c in annotations.columns} | {c: c for c in annotations.columns}
        found = {}
        for names in self._names:
            columns = [there.get(c, there.get(_plain(c))) for c in names]
            if column := next(filter(None, columns), None):
                found[names[0]] = column
        return found


# For neurons without a type, such as "SNtaxx" and "R7_unclear". "SNxx04" is a type, though.
UNKNOWN = ["TBD", "undefined", r"/S[NA][a-z]*xx(_|$)", "/.*(unclear|unknown)"]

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
        exclude=[
            *"KC ER LC PB Delta P1 LT mAL MeMe Mi ML FB Dm DNp FC FS OL T Y TuBu Descending".split(),
            "Lamina_R1-R6", "Ascending Interneuron", "P1_L candidate", *UNKNOWN,
        ],
        groups="mcns",
    ),
    "flywire": Recipe(
        columns={
            ("cell_type", "type"): "flywire",  # `type` on neuPrint
            "malecns_type": "malecns",
            "hemibrain_type": "hemibrain",
        },
        optional=["malecns_type"],  # only in FlyTable
        exclude=["mAL", "mAL1,mAL2A,mAL2B,mAL3A,mAL3B,mAL4,mAL5A,mAL5B,mAL6", *UNKNOWN],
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
        exclude=[
            *"KC ORN PAM JO CS FS sensory_fragment".split(), *UNKNOWN, "/auto:",
        ],
    ),
    "aedes": Recipe(
        columns={"type": "aedes", "flywire_type": "flywire"},
        exclude=["JO", "LHN", *UNKNOWN],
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
    found = recipe._find(annotations)
    if not found:
        raise ValueError(
            f"The annotations of {dataset} have none of the columns {', '.join(recipe._vocabularies)}. "
            f"Specify the fields that contain labels, for example with `labels=\"type\"`. There are: "
            f"{', '.join(map(str, annotations.columns))}."
        )
    parts = [(name, recipe._vocabularies[name], annotations[column]) for name, column in found.items()]
    if recipe.fine_suffix:
        name, vocabulary, fine = parts[0]
        coarse = fine.astype("string").str.replace(recipe.fine_suffix, "", regex=True)
        parts.append((f"{name} without suffix", vocabulary, coarse))
    if recipe.groups:
        parts += [(f"unnamed {kind}", None, x) for kind, x in _group_labels(annotations, recipe).items()]

    home = next(iter(recipe.columns.values()))
    table = pd.concat([
        pd.DataFrame({
            "dataset": dataset, "id": annotations["id"], "label": label.astype("string"),
            "source": source, "vocabulary": vocabulary, "own": vocabulary == home,
        })
        for source, vocabulary, label in parts
    ])
    return without(_clean(table.dropna(subset="label")), recipe.exclude)


def without(labels: pd.DataFrame, exclude) -> pd.DataFrame:
    """Labels without those that are excluded by name or pattern, or have a part that is."""
    patterns = tuple(re.compile(x[1:]) for x in exclude if x.startswith("/"))
    ignored = {
        label for label in labels.label.unique()
        if any(x in exclude or any(p.match(x) for p in patterns) for x in (label, *split(label)))
    }
    return labels[~labels.label.isin(ignored)].reset_index(drop=True)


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
    """Also if they are text, as in FlyTable. Not by way of decimals, which cannot hold large IDs."""
    if not pd.api.types.is_numeric_dtype(numbers):
        numbers = numbers.astype("string").str.strip()
        numbers = pd.to_numeric(numbers.mask(numbers == ""))
    return numbers.astype("Int64")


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
    return _clean(with_own(labels))


def with_own(labels: pd.DataFrame) -> pd.DataFrame:
    """Labels with the column `own`, which can be missing in tables of the user, or in part of them."""
    by_name = (labels.vocabulary == labels.dataset).fillna(False).astype(bool)
    own = labels.own if "own" in labels else pd.Series(None, labels.index, dtype=object)
    return labels.assign(own=np.where(own.isna(), by_name, own).astype(bool))
