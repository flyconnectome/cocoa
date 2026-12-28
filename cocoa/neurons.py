"""The neurons to compare, with everything known about them."""

import warnings

from collections.abc import Iterable, Mapping
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .edges import read_edges, slices
from .ids import as_ids, as_series, with_ids
from .labels import RECIPES, Recipe, as_labels, make_labels

if TYPE_CHECKING:
    import connecto

__all__ = ["Neurons"]


class Neurons:
    """Neurons of one dataset, with their connections and labels.

    ```python
    hb = cc.Neurons(co.Hemibrain(), "/FC1.*")
    mcns = cc.Neurons(co.MaleCNS(), "superclass:cb_intrinsic", edges="file")
    fish = cc.Neurons("fish2", ids, edges="fish2_edges.feather", labels=my_types)
    ```

    Connections and annotations are fetched when they are first needed.

    Args:
        dataset: A dataset of connecto. For your own data, a name, together with `edges` and
            `labels`.
        neurons: IDs, or anything that connecto understands, such as a type, "/FC1.*" for a
            pattern, or "superclass:cb_intrinsic" for the value of an annotation. connecto
            searches its own annotations for these. All annotated neurons if left out.
        edges: Where connections come from:

            - "server" asks the dataset's server, which suits up to a few thousand neurons.
            - "file" downloads all connections of the dataset once, from its authors.
            - A path or table. See `read_edges`.
        labels: What to compare neurons by, if the default does not suit or there is none: names
            of columns in the annotations, a `Recipe`, a dictionary with the label of each neuron,
            or a table with the columns `id` and `label`. The partners need labels, too.
        annotations: A table with a column `id`, instead of those that connecto fetches.
        name: What to call these neurons in results. The name of the dataset if left out.
        rois: Only count synapses in these neuropils.
        by_roi: Keep the neuropils of connections.
    """

    def __init__(
        self,
        dataset: "connecto.Dataset | str",
        neurons: str | int | Iterable[int] | None = None,
        *,
        edges: str | Path | pd.DataFrame = "server",
        labels: str | list[str] | Recipe | Mapping | pd.DataFrame | None = None,
        annotations: pd.DataFrame | None = None,
        name: str | None = None,
        rois: str | Iterable[str] | None = None,
        by_roi: bool = False,
    ):
        self.source = None if isinstance(dataset, str) else dataset
        self.dataset = dataset if self.source is None else dataset.name
        self.name = name or self.dataset
        self.rois, self.by_roi = rois, by_roi
        self._edges, self._labels = edges, labels
        self.recipe = _recipe(labels, self.dataset)
        self._given = annotations is not None
        if self._given:
            self.annotations = with_ids(annotations, f"annotations of {self.dataset}")
        self.ids = self._find(neurons)

    def __len__(self):
        return len(self.ids)

    def __repr__(self):
        return f"<Neurons {self.name!r}: {len(self):,} of {self.dataset}>"

    def _find(self, neurons) -> np.ndarray:
        if neurons is None and self._given:
            ids = self.annotations["id"]
        elif self.source is not None and not _are_ids(neurons):
            ids = self.source.ids(neurons)
        elif neurons is None:
            ids = self.annotations["id"]
        elif _are_ids(neurons):
            ids = neurons
        else:
            raise TypeError(
                f"Give IDs of neurons, as cocoa cannot search {self.dataset!r} for {neurons!r}."
            )
        ids = pd.unique(as_ids(ids))
        if not len(ids):
            raise ValueError(f"No neurons in {self.dataset} match {neurons!r}.")
        return ids

    @cached_property
    def annotations(self) -> pd.DataFrame:
        """Annotations of all neurons in the dataset."""
        if self.source is None:
            raise ValueError(
                f"There are no annotations for {self.dataset!r}. Pass `annotations=`, or a "
                "dataset of connecto."
            )
        return self.source.annotations.get(verbose=False)

    @cached_property
    def _columns(self) -> pd.DataFrame:
        """Annotations to make labels of, with the original `type`.

        connecto fills gaps in it from other columns, which are labels of their own in recipes. Those
        who ask for a column by its name mean the one that they see, though.
        """
        by_name = isinstance(self._labels, (str, list, tuple))
        if self._given or by_name or not any("type" in names for names in self.recipe.names):
            return self.annotations
        return self.source.annotations.get(fields={"type": ("type",)}, verbose=False)

    @property
    def has_annotations(self) -> bool:
        return self.source is not None or self._given

    @property
    def meshes(self) -> str | None:
        """Where the shapes of neurons are, if connecto knows."""
        return None if self.source is None else self.source.spec.segmentation_source

    @property
    def has_labels(self) -> bool:
        """Whether anything says what the labels are."""
        if self.recipe is None:
            return self._labels is not None
        return self.has_annotations and bool(self.recipe.find(self._columns))

    @cached_property
    def labels(self) -> pd.DataFrame:
        """Labels of all neurons in the dataset. See `cocoa.labels` for the columns."""
        if self.recipe is None and self._labels is None:
            raise ValueError(
                f"cocoa does not know which annotations of {self.dataset} are labels. Say so, for "
                f'example with `labels="type"`. It knows: {", ".join(RECIPES)}.'
            )
        if self.recipe is None:
            return as_labels(self._labels, self.dataset)
        missing = self.recipe.vocabularies.keys() - self.recipe.find(self._columns).keys() - self.recipe.optional
        if missing:
            message = f"The annotations of {self.dataset} have no {', '.join(sorted(missing))}"
            if self._labels is not None:
                there = ", ".join(map(str, self._columns.columns))
                raise ValueError(f"{message}. There are: {there}.")
            warnings.warn(f"{message}, so fewer labels will match.", stacklevel=3)
        return make_labels(self._columns, self.recipe, self.dataset)

    @cached_property
    def edges(self) -> pd.DataFrame:
        """Connections from and to the neurons, as a table with `pre`, `post` and `weight`."""
        via = self._edges if isinstance(self._edges, str) else None
        if via not in ("server", "file"):
            edges = read_edges(self._edges, self.ids, rois=self.rois, by_roi=self.by_roi)
        elif self.source is None:
            raise ValueError(f"Pass `edges=` with the connections of {self.dataset!r}.")
        else:
            edges = self.source.connectivity.edges(
                self.ids, via=via, rois=self.rois, by_roi=self.by_roi
            )

        ids = pd.Index(self.ids)
        found = np.zeros(len(ids), dtype=bool)
        for part in slices(edges):
            found |= ids.isin(part.pre) | ids.isin(part.post)
        missing = (~found).sum()
        if missing == len(ids):
            raise ValueError(
                f"None of the {missing:,} neurons in {self.name!r} have connections. Are the IDs "
                "of the same version of the dataset?"
            )
        # connecto has warned already if the file does not cover all neurons
        partial = edges.attrs.get("connecto", {}).get("partners", "all") != "all"
        if missing and not partial:
            warnings.warn(
                f"{missing:,} of {len(ids):,} neurons in {self.name!r} have no connections.",
                stacklevel=3,
            )
        return edges


def _recipe(labels, dataset) -> Recipe | None:
    """Which annotations are labels, if they are."""
    if labels is None:
        return RECIPES.get(dataset)
    if isinstance(labels, str):
        labels = [labels]
    if isinstance(labels, (list, tuple)):
        return Recipe(columns=dict.fromkeys(labels, dataset))
    return labels if isinstance(labels, Recipe) else None


def _are_ids(x) -> bool:
    # Decimals, too, for which there is an explanation later on
    return x is not None and pd.api.types.is_numeric_dtype(as_series(x))
