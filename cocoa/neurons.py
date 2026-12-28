"""The neurons to compare, with everything known about them."""

import warnings

from collections.abc import Iterable, Mapping
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .edges import read_edges
from .labels import RECIPES, Recipe, as_labels, make_labels

if TYPE_CHECKING:
    import connecto

__all__ = ["Neurons"]


class Neurons:
    """Neurons of one dataset, with their connections and labels.

    ```python
    hb = cc.Neurons(co.Hemibrain(annotations="github"), "/FC1.*")
    mcns = cc.Neurons(co.MaleCNS(), "superclass:cb_intrinsic", edges="file")
    fish = cc.Neurons("fish2", ids, edges="fish2_edges.feather", labels=my_types)
    ```

    Connections and annotations are fetched when they are first needed.

    Args:
        dataset: A dataset of connecto. For your own data, a name, together with `edges` and
            `labels`.
        neurons: IDs, or anything that connecto understands, such as a type, "/FC1.*" for a
            pattern, or "superclass:cb_intrinsic" for the value of an annotation. All annotated
            neurons if left out.
        edges: Where connections come from:

            - "server" asks the dataset's server, which suits up to a few thousand neurons.
            - "file" downloads all connections of the dataset once, from its authors.
            - A path or table. See `read_edges`.
        labels: What to compare neurons by. The default depends on the dataset, see `RECIPES`.
            Otherwise the names of columns in the annotations, a `Recipe`, a dictionary with the
            label of each neuron, or a table. See `cocoa.labels`. Give labels for all neurons, as
            the partners need them, too.
        annotations: A table with a column `id`, instead of those that connecto fetches.
        name: What to call these neurons in results. The name of the dataset if left out.
        rois: Only count synapses in these neuropils.
        by_roi: Keep the neuropils of connections.
    """

    def __init__(
        self,
        dataset: "connecto.Dataset | str",
        neurons: "str | int | Iterable[int] | None" = None,
        *,
        edges: "str | Path | pd.DataFrame" = "server",
        labels: "str | list[str] | Recipe | Mapping | pd.DataFrame | None" = None,
        annotations: pd.DataFrame | None = None,
        name: str | None = None,
        rois: "str | Iterable[str] | None" = None,
        by_roi: bool = False,
    ):
        self.source = None if isinstance(dataset, str) else dataset
        self.dataset = dataset if self.source is None else dataset.name
        self.name = name or self.dataset
        self.rois, self.by_roi = rois, by_roi
        self._edges, self._labels = edges, labels
        if annotations is not None:
            if "id" not in annotations:
                raise ValueError("The annotations need a column `id` with the IDs of neurons.")
            self.annotations = annotations.reset_index(drop=True)
        self.ids = self._find(neurons)

    def __len__(self):
        return len(self.ids)

    def __repr__(self):
        return f"<Neurons {self.name!r}: {len(self):,} of {self.dataset}>"

    def _find(self, neurons) -> np.ndarray:
        if self.source is not None and not _are_ids(neurons):
            ids = self.source.ids(neurons)
        elif neurons is None:
            ids = self.annotations["id"]
        elif _are_ids(neurons):
            ids = np.atleast_1d(neurons)
        else:
            raise TypeError(
                f"Give IDs of neurons, as cocoa cannot search {self.dataset!r} for {neurons!r}."
            )
        ids = pd.unique(np.asarray(ids).astype(np.int64))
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
        # connecto fills gaps in `type` from other columns, but those are labels of their own
        first = next(iter(self.recipe.columns)) if self.recipe else "type"
        return self.source.annotations.get(fields={"type": (first,)}, verbose=False)

    @property
    def recipe(self) -> Recipe | None:
        """Which annotations are labels."""
        labels = self._labels
        if labels is None:
            return RECIPES.get(self.dataset)
        if isinstance(labels, str):
            labels = [labels]
        if isinstance(labels, (list, tuple)):
            return Recipe(columns=dict.fromkeys(labels, self.dataset))
        return labels if isinstance(labels, Recipe) else None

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
        missing = [c for c in self.recipe.columns if c not in self.annotations]
        if missing and self._labels is None:
            warnings.warn(
                f"The annotations of {self.dataset} have no {', '.join(missing)}, so fewer labels "
                f"will match.{_better_source(self.source)}",
                stacklevel=3,
            )
        return make_labels(self.annotations, self.recipe, self.dataset)

    @cached_property
    def edges(self) -> pd.DataFrame:
        """Connections from and to the neurons, as a table with `pre`, `post` and `weight`."""
        from_file = isinstance(self._edges, str) and self._edges == "file"
        if not isinstance(self._edges, str) or self._edges not in ("server", "file"):
            edges = read_edges(self._edges, self.ids, rois=self.rois, by_roi=self.by_roi)
        elif self.source is None:
            raise ValueError(f"Pass `edges=` with the connections of {self.dataset!r}.")
        elif from_file:
            if self.rois is not None or self.by_roi:
                raise ValueError(
                    'The file does not say where synapses are. Use `edges="server"` with `rois` '
                    "and `by_roi`."
                )
            edges = self.source.connectivity.edges(self.ids, via="file")
        else:
            edges = self.source.connectivity.edges(self.ids, rois=self.rois, by_roi=self.by_roi)
        found = [edges[c][edges[c].isin(self.ids)].unique() for c in ("pre", "post")]
        missing = ~np.isin(self.ids, np.concatenate(found))
        if missing.all():
            raise ValueError(
                f"None of the {len(self):,} neurons in {self.name!r} have connections. Are the "
                "IDs of the same version of the dataset?"
            )
        if missing.any() and not from_file:  # connecto has said so already
            warnings.warn(
                f"{missing.sum():,} of {len(self):,} neurons in {self.name!r} have no "
                "connections.",
                stacklevel=3,
            )
        return edges


def _are_ids(x) -> bool:
    if x is None or isinstance(x, str):
        return False
    x = np.atleast_1d(np.asarray(x))
    if x.dtype.kind == "f":
        raise TypeError("IDs must be whole numbers, as decimals cannot hold large ones exactly.")
    return x.dtype.kind in "iu"


def _better_source(dataset) -> str:
    return (
        ' `co.Hemibrain(annotations="github")` has them.'
        if dataset is not None and dataset.name == "hemibrain"
        else ""
    )
