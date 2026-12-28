"""Neurons, and everything that was computed for them."""

import warnings

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import knnect
import numpy as np
import pandas as pd

from scipy.cluster.hierarchy import fcluster

from .clusters import _numbered, cut_balanced
from .features import Features, as_features
from .ids import as_ids
from .neighbors import (
    Neighbors, all_distances, as_neighbors, combine_features, combine_neighbors, find_neighbors,
    linked_parts,
)

__all__ = ["Project"]

# Above this many neurons, the full matrix of distances is refused. It would have 400 MB.
MOST_DISTANCES = 10_000


@dataclass(repr=False, eq=False)
class Project:
    """Neurons, and everything that was computed for them. Made by `align`.

    ```python
    p.find_neighbors().embed().build_dendrogram().cluster()
    p.table()
    ```

    Every step stores its result under a name, "connectivity" if you do not choose another, and
    returns the project. A step that is missing runs with default settings. Results are ordinary
    tables and arrays with one row per neuron, always in the order of `neurons`.

    The neurons of a project must not change, as the results would no longer fit. Use `subset`
    for some of them. Adding columns to `neurons` is fine.

    Args:
        neurons: One row per neuron:

            - `dataset` and `id`
            - `group`: which neurons it is from, such as "malecns_left"
            - `label`: the most specific label that its own dataset has for it
            - `shared_label`: the label it shares with the other datasets
            - `cn_frac`: which fraction of its synapses the features cover
            - what is known of its side, class and transmitter, and `label_flywire` and so on for
              its name in the vocabulary of others
        features: What neurons are compared by, by name. `align` makes "connectivity".
        mapping: The shared labels of all neurons in the datasets, including partners.
        neighbors: Nearest neighbours by name.
        embeddings: Positions in two dimensions by name.
        dendrograms: Linkages as in SciPy, by name.
        clusters: A number for each neuron, by the name of the column in `table`.
        history: What was done, with all settings.
        meshes: For each dataset, where bigclust finds the shapes of its neurons.
        verbose: Say what is done without being asked for.
    """

    neurons: pd.DataFrame
    features: dict[str, Features] = field(default_factory=dict)
    mapping: pd.DataFrame | None = None
    neighbors: dict[str, Neighbors] = field(default_factory=dict)
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    dendrograms: dict[str, np.ndarray] = field(default_factory=dict)
    clusters: dict[str, np.ndarray] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    meshes: dict[str, str] = field(default_factory=dict)
    verbose: bool = True

    def __len__(self):
        return len(self.neurons)

    def __repr__(self):
        groups = self.neurons.group.value_counts(sort=False)
        lines = [f"<Project: {len(self):,} neurons of "]
        lines[0] += ", ".join(f"{g} ({n:,})" for g, n in groups.items())
        for kind in ("features", "neighbors", "embeddings", "dendrograms", "clusters"):
            if results := getattr(self, kind):
                lines.append(f"  {kind}: {', '.join(map(_describe, results, results.values()))}")
        return "\n".join(lines) + ">"

    # ------------------------------------------------------------------- steps

    def find_neighbors(
        self, name: str = "connectivity", *, k: int = 10, per: str | None = "group", metric: str = "cosine"
    ) -> "Project":
        """Find the most similar neurons of each neuron. Exact, and needed for all other steps.

        Args:
            name: Which features to compare.
            k: How many neighbours to find.
            per: Find so many in *every* group, or in every value of another column of `neurons`,
                such as "dataset". Otherwise, neurons of one dataset can have all their neighbours
                in the same dataset. None for `k` neighbours among all neurons.
            metric: "cosine", "euclidean", "cityblock", "correlation" or "chebyshev".
        """
        if name not in self.features:
            raise ValueError(f"There are no features called {name!r}, only {_names(self.features)}.")
        groups = None if per is None else self._column(per)
        self.neighbors[name] = find_neighbors(self.features[name].X, k, groups, metric)
        return self._did("find_neighbors", name, k=k, per=per, metric=metric)

    def embed(self, name: str = "connectivity", *, init: str | None = None, **settings) -> "Project":
        """Lay neurons out in two dimensions with UMAP, so that similar ones are close.

        Args:
            name: Which neighbours to use.
            init: Start from the embedding with this name, so that the two can be compared.
            **settings: See `knnect.umap`: `min_dist`, `spread`, `epochs`, `seed` and more.
        """
        indices, distances, _ = self._neighbors(name)
        start = None if init is None else _get(self.embeddings, init, "embedding")
        self.embeddings[name] = knnect.umap(indices, distances, init=start, **settings)
        return self._did("embed", name, init=init, **settings)

    def build_dendrogram(self, name: str = "connectivity", *, method: str | None = None) -> "Project":
        """Join the most similar neurons and clusters, again and again.

        Only clusters that are linked by neighbours are joined, so distances between all neurons
        are not needed. With more neighbours, the result gets closer to that of all distances.

        Args:
            name: Which features and neighbours to use.
            method: "ward", which is the default if there are features and best in most cases, or
                "average" for neighbours alone. It splits off outliers first, so cut it at a
                height and not into a number of clusters.
        """
        indices, distances, metric = self._neighbors(name)
        if method is None:
            method = "ward" if name in self.features else "average"
        if method == "ward":
            if name not in self.features:
                raise ValueError(f"Ward's method needs features, but {name!r} only has neighbours.")
            Z = knnect.ward(self.features[name].X, indices, metric=metric)
        elif method == "average":
            Z = knnect.average(indices, distances)
        else:
            raise ValueError(f"`method` must be ward or average, not {method!r}.")
        self.dendrograms[name] = Z
        return self._did("build_dendrogram", name, method=method)

    def cluster(
        self,
        name: str = "connectivity",
        *,
        balance: str | Callable = "proportional",
        by: str = "group",
        min_height: float | None = None,
        max_height: float | None = None,
        n: int | None = None,
        height: float | None = None,
        column: str = "cluster",
    ) -> "Project":
        """Cut a dendrogram into clusters.

        By default, clusters are as small as possible, as long as they have a balanced mix of
        neurons from all groups. That is the way to find cell types with several datasets.
        Neurons that are not linked by neighbours are never in the same cluster.

        Args:
            name: Which dendrogram to cut.
            balance: What counts as balanced: "proportional" expects groups to have the same share
                as among all neurons, and "equal" about as many neurons of each. See
                `cut_balanced`.
            by: What to balance: a column of `neurons`, such as "dataset".
            min_height: Do not split clusters below this height, even if it could be done.
            max_height: Always split clusters above this height, even if parts are not balanced.
            n: Instead, cut into this many clusters, whatever their mix.
            height: Instead, cut at this height, whatever their mix.
            column: Name of the result, which becomes a column of `table`.
        """
        if column in self.neurons:
            raise ValueError(f"`neurons` has a column {column!r} already. Choose another name.")
        if n is not None and height is not None:
            raise ValueError("Say either how many clusters to make or at which height to cut.")
        settings = {"n": n} if n is not None else {"height": height}
        Z = self._dendrogram(name)
        if n is not None or height is not None:
            if min_height is not None or max_height is not None:
                raise ValueError("`min_height` and `max_height` are for balanced clusters only.")
            how = {"t": n, "criterion": "maxclust"} if n is not None else {"t": height, "criterion": "distance"}
            self.clusters[column] = _numbered(fcluster(Z, **how), Z)
        else:
            groups = self._column(by)
            if groups.nunique() < 2:
                raise ValueError(
                    f"All neurons have the same {by}, so there is nothing to balance. Cut into a "
                    "number of clusters with `n=`, or at a height with `height=`."
                )
            settings = {"balance": balance, "by": by, "min_height": min_height, "max_height": max_height}
            parts = linked_parts(self.neighbors[name]) if name in self.neighbors else None
            self.clusters[column] = cut_balanced(
                Z, groups, balance, min_height=min_height, max_height=max_height, parts=parts
            )
            if min_height is None:
                self._warn_if_stuck(self.clusters[column], Z)
        return self._did("cluster", name, column=column, **settings)

    # ------------------------------------------------------------- own results

    def add(
        self,
        name: str,
        *,
        features: "Features | pd.DataFrame | np.ndarray | None" = None,
        neighbors: "Neighbors | tuple | pd.DataFrame | None" = None,
        columns: "Iterable[str] | pd.DataFrame | None" = None,
        ids: Iterable[int] | None = None,
    ) -> "Project":
        """Add something else to compare neurons by, such as their shape.

        Args:
            name: What to call it. Existing results with this name are replaced.
            features: A table or matrix with one row per neuron.
            neighbors: Or only neighbours, as from NBLAST: two arrays with the row numbers of the
                neighbours and with their distances, nearest first.
            columns: Names of the features.
            ids: The neuron of each row, if the rows of `features` are in another order.
        """
        if (features is None) == (neighbors is None):
            raise ValueError("Give either `features` or `neighbors`.")
        if features is not None:
            if ids is not None:
                features = as_features(features, columns, len(as_ids(ids)))
                features = Features(features.X[self._rows_of(as_ids(ids))], features.columns)
            new = as_features(features, columns, len(self))
        else:
            if ids is not None:
                raise ValueError("`ids` is for features. Neighbours must be in the order of the project.")
            new = as_neighbors(neighbors, len(self))
        for results in (self.features, self.neighbors, self.embeddings, self.dendrograms):
            results.pop(name, None)
        (self.features if features is not None else self.neighbors)[name] = new
        return self._did("add", name, what="features" if features is not None else "neighbors")

    def combine(self, names: list[str], *, name: str = "combined", weights: list[float] | None = None) -> "Project":
        """Compare neurons by several things at once, such as connections and shape.

        If all of them have features, similarities are averaged, and the next steps work as for
        any other features. Otherwise, distances to all known neighbours are averaged. Neurons
        that are not listed as neighbours count as unrelated, unless there are features.

        Args:
            names: What to combine.
            name: What to call the result.
            weights: How much each counts. The same by default.
        """
        names = [names] if isinstance(names, str) else list(names)
        if len(set(names)) < 2:
            raise ValueError("Name at least two different things to combine.")
        weights = np.ones(len(names)) if weights is None else np.asarray(weights, dtype=float)
        if weights.shape != (len(names),) or (weights < 0).any() or not weights.sum() > 0:
            raise ValueError("`weights` must have one positive number for each name.")
        weights = weights / weights.sum()
        if all(n in self.features for n in names):
            new = {"features": combine_features({n: self.features[n] for n in names}, weights)}
        else:
            known = {n: self._neighbors(n) for n in names}
            new = {"neighbors": combine_neighbors(known, self.features, weights)}
        self.add(name, **new)
        self.history.pop()
        return self._did("combine", name, names=names, weights=weights.tolist())

    # ----------------------------------------------------------------- looking

    def table(self) -> pd.DataFrame:
        """One row per neuron with everything known about it, including its clusters."""
        return self.neurons.assign(**self.clusters)

    def distances(self, name: str = "connectivity", *, metric: str = "cosine", limit: int = MOST_DISTANCES) -> np.ndarray:
        """The distances between all neurons, for small projects.

        Args:
            name: Which features to compare.
            metric: "cosine" or "euclidean".
            limit: Refuse this for more neurons, as the matrix grows with the square of their
                number: 100,000 neurons need 40 GB.
        """
        if len(self) > limit:
            raise ValueError(
                f"All distances between {len(self):,} neurons would take {4 * len(self) ** 2 / 1e9:,.1f} GB. "
                "Neighbours, embeddings and dendrograms do not need them. If you do, take a `subset` "
                "or set a higher `limit`."
            )
        return all_distances(_get(self.features, name, "features").X, metric)

    def subset(self, which: str | Iterable) -> "Project":
        """A new project with some of the neurons, without results, as these depend on the others.

        Args:
            which: A query such as "cluster == 5 and dataset == 'malecns'", IDs, or one True or
                False for each neuron.
        """
        if isinstance(which, str):
            keep = self.table().reset_index(drop=True).query(which).index.to_numpy()
        elif np.asarray(which).dtype == bool:
            keep = np.asarray(which)
            if keep.shape != (len(self),):
                raise ValueError(f"Give True or False for each of the {len(self):,} neurons.")
            keep = np.flatnonzero(keep)
        else:
            keep = np.flatnonzero(np.isin(self.neurons.id, as_ids(which)))
        if not len(keep):
            raise ValueError("None of the neurons match.")
        return Project(
            self.neurons.iloc[keep].reset_index(drop=True),
            {name: Features(f.X[keep], f.columns) for name, f in self.features.items()},
            self.mapping,
            history=[*self.history, {"step": "subset", "of": len(self), "neurons": len(keep)}],
            meshes=self.meshes,
            verbose=self.verbose,
        )

    def save(self, path: str | Path, **settings) -> "Project":
        """Save as a folder that bigclust can open, and `cocoa.open`, too.

        Args:
            path: The folder, which should not exist yet.
            **settings: See `cocoa.storage.save`.
        """
        from .storage import save

        save(self, path, **settings)
        return self

    def show(self, path: str | Path | None = None, **settings) -> str:
        """Open in the browser with bigclust. Returns the address.

        Nothing is uploaded: the project is served to your own computer only, for as long as
        Python runs.

        Args:
            path: Show the project in this folder, if you have saved it before. Otherwise, it is
                saved to a temporary folder.
            **settings: See `cocoa.viewer.show`.
        """
        from .viewer import show

        return show(self, path, **settings)

    # ---------------------------------------------------------------- internal

    def _did(self, step, name, **settings):
        settings = {k: v if isinstance(v, (str, int, float, list, dict, type(None))) else repr(v) for k, v in settings.items()}
        self.history.append({"step": step, "name": name, **settings})
        return self

    def _warn_if_stuck(self, clusters, Z):
        """A single odd split near the top can keep many types together."""
        size = np.bincount(clusters).max()
        if size > max(len(self) / 3, 100):
            warnings.warn(
                f"One cluster has {size:,} of the {len(self):,} neurons, because the split below it is "
                f"not balanced. Use `max_height` to split it anyway. The highest join is at {Z[-1, 2]:.3g}.",
                stacklevel=3,
            )

    def _say(self, text):
        if self.verbose:
            print(text)

    def _neighbors(self, name) -> Neighbors:
        if name not in self.neighbors and name in self.features:
            self._say(f"Finding neighbours for {name!r} first, with default settings")
            self.find_neighbors(name)
        return _get(self.neighbors, name, "features or neighbours")

    def _dendrogram(self, name) -> np.ndarray:
        if name not in self.dendrograms and (name in self.features or name in self.neighbors):
            self._say(f"Building the dendrogram for {name!r} first, with default settings")
            self.build_dendrogram(name)
        return _get(self.dendrograms, name, "dendrogram")

    def _column(self, name) -> pd.Series:
        table = self.table()
        if name not in table:
            raise ValueError(f"`neurons` has no column {name!r}. There are: {', '.join(table)}.")
        if table[name].isna().any():
            raise ValueError(f"{table[name].isna().sum():,} neurons have no {name}. Use a `subset` without them.")
        return table[name]

    def _rows_of(self, ids) -> np.ndarray:
        """Which of the given rows belongs to each neuron."""
        index = pd.Index(ids)
        if not index.is_unique or not self.neurons.id.is_unique:
            raise ValueError("Some IDs occur more than once. Put the rows in the order of `neurons` instead.")
        rows = index.get_indexer(self.neurons.id)
        if (rows < 0).any():
            raise ValueError(f"{(rows < 0).sum():,} of the project's neurons are not among the IDs.")
        return rows


def _get(results, name, what):
    if name not in results:
        raise ValueError(f"There is no {what} called {name!r}. There are: {_names(results)}.")
    return results[name]


def _names(results) -> str:
    return ", ".join(map(repr, results)) or "none"


def _describe(name, result) -> str:
    if isinstance(result, Features):
        return f"{name} {result!r}"
    if isinstance(result, Neighbors):
        return f"{name} (up to {result.indices.shape[1]})"
    if result.ndim == 1:
        return f"{name} ({len(np.unique(result)):,})"
    return name
