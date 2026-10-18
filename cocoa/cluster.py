# TODOs:
# - add parameter to use the "untyped" fraction in the clustering?

import re
import json
import functools

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.colors as mcl
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm.auto import tqdm

# Fastcluster seems to be ~2X faster than scipy
# but more importantly it is much more memory efficient
try:
    from fastcluster import linkage
except ModuleNotFoundError:
    from scipy.cluster.hierarchy import linkage
from scipy.cluster.hierarchy import cut_tree, leaves_list, dendrogram
from scipy.spatial.distance import squareform
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection

from .datasets import FlyWire, Hemibrain, MaleCNS, MaleVNC
from .datasets.core import DataSet
from .datasets.ds_utils import _add_types
from .cluster_utils import (  # noqa: F401
    extract_homogeneous_clusters,
    extract_homogeneous_clusters_knn,
    is_good,
)
from .composition import EqualBalance
from .utils import make_iterable, printv
from .distance import calculate_distance
from .mappers import GraphMapper, BaseMapper, extract_mappings
from .bigclust import BigClustProject


__all__ = ["Clustering", "generate_clustering", "BigClustProject"]


CLUSTER_DEFAULTS = dict(method="ward")
DISTS_DTYPE = np.float32
VECT_DTYPE = np.uint16


def req_compile(func):
    """Check if we need to compile connectivity."""

    @functools.wraps(func)
    def inner(*args, **kwargs):
        if not hasattr(args[0], "dists_"):
            args[0].compile()
        return func(*args, **kwargs)

    return inner


class Clustering:
    """Normalizes, combines and co-clusters datasets.

    Parameters
    ----------
    *datasets : DataSet | list of DataSet, optional
                One or more datasets to include in the clustering.
                Alternatively, datasets can be added using the
                `add_dataset`.

    """

    def __init__(self, *datasets):
        self._datasets = []
        self.add_dataset(datasets)

    def __repr__(self):
        n_neurons = sum(len(ds.neurons) for ds in self.datasets)
        return f"Clustering <datasets={len(self.datasets)};neurons={n_neurons}>"

    def __len__(self):
        """The number of datasets in the Clustering."""
        return len(self._datasets)

    @property
    def datasets(self):
        """Datasets in this Clustering."""
        return self._datasets

    def copy(self):
        """Return copy of clustering."""
        cl = Clustering()
        cl._datasets = list(self.datasets)
        for prop in ("dists_", "cn_frac_", "vect_", "vect_sources_", "vect_labels_"):
            if hasattr(self, prop):
                value = getattr(self, prop)
                # N.B. `dists_` is None when compiled with `skip_distance=True`
                setattr(cl, prop, value.copy() if value is not None else None)
        return cl

    def _obs_ids(self):
        """Neuron ID for each observation, in the order of `vect_`."""
        return self.vect_.index.values

    def _obs_labels(self):
        """`{label}_{dataset}` for each observation, in the order of `vect_`."""
        return np.array(
            [f"{l}_{ds}" for l, ds in zip(self.vect_labels_, self.vect_sources_)]
        )

    def _format_clusters(self, cl, out):
        """Turn a cluster membership array into the requested `out` format."""
        if out == "membership":
            return cl
        elif out == "ids":
            ids = self._obs_ids()
            return [ids[cl == i] for i in np.unique(cl)]
        elif out == "labels":
            lbls = self._obs_labels()
            return [lbls[cl == i] for i in np.unique(cl)]
        else:
            raise ValueError(f'Unknown output format "{out}"')

    def add_dataset(self, ds):
        """Add dataset(s)."""
        if isinstance(ds, (list, tuple)):
            for d in ds:
                self.add_dataset(d)
        else:
            if not isinstance(ds, DataSet):
                raise TypeError(f'Expected dataset(s), got "{type(ds)}"')
            if len(ds.neurons) == 0:
                raise ValueError(f"Dataset {ds.label} ({ds.type}) has no neurons.")
            if ds.label in [d.label for d in self.datasets]:
                raise ValueError(
                    f"Clustering already contains a dataset with label '{ds.label}'."
                )
            self._datasets.append(ds)

        return self

    def test_labels(self, subset=None, progress=True, **kwargs):
        """Test impact of removal of individual labels.

        Parameters
        ----------
        subset :    str | list thereof, optional
                    If provided will only test a subset of the labels. Uses
                    regex!
        **kwargs
                    Keyword arguments are passed through to `.compile()`.

        Returns
        -------
        pandas.DataFrame
                    A DataFrame containing a row for each tested label and:
                     1. `difference` is the absolute difference in distances
                        between the full and the distance matrix after removing
                        given label
                     2. `mantel_r` is the Mantel correlation coefficient

        """
        import mantel

        # Make sure we aren't verbose unless asked for
        kwargs["verbose"] = kwargs.get("verbose", False)

        # Make sure we have a baseline compilation
        self.compile(**kwargs)

        if subset is None:
            subset = self.vect_.columns.unique()

        # Keep the original, full distances as reference
        org = self.dists_.copy()

        # Get the number of synapses for each label
        n_syn = (
            self.vect_.sum(axis=0)
            .reset_index(drop=False)
            .groupby("index")
            .sum()
            .iloc[:, 0]
            .to_dict()
        )

        results = []
        for la in tqdm(subset, disable=not progress, desc="Testing labels"):
            kwargs["exclude_labels"] = la
            self.compile(**kwargs)

            diff = np.abs(org.values - self.dists_.values).sum()
            man = mantel.test(org.values, self.dists_.values, perms=1000)
            results.append([la, diff, man.r])

        results = pd.DataFrame(results, columns=["label", "difference", "mantel_r"])
        results["n_syn"] = results.label.map(n_syn)
        return results

    def get_linkage(self, method="ward"):
        """Calculate and cache linkage matrix for the clustering."""
        # Check if we can re-use a condensed vector-form distance matrix
        s = getattr(self, "dists_vect_", squareform(self.dists_.values, checks=False))

        return linkage(s, method=method)

    def compile(
        self,
        join="outer",
        metric="cosine",
        mapper=GraphMapper,
        force_recompile=False,
        exclude_labels=None,
        include_labels=None,
        ignore_unlabeled=True,
        cn_frac_threshold=None,
        augment=None,
        n_batches="auto",
        skip_distance=False,
        verbose=True,
    ):
        """Compile combined connectivity vector and calculate distance matrix.

        Parameters
        ----------
        join :      "inner" | "outer" | "existing"
                    How to combine the dataset connectivity vectors:
                      - "existing" (default) will check if a label exists in
                        theory and use it even if it's not present in the
                        connectivity vectors of all datasets
                      - "inner" will get the intersection of all labels across
                        the connectivity vectors
                      - "outer" will use all available labels
                    Note: if you are using a GraphMapper, you should use "outer"
                    as the mapper will already have filtered out non-matching
                    labels.
        metric :    "cosine" | "Euclidean"
                    Metric to use for distance calculations.
        mapper :    cocoa.Mapper | dict
                    The mapper used to match neuron labels across datasets.
                    Examples are `cocoa.GraphMapper` and `cocoa.SimpleMapper`.
                    See the mapper's documentation for more information.
                    Alternatively, you can also provide a dictionary that maps
                    IDs to labels.
        exclude_labels : str | list of str, optional
                    If provided will exclude given labels from the observation
                    vector. This uses regex!
        include_labels : str | list of str, optional
                    If provided will only include given labels from the
                    observation vector. This uses regex!
        ignore_unlabeled : bool
                    If True (default), will ignore neurons without labels. If
                    False, will treat unlabled neurons as their own label.
        force_recompile : bool
                    If True, will recompile connectivity vectors for each data
                    set even if they already exist.
        augment :   DataFrame, optional
                    An second distance matrix (e.g. from NBLAST) that will be
                    used to augment the connectivity-based scores. Index and
                    columns must contain all the IDs in this clustering.
        n_batches : int | "auto"
                    Number of batches to use for distance calculation. If "auto"
                    will use 1 batch per 100k neurons.
        skip_distance : bool
                    If True, will skip distance calculation. This is useful if
                    you just want to generate the combined connectivity vector
                    (available as `self.vect_`).

        Returns
        -------
        self
                    After compilation the Clustering will have the following
                    additional attributes:
                     - `self.vect_`: the combined connectivity vector
                     - `self.vect_sources_`: the dataset each neuron comes from
                     - `self.vect_labels_`: the label of each neuron
                     - `self.dists_`: the distance matrix (unless `skip_distance=True`)

        """
        if len(self) <= 1:
            raise ValueError("Clustering requires >=2 datasets")

        assert metric in ("cosine", "Euclidean")
        assert join in ("inner", "outer", "existing")

        if include_labels is not None and exclude_labels is not None:
            raise ValueError("Can't provide both `include_labels` and `exclude_labels`")

        if not isinstance(augment, (pd.DataFrame, type(None))):
            raise TypeError(f'`augment` must be DataFrame, got "{type(augment)}"')

        mapper_type = type(mapper) if not isinstance(mapper, type) else mapper
        if not issubclass(mapper_type, BaseMapper) and not isinstance(mapper, dict):
            raise TypeError(f'`mapper` must be a Mapper, got "{mapper_type}"')

        all_ids = np.concatenate([ds.neurons for ds in self.datasets])
        if len(all_ids) > len(list(set(all_ids))):
            print(
                "Warning: clustering contains non-unique IDs! Please be mindful of that when working with the results."
            )

        # First compile datasets if necessary
        for i, ds in enumerate(self.datasets):
            # Recompile if (a) not yet compiled, (b) forced or (c) the current edge list contains types
            if (
                not hasattr(ds, "edges_")
                or force_recompile
                or getattr(ds, "edges_types_used_", False)
            ):
                printv(
                    f'Compiling connectivity vector for "{ds.label}" '
                    f"({ds.type}: {len(ds.neurons)} neurons) [{i + 1}/{len(self.datasets)}]",
                    verbose=verbose,
                )
                _ot = ds.use_types
                ds.use_types = False
                ds.compile()
                ds.use_types = _ot

        # Generate the mappings
        if isinstance(mapper, type):
            mapper = mapper(verbose=verbose)

        if isinstance(mapper, dict):
            self.mappings_ = mapper
        else:
            self.mapper_ = mapper.add_dataset(*self.datasets)
            self.mappings_ = self.mapper_.get_mappings()  # compiles if necessary

        printv("Combining connectivity vectors... ", verbose=verbose, end="")

        # Apply the mappings to the individual datasets
        for ds in self.datasets:
            up = ds.edges_.loc[ds.edges_.post.isin(ds.neurons)].copy()
            down = ds.edges_.loc[ds.edges_.pre.isin(ds.neurons)].copy()

            # Extract the mappings for this dataset (if necessary)
            ds_mappings = extract_mappings(self.mappings_, ds)

            up = _add_types(
                up,
                types=ds_mappings,
                drop_untyped=ignore_unlabeled,  # drop untyped neurons
                col="pre",
                sides=None,
                sides_rel=False,
            )

            down = _add_types(
                down,
                types=ds_mappings,
                drop_untyped=ignore_unlabeled,  # drop untyped neurons
                col="post",
                sides=None,
                sides_rel=False,
            )

            ds.edges_proc_ = pd.concat(
                (
                    up.groupby(["pre", "post"], as_index=False).weight.sum(),
                    down.groupby(["pre", "post"], as_index=False).weight.sum(),
                ),
                axis=0,
            ).drop_duplicates()

        # Find labels that exist in all datasets
        if join == "inner":
            to_use = set(self.datasets[0].edges_proc_.pre.unique().tolist()) | set(
                self.datasets[0].edges_proc_.post.unique().tolist()
            )
            for ds in self.datasets[1:]:
                to_use = to_use & (
                    set(ds.edges_proc_.pre.unique().tolist())
                    | set(ds.edges_proc_.post.unique().tolist())
                )
        elif join in ("outer", "existing"):
            # Get all labels
            to_use = set(self.datasets[0].edges_proc_.pre.unique().tolist()) | set(
                self.datasets[0].edges_proc_.post.unique().tolist()
            )
            for ds in self.datasets[1:]:
                to_use = to_use | set(ds.edges_proc_.pre.unique().tolist())
                to_use = to_use | set(ds.edges_proc_.post.unique().tolist())

            # For each label check if it exists "in theory" in all datasets
            # even if it's not present in the connectivity vectors
            if join == "existing":
                to_use = np.array(list(to_use))
                exists = np.ones(len(to_use), dtype=bool)
                for ds in self.datasets:
                    exists[~ds.label_exists(to_use)] = False
                to_use = set(list(to_use[exists]))

        # Drop the neuron IDs from `to_use` (they may sneak in from the edges)
        if ignore_unlabeled:
            to_use = to_use & set(self.mappings_.values())

        # Convert to array
        to_use = np.array(list(to_use))

        # Exclude labels
        if exclude_labels is not None:
            to_exclude = set()
            for la in make_iterable(exclude_labels):
                to_exclude |= {t for t in to_use if re.match(la, t)}
            if to_exclude:
                printv(
                    f"Excluding {len(to_exclude)} of {len(to_use)} labels: "
                    f"{to_exclude}",
                    verbose=verbose,
                )
                to_use = to_use[~np.isin(to_use, list(to_exclude))]  # keep the list()

        # Include labels
        if include_labels is not None:
            to_include = set()
            for la in make_iterable(include_labels):
                to_include |= {t for t in to_use if re.match(la, t)}
            if to_include:
                printv(
                    f"\nIncluding {len(to_include)} of {len(to_use)} labels: "
                    f"{to_include}",
                    verbose=verbose,
                )
                to_use = to_use[np.isin(to_use, list(to_include))]

        printv(
            f"  Using {len(to_use):,} unique labels for clustering.",
            verbose=verbose,
        )

        # Subset edge lists to these labels
        for ds in self.datasets:
            edges = ds.edges_proc_
            is_up = edges.post.isin(ds.neurons)
            up_shared = edges.pre.isin(to_use)

            is_down = edges.pre.isin(ds.neurons)
            down_shared = edges.post.isin(to_use)

            ds.edges_proc_ = ds.edges_proc_.loc[
                (is_up & up_shared) | (is_down & down_shared)
            ]

        # Generate observation vectors
        adjacencies = []
        sources = []
        labels = []
        for ds in self.datasets:
            edges = ds.edges_proc_
            # Compute only the two blocks we need rather than a full matrix.
            down = (
                edges.loc[edges.pre.isin(ds.neurons) & edges.post.isin(to_use)]
                .groupby(["pre", "post"])
                .weight.sum()
                .unstack(fill_value=0)
                .reindex(index=ds.neurons, columns=to_use, fill_value=0)
            )
            down.columns = pd.MultiIndex.from_tuples(
                [("downstream", c) for c in down.columns]
            )

            up = (
                edges.loc[edges.pre.isin(to_use) & edges.post.isin(ds.neurons)]
                .groupby(["pre", "post"])
                .weight.sum()
                .unstack(fill_value=0)
                .reindex(index=to_use, columns=ds.neurons, fill_value=0)
                .T
            )
            up.columns = pd.MultiIndex.from_tuples(
                [("upstream", c) for c in up.columns]
            )

            adjacencies.append(pd.concat((down, up), axis=1))
            sources += [ds.label] * adjacencies[-1].shape[0]
            labels += ds.get_labels(ds.neurons).tolist()
        vect = pd.concat(adjacencies, axis=0)

        # Make sure the counts fit into VECT_DTYPE (which is kept small to save memory)
        max_count = vect.max().max() if vect.size else 0
        if max_count > np.iinfo(VECT_DTYPE).max:
            raise ValueError(
                f"Connectivity vector contains counts of up to {max_count:,} which "
                f"exceeds the maximum of {np.iinfo(VECT_DTYPE).max:,} for "
                f"{np.dtype(VECT_DTYPE).name}."
            )
        self.vect_ = vect.astype(VECT_DTYPE)
        self.vect_sources_ = np.array(sources)
        self.vect_labels_ = np.array(labels)

        printv("Done.", verbose=verbose)
        printv(
            f"Generated a {self.vect_.shape[0]:,} by {self.vect_.shape[1]:,} observation vector.",
            verbose=verbose,
        )

        # Calculate fraction of connectivity used for the observation vector
        # N.B. we're tracking both ID and dataset in case of non-unique IDs
        syn_counts_before = {}
        for ds in self.datasets:
            syn_counts_before.update(
                {(i, ds.label): n for i, n in ds.syn_counts.items()}
            )
        self.syn_counts_ = syn_counts_before  # track synapse counts

        syn_counts_after = self.vect_.sum(axis=1)
        self.cn_frac_ = syn_counts_after / np.array(
            [
                syn_counts_before[(i, s)]
                for i, s in zip(self.vect_.index, self.vect_sources_)
            ]
        )

        printv(
            f"Using on average {self.cn_frac_.mean():.1%} of neurons' synapses.",
            verbose=verbose,
        )
        printv(
            f"Worst case is keeping {self.cn_frac_.min():.1%} of its synapses.",
            verbose=verbose,
        )

        if cn_frac_threshold is not None:
            keep = (self.cn_frac_.fillna(0) > cn_frac_threshold).values
            printv(
                f"Dropping {(~keep).sum():,} neurons with <= {cn_frac_threshold} "
                "kept connectivity.",
                verbose=verbose,
            )
            self.vect_ = self.vect_.iloc[keep]
            self.vect_sources_ = self.vect_sources_[keep]
            self.vect_labels_ = self.vect_labels_[keep]

        # Calculate distances
        if skip_distance:
            printv("Skipping distance calculation.", verbose=verbose)
            self.dists_ = None
        else:
            self.dists_ = calculate_distance(
                self.vect_,
                augment=augment,
                metric=metric,
                verbose=verbose,
                n_batches=(
                    (self.vect_.shape[0] // 100000 + 1)
                    if n_batches == "auto"  # Start batching after 100k neurons
                    else n_batches
                ),
            )
            self.dists_.columns = self._obs_labels()

        printv("All done.", verbose=verbose)
        return self

    @req_compile
    def to_table(
        self, clusters=None, link_method="ward", orient="neurons", linkage=None
    ):
        """Generate a table in the same the order as dendrogram.

        Parameters
        ----------
        clusters :    iterable, optional
                      Clusters as provided by `extract_clusters`. Must be
                      membership, i.e. `[0, 0, 0, 1, 2, 1, 0, ...]`.
        link_method : str, optional
                      Linkage method for sorting neurons. Ignored if clustering
                      has no `dists_` attribute.
        orient :      "neurons" | "clusters
                      Determines output:
                        - for "neurons" each row will be a neuron
                        - for "clusters" each row will be a ``cluster``
        linkage :     np.ndarray, optional
                      A precomputed linkage matrix. If provided, will use this
                      instead of calculating a new one.

        Returns
        -------
        DataFrame

        """
        assert orient in (
            "neurons",
            "clusters",
        ), 'orient must be "clusters" or "neurons"'

        if orient == "clusters" and clusters is None:
            raise ValueError('Must provide `clusters` when `orient="clusters"`')

        # Turn similarity into distances
        if self.dists_ is not None and link_method is not None:
            x = self.dists_
            if x.values[0, 0] >= 0.999:
                x = 1 - x

            # Generate linkage and extract order
            if not isinstance(linkage, np.ndarray):
                Z = self.get_linkage(method=link_method)
            else:
                Z = linkage
            leafs = leaves_list(Z)
        else:
            leafs = np.arange(self.vect_.shape[0])

        # Generate table
        table = pd.DataFrame()
        table["id"] = self._obs_ids()[leafs]
        table["dataset"] = self.vect_sources_[leafs]

        # Add labels
        labels = {}
        for ds in self.datasets:
            labels.update(
                {
                    (i, ds.label): l
                    for i, l in zip(ds.neurons, ds.get_labels(ds.neurons))
                }
            )
        table["label"] = [
            labels.get((i, s), i) for i, s in zip(table.id, table.dataset)
        ]

        # Neurons without an actual type will show up with their own ID as label
        # Here we set these to None
        table.loc[table.label == table.id.astype(str), "label"] = None

        # Add fraction of connectivity used
        table["cn_frac_used"] = self.cn_frac_.values[leafs]

        # Order in the dendrogram
        table["dend_ix"] = table.index

        # Order in distances
        table["dist_ix"] = leafs

        # Last but not least: add clusters (if provided)
        if clusters is not None:
            if not isinstance(clusters, (np.ndarray, list)):
                raise TypeError(
                    f'Expected `clusters` to be list or array, got "{type(clusters)}".'
                )
            clusters = np.asarray(clusters)
            if clusters.ndim != 1:
                raise ValueError("`clusters` must be a flat list or array")
            if len(clusters) != len(table):
                raise ValueError(f"Got {len(clusters)} for {len(table)} rows")

            table["cluster"] = clusters[leafs]

        return table

    @req_compile
    def to_bigclust_project(
        self,
        path,
        project_name=None,
        description=None,
        include_features=True,
        include_distances=True,
        umap_metrics=("precomputed", "cosine"),
        umap_kwargs=None,
        hover_cols=None,
        neuropil_source=None,
    ):
        """Convert a clustering to a BigClust 2.0 project.

        Returns
        -------
        BigClustProject
            The exported BigClust project helper.
        """
        return BigClustProject.from_clustering(
            self,
            path,
            project_name=project_name,
            description=description,
            include_features=include_features,
            include_distances=include_distances,
            umap_metrics=umap_metrics,
            umap_kwargs=umap_kwargs,
            hover_cols=hover_cols,
            neuropil_source=neuropil_source,
        )

    @req_compile
    def extract_clusters(self, N, out="membership", linkage=None, **kwargs):
        """Extract clusters.

        Parameters
        ----------
        N :     int
                Number of clusters to make.
        out :   'ids' | 'membership' | 'labels'
                Determines the output format:
                    - `ids` returns lists of neuron IDs
                    - `membership` returns a cluster ID for each neuron
                    - `labels` returns lists of neuron labels
        linkage : np.ndarray, optional
                Precomputed linkage matrix. If provided, will use this instead
                of calculating a new one.
        **kwargs
                Keyword arguments passed to `linkage()`.

        Returns
        -------
        See `out` parameter.

        """
        # Turn similarity into distances
        x = self.dists_
        if x.values[0, 0] >= 0.999:
            x = 1 - x
        defaults = CLUSTER_DEFAULTS.copy()
        defaults.update(kwargs)

        # Generate linkage if necessary
        if not isinstance(linkage, np.ndarray):
            Z = self.get_linkage(**defaults)
        else:
            Z = linkage

        cl = cut_tree(Z, n_clusters=N).flatten()
        return self._format_clusters(cl, out)

    def extract_homogeneous_clusters(
        self,
        out="membership",
        method="dendrogram",
        eval_func=EqualBalance(),
        max_dist=None,
        min_dist=None,
        min_dist_diff=None,
        link_method="ward",
        linkage=None,
        verbose=False,
        **kwargs,
    ):
        """Extract homogenous clusters from clustermap or distance matrix.

        Parameters
        ----------
        out :           'ids' | 'membership' | 'labels'
                        Determines the output format:
                         - `ids` returns lists of neuron IDs
                         - `membership` returns a cluster ID for each neuron
                         - `labels` returns lists of neuron labels
        method :        'dendrogram' | 'knn'
                        How to build the tree that is walked:
                         - `dendrogram` (default) uses the full distance matrix
                           (`dists_`) and a classic linkage
                         - `knn` builds a KNN graph from the observation vectors
                           (`vect_`) and runs a neighbourhood-constrained Ward
                           agglomeration instead. Nothing `O(N^2)` is allocated,
                           which makes it the option for large datasets - pair it
                           with `compile(skip_distance=True)`. Note that
                           `min_dist`, `max_dist` and `min_dist_diff` are on a
                           different scale here; see
                           `cocoa.extract_homogeneous_clusters_knn`.
        eval_func :     CompositionCriterion | callable
                        Decides whether a candidate cluster has an acceptable mix
                        of datasets. The default, `EqualBalance`, compares the
                        datasets against each other and so expects them to
                        contribute equally. If your datasets differ in size - e.g.
                        one covers both hemispheres and another only one - use
                        `ProportionalBalance` instead, which compares each dataset
                        against its share of the pool:

                          >>> from cocoa.composition import ProportionalBalance
                          >>> cl.extract_homogeneous_clusters(
                          ...     eval_func=ProportionalBalance()
                          ... )

        min/max_dist :  float
                        Use this to set a range of between-cluster distances at
                        which we are allowed to make clusters.
        link_method :   str
                        Method to use for generating the linkage. Only for
                        `method="dendrogram"`.
        linkage :       np.ndarray, optional
                        Precomputed linkage matrix. If provided, will use this
                        instead of calculating a new one. Only for
                        `method="dendrogram"`.
        **kwargs
                        Only for `method="knn"`: `n_neighbors`, `metric`,
                        `n_components`, `knn`, `random_state` and `monotonic`
                        are passed through to
                        `cocoa.extract_homogeneous_clusters_knn`.

        Returns
        -------
        See `out` parameter.

        """
        if method not in ("dendrogram", "knn"):
            raise ValueError(f'`method` must be "dendrogram" or "knn", got "{method}"')

        if method == "knn":
            # The KNN path only needs the observation vectors, so don't let a
            # cold start compute the distance matrix it exists to avoid
            if getattr(self, "vect_", None) is None:
                self.compile(skip_distance=True)
        elif not hasattr(self, "dists_"):
            self.compile()

        if len(np.unique(self.vect_sources_)) != len(self):
            print("Warning: it appears that dataset labels are not unique")

        if method == "knn":
            cl = extract_homogeneous_clusters_knn(
                self.vect_,
                labels=self.vect_sources_,
                eval_func=eval_func,
                max_dist=max_dist,
                min_dist=min_dist,
                min_dist_diff=min_dist_diff,
                verbose=verbose,
                **kwargs,
            )
        else:
            if kwargs:
                raise TypeError(
                    f"Unexpected keyword argument(s) {sorted(kwargs)} - these are "
                    'only accepted with `method="knn"`.'
                )
            if linkage is None and self.dists_ is None:
                raise ValueError(
                    "This clustering has no distance matrix - it was compiled "
                    "with `skip_distance=True`. Either recompile with distances "
                    'or use `method="knn"`, which works off the observation '
                    "vectors and does not need one."
                )
            cl = extract_homogeneous_clusters(
                self.dists_ if linkage is None else linkage,
                labels=self.vect_sources_,
                eval_func=eval_func,
                link_method=link_method,
                max_dist=max_dist,
                min_dist=min_dist,
                min_dist_diff=min_dist_diff,
                verbose=verbose,
            )

        return self._format_clusters(cl, out)

    @req_compile
    def plot_dendrogram(
        self, color_by="dataset", cmap="tab10", ax=None, linkage=None, **kwargs
    ):
        """Plot dendrogram.

        Parameters
        ----------
        color_by :      "dataset" | "label" | np.ndarray, optional
                        How to color the neurons (i.e. leafs in the dendrogram).
                        If a numpy array must be a list of labels, one for each
                        neuron in the same order as in `Clustering.dists_`.
        cmap :          str | dict
                        Colormap to use for coloring neurons. If a dict, must
                        map `color_by` labels to colors.
        ax :            matplotlib Ax, optional
                        If provided, will plot on this axis.
        linkage :       np.ndarray, optional
                        Precomputed linkage matrix. If provided, will use this
                        instead of calculating a new one.
        **kwargs
                        Keyword arguments are passed to scipy.dendrogram.

        Returns
        -------
        dn :            dict
                        The scipy dendrogram object.

        """
        dists = self.dists_

        # Generate linkage if necessary
        if not isinstance(linkage, np.ndarray):
            Z = self.get_linkage(**CLUSTER_DEFAULTS)
        else:
            Z = linkage

        if ax is None:
            fig, ax = plt.subplots()

        DN_DEFAULTS = {
            "no_labels": True,
            "above_threshold_color": "slategrey",
            "color_threshold": 0,
        }
        DN_DEFAULTS.update(kwargs)
        dn = dendrogram(Z, ax=ax, **DN_DEFAULTS)

        if color_by is not None:
            # Parse color_by
            if color_by == "dataset":
                labels = self.vect_sources_
            elif color_by == "label":
                labels = self.vect_labels_
            elif isinstance(color_by, (np.ndarray, list)):
                labels = np.asarray(color_by)
            else:
                raise TypeError(
                    'Unknown type for `color_by`, must be "dataset", "label" or a list/array of labels'
                )

            if len(labels) != len(dists):
                raise ValueError(
                    "Length of `color_by` must match the number of neurons."
                )

            # Parse cmap
            if isinstance(cmap, str):
                colors = sns.color_palette(cmap, len(np.unique(labels)))
                cmap = dict(zip(np.unique(labels), colors))
            elif isinstance(cmap, dict):
                miss = set(labels) - set(cmap.keys())
                if len(miss):
                    raise ValueError(f"Missing colors for labels: {miss}")
            else:
                raise TypeError(f'Unknown type for `cmap`, got "{type(cmap)}"')

            # Get the leaves list
            ll = leaves_list(Z)
            rectangles = []

            # Collect rectangles
            for i, ix in enumerate(ll):
                rectangles.append(
                    Rectangle(
                        xy=(i * 10 + 1, -0.7), width=8, height=0.7, fc=cmap[labels[ix]]
                    )
                )
            ax.add_collection(PatchCollection(rectangles, match_original=True))

            # Add small padding so we don't cut off the rectangles
            ax.set_ylim(bottom=-0.1)

        return dn

    @req_compile
    def plot_clustermap(
        self, x_labels="{label}_{dataset}", y_labels="{id}", fontsize=4, **kwargs
    ):
        """Plot connectivity distance as cluster heatmap.

        Parameters
        ----------
        x/y_labels :    str
                        Formatting for tick labels on x- and y-axis, respectively.
                        Possible values are "id", "label" and "dataset".
        fontsize :      int | float | None
                        Fontsize for tick labels. If `None`, will remove labels.
        **kwargs
                        Keyword arguments are passed to seaborn.clustermap

        Returns
        -------
        cm :            sns.clustermap
                        The distances are available via ``cm.data``

        """
        dists = self.dists_
        Z = self.get_linkage(**CLUSTER_DEFAULTS)

        # We seem to sometimes get negative cluster distances which dendrogram()
        # does not like - perhaps something to do with neurons not having any
        # shared connectivity? Anywho: let's set distances to zero
        Z[Z[:, 2] < 0, 2] = 0

        row_colors = [_percent_to_color(v) for v in self.cn_frac_.values]

        ds_dict = {i: ds.label for ds in self.datasets for i in ds.neurons}
        ds_cmap = dict(
            zip(
                [ds.label for ds in self.datasets],
                sns.color_palette("muted", len(self.datasets)),
            )
        )
        col_colors = [ds_cmap.get(ds_dict.get(i), "k") for i in dists.index]

        label_dict = {}
        for ds in self.datasets:
            label_dict.update(dict(zip(ds.neurons, ds.get_labels(ds.neurons))))

        cm = sns.clustermap(
            dists,
            cbar_pos=None,
            cmap="Greys_r",
            row_colors=row_colors,
            col_colors=col_colors,
            row_linkage=Z,
            col_linkage=Z,
            **kwargs,
        )
        ax = cm.ax_heatmap
        ix = cm.dendrogram_row.reordered_ind
        ax.set_xticks(np.arange(len(dists)) + 0.5)
        ax.set_yticks(np.arange(len(dists)) + 0.5)

        if fontsize is None:
            ax.set_xticklabels([])
            ax.set_yticklabels([])
        else:
            xl = [
                x_labels.format(dataset=ds_dict[i], label=label_dict[i], id=i)
                for i in dists.index.values[ix]
            ]
            yl = [
                y_labels.format(dataset=ds_dict[i], label=label_dict[i], id=i)
                for i in dists.index.values[ix]
            ]
            ax.set_xticklabels(xl, fontsize=fontsize)
            ax.set_yticklabels(yl, fontsize=fontsize)

        # Bring back the scale for one of the dendrograms
        ax_d = cm.ax_col_dendrogram
        ax_d.set_axis_on()
        ax_d.spines["left"].set_visible(True)
        ylim = ax_d.get_ylim()
        if ylim[1] <= 0.1:
            interval = 0.05
            rnd = 2
        elif ylim[1] <= 0.3:
            interval = 0.1
            rnd = 1
        elif ylim[1] <= 2:
            interval = 0.2
            rnd = 1
        elif ylim[1] <= 5:
            interval = 1
            rnd = 0
        else:
            interval = 5
            rnd = 0
        ticks = np.arange(0, round(ylim[1], 1) + interval, interval)
        ax_d.set_yticks(ticks)
        ax_d.set_yticklabels(ticks.round(rnd), size=5)
        ax_d.set_ylim(ylim)

        plt.tight_layout()

        return cm

    @req_compile
    def plot_umap(self, ax=None, umap_kwargs=None, **kwargs):
        """Plot neurons as a UMAP scatter plot using the connectivity distances.

        Requires the `umap-learn` package to be installed::

            pip install umap-learn

        Parameters
        ----------
        ax :            matplotlib Ax, optional
                        If provided, will plot on this axis.
        umap_kwargs :   dict, optional
                        A dictionary of keyword arguments passed to UMAP's
                        constructor.
        **kwargs
                        Keyword arguments are passed to the scatter function.

        Returns
        -------
        ax :            matplotlib Ax
                        The axis containing the plot.
        xy :            np.ndarray
                        The 2D coordinates of each neuron. Will match
                        the order in `Clustering.dists_`.

        """
        try:
            import umap
        except ModuleNotFoundError:
            raise ModuleNotFoundError("Please install `umap-learn` to use this method")

        defaults = dict(metric="precomputed", random_state=42)

        if umap_kwargs is not None:
            defaults.update(umap_kwargs)

        if defaults.get("random_state") is not None and "n_jobs" not in defaults:
            defaults["n_jobs"] = 1  # avoids warning about multiple threads

        umap_model = umap.UMAP(**defaults)
        xy = umap_model.fit_transform(self.dists_)

        if ax is None:
            fig, ax = plt.subplots()

        sns.scatterplot(x=xy[:, 0], y=xy[:, 1], hue=self.vect_sources_, ax=ax, **kwargs)

        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")

        sns.despine(trim=True)
        plt.tight_layout()

        return ax, xy

    @req_compile
    def plot_cn_frac(self, split=True, bins=None):
        """Plot fraction of connectivity used.

        Parameters
        ----------
        split :     bool
                    If True, will split datasets into individual graphs.
        bins
        """
        if isinstance(bins, type(None)):
            bins = bins = np.arange(0, 1.05, 0.05)

        if split:
            fig, axes = plt.subplots(nrows=len(self), sharex=True)

            for i, ds in enumerate(self.datasets):
                this = self.cn_frac_.loc[ds.neurons]
                axes[i].hist(
                    this.values,
                    bins=bins,
                    color="k",
                    density=True,
                    width=(bins[1] - bins[0]) * 0.95,
                )
                axes[i].set_ylabel(ds.label)
        else:
            fig, ax = plt.subplots()
            ax.hist(
                self.cn_frac_.values,
                bins=bins,
                color="k",
                width=(bins[1] - bins[0]) * 0.95,
            )
            axes = [ax]

        axes[-1].set_xlabel("fraction of connectivity used")

        sns.despine(trim=True)
        plt.tight_layout()

        return axes

    @req_compile
    def interactive_dendrogram(
        self, clusters=None, labels=None, link_method="ward", open=True, **kwargs
    ):
        """Make an interactive dendrogram using plotly dash.

        Parameters
        ----------

        """

        from .app import interactive_dendrogram

        app = interactive_dendrogram(
            self.dists_,
            clusters=clusters,
            labels=labels,
            symbols=self.vect_sources_,
            marks=self.dists_.index.astype(str),
            linkage_method=link_method,
        )

        defaults = dict(debug=False, port="8051")
        defaults.update(kwargs)

        app.run_server(**defaults)

        if open:
            pass

        return app

    def remove_low_cn(self, threshold=0, recompile=False, inplace=False):
        """Drop neurons with less than `threshold` connectivity going into
        the clustering.

        Parameters
        ----------
        threshold :     float [0-1]
                        Connectivity fraction threshold for dropping neurons.
        recompile :     bool
                        For very large clusterings it can be faster to just
                        recompile without the offending neurons instead of
                        making copies of all the data.
        inplace :       bool
                        If True, will drop neurons inplace. If False, will
                        return a copy.

        """
        if not hasattr(self, "dists_"):
            raise ValueError("Must run .compile() first.")

        cl = self
        if not inplace:
            cl = cl.copy()

        to_drop = (cl.cn_frac_.fillna(0) <= threshold).values

        print(
            f"Dropping {to_drop.sum():,} ({to_drop.sum() / to_drop.shape[0]:.1%}) "
            "neurons from the clustering.",
            flush=True,
        )

        cl.dists_ = cl.dists_.loc[~to_drop, ~to_drop]
        cl.vect_ = cl.vect_.loc[~to_drop]
        cl.vect_sources_ = cl.vect_sources_[~to_drop]
        cl.vect_labels_ = cl.vect_labels_[~to_drop]
        cl.cn_frac_ = cl.cn_frac_[~to_drop]

        return cl

    def split(self, x):
        """Split this clustering.

        Parameters
        ----------
        x :     int | iterable
                How to split:
                 - `integer` will split into N clusters by cutting the dendrogram
                 - `iterable` must provide a label for each neuron

        Returns
        -------
        list
                List of Clusterings.

        """
        if not hasattr(self, "dists_"):
            raise ValueError("Must run .compile() first.")

        if isinstance(x, int):
            x = self.extract_clusters(x)

        if not isinstance(x, (list, np.ndarray)):
            raise TypeError(f'`x` must be integer or iterable, got "{type(x)}".')

        if len(x) != len(self.dists_):
            raise ValueError(f"Got {len(x)} labels for {len(self.dists_)} neurons.")

        for l in x:
            pass


def _percent_to_color(x):
    """Take fraction and turn into color category."""
    if x < 0.1:
        c = "red"
    elif x < 0.3:
        c = "orange"
    elif x < 0.5:
        c = "yellow"
    else:
        c = "g"
    return mcl.to_rgb(c)


def generate_clustering(
    fw=None,
    hb=None,
    mcns=None,
    manc=None,
    split_lr=True,
    ignore_hb_l=True,
    live_annot=False,
    upstream=True,
    downstream=True,
    fw_cn_object=None,
    fw_materialization=783,
    exclude_queries=False,
    mcns_cn_object=None,
    hemibrain_cn_object=None,
    manc_cn_object=None,
    clear_caches=False,
):
    """Shortcut for generating a clustering on the pre-defined datasets.

    Parameters
    ----------
    fw :        str | int | list thereof
                FlyWire root ID(s) or cell type(s). Will automatically be split
                into left and right. See also `split_lr` parameter.
    hb :        str | int | list thereof
                Hemibrain body ID(s) or cell type(s). Will automatically be split
                into left and right. See also `split_lr` parameter.
    mcns :      str | int | list thereof
                MaleCNS body ID(s) or cell type(s). Will automatically be split
                into left and right. See also `split_lr` parameter.
    manc :      str | int | list thereof
                MaleVNC body ID(s) or cell type(s). Will automatically be split
                into left and right. See also `split_lr` parameter.
    split_lr :  bool
                If True, will automatically divvy up neurons into separate left
                and right datasets.
    ignore_hb_l : bool
                If True (default), will ignore left hemisphere Hemibrain neurons.
    live_annot : bool
                Whether to use live annotations for all datasets. This is equivalent
                to setting the `meta_source` parameter of the dataset classes to
                `flytable` or `clio`. Please note that this may require special
                permissions!
    upstream :  bool
                Whether to use input connectivity.
    downstream : bool
                Whether to use output connectivity.
    fw_cn_object : str
                Path to or DataFrame containing FlyWire edge list.
    fw_materialization : int
                Materialization to use for FlyWire. Must match `fw_cn_object` if
                that is provided.
    mcns/hb/mcns_cn_object : str | pd.DataFrame
                Either a DataFrame or path to a `.feather` connectivity file which
                will be loaded into a DataFrame. The DataFrame is expected to
                come from `neuprint.fetch_adjacencies` and include all relevant
                IDs.

    """
    datasets = []

    if fw is not None:
        if clear_caches:
            FlyWire().clear_cache()

        # Use the dataset to parse `fw` into root IDs
        fw = FlyWire(
            meta_source="flytable" if live_annot else "github",
            upstream=upstream,
            downstream=downstream,
            label="FW",
            cn_object=fw_cn_object,
            materialization=fw_materialization,
        ).add_neurons(fw)
        # Now split into left/right
        if split_lr:
            fw_ann = fw.get_annotations()
            is_left = np.isin(
                fw.neurons, fw_ann[fw_ann.side == "left"].root_id.astype(int)
            )
            fw_left = FlyWire(
                meta_source="flytable" if live_annot else "github",
                upstream=upstream,
                downstream=downstream,
                label="FwL",
                cn_object=fw_cn_object,
                exclude_queries=exclude_queries,
                materialization=fw_materialization,
            ).add_neurons(np.array(fw.neurons)[is_left])
            fw_right = FlyWire(
                meta_source="flytable" if live_annot else "github",
                upstream=upstream,
                downstream=downstream,
                label="FwR",
                cn_object=fw_cn_object,
                exclude_queries=exclude_queries,
                materialization=fw_materialization,
            ).add_neurons(np.array(fw.neurons)[~is_left])

            if len(fw_left.neurons):
                datasets.append(fw_left)
            if len(fw_right.neurons):
                datasets.append(fw_right)
        elif len(fw.neurons):
            datasets.append(fw)

    if hb is not None:
        if clear_caches:
            Hemibrain().clear_cache()

        # Use the dataset to parse `hb` into body IDs
        hb = Hemibrain(
            meta_source="flytable" if live_annot else "github",
            upstream=upstream,
            downstream=downstream,
            cn_object=hemibrain_cn_object,
            label="HB",
        ).add_neurons(hb)

        # Now split into left/right
        if split_lr:
            hb_ann = hb.get_annotations()
            is_left = np.isin(
                hb.neurons, hb_ann[hb_ann.side == "left"].bodyId.astype(int)
            )

            if any(is_left) and not ignore_hb_l:
                datasets.append(
                    Hemibrain(
                        meta_source="flytable" if live_annot else "github",
                        upstream=upstream,
                        downstream=downstream,
                        exclude_queries=exclude_queries,
                        cn_object=hemibrain_cn_object,
                        label="HbL",
                    ).add_neurons(np.array(hb.neurons)[is_left])
                )

            if any(~is_left):
                datasets.append(
                    Hemibrain(
                        meta_source="flytable" if live_annot else "github",
                        upstream=upstream,
                        downstream=downstream,
                        exclude_queries=exclude_queries,
                        cn_object=hemibrain_cn_object,
                        label="HbR",
                    ).add_neurons(np.array(hb.neurons)[~is_left])
                )
        elif len(hb.neurons):
            datasets.append(hb)

    if mcns is not None:
        if clear_caches:
            MaleCNS().clear_cache()

        # Use the dataset to parse `mcns` into body IDs
        mcns = MaleCNS(
            upstream=upstream,
            downstream=downstream,
            label="Mcns",
            meta_source="clio" if live_annot else "neuprint",
        ).add_neurons(mcns)

        # Now split into left/right
        if split_lr:
            mcns_ann = mcns.get_annotations()

            if "rootSide" in mcns_ann.columns:
                mcns_ann["somaSide"] = mcns_ann.somaSide.fillna(mcns_ann.rootSide)

            is_left = np.isin(
                mcns.neurons,
                mcns_ann[mcns_ann.somaSide.isin(["left", "L"])].bodyId.astype(int),
            )
            mcns_left = MaleCNS(
                upstream=upstream,
                downstream=downstream,
                label="McnsL",
                cn_object=mcns_cn_object,
                meta_source="clio" if live_annot else "neuprint",
                exclude_queries=exclude_queries,
            ).add_neurons(np.array(mcns.neurons)[is_left])
            mcns_right = MaleCNS(
                upstream=upstream,
                downstream=downstream,
                label="McnsR",
                cn_object=mcns_cn_object,
                meta_source="clio" if live_annot else "neuprint",
                exclude_queries=exclude_queries,
            ).add_neurons(np.array(mcns.neurons)[~is_left])

            if len(mcns_left.neurons):
                datasets.append(mcns_left)
            if len(mcns_right.neurons):
                datasets.append(mcns_right)
        elif len(mcns.neurons):
            datasets.append(mcns)

    if manc is not None:
        if clear_caches:
            MaleVNC().clear_cache()

        # Use the dataset to parse `hb` into body IDs
        manc = MaleVNC(
            upstream=upstream,
            downstream=downstream,
            cn_object=manc_cn_object,
            label="MANC",
        ).add_neurons(manc)

        # Now split into left/right
        if split_lr:
            manc_ann = manc.get_annotations()
            is_left = np.isin(
                manc.neurons,
                manc_ann[
                    (manc_ann.somaSide == "LHS") | (manc_ann.rootSide == "LHS")
                ].bodyId.astype(int),
            )

            if any(is_left):
                datasets.append(
                    MaleVNC(
                        upstream=upstream,
                        downstream=downstream,
                        exclude_queries=exclude_queries,
                        cn_object=manc_cn_object,
                        label="MancL",
                    ).add_neurons(np.array(manc.neurons)[is_left])
                )

            if any(~is_left):
                datasets.append(
                    MaleVNC(
                        upstream=upstream,
                        downstream=downstream,
                        exclude_queries=exclude_queries,
                        cn_object=manc_cn_object,
                        label="MancR",
                    ).add_neurons(np.array(manc.neurons)[~is_left])
                )
        elif len(manc.neurons):
            datasets.append(manc)

    if not len(datasets):
        raise ValueError("Must provide IDs for at least one dataset")

    return Clustering(datasets)
