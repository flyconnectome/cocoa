"""
The Mapper generates a mapping between all the datasets involved by turning
all known type labels and synonyms into a graph and then trying to find
the minimal connected components of the graph.

The rule is this:
- for each neuron find *a* shortest path to a neuron in the other datasets (if it exists)
- keep only the shortest paths in the graph
- use the connected components of the graph to map labels between datasets

Some examples:

FlyWire left vs hemibrain:

720575940636053594 --> AOTU008a ------|
                                      v
720575940623374218 --> AOTU008b --> AOTU008
                                      ^
861237679-----------------------------|

FlyWire left vs right:

720575940643300974(L) --> AOTU008a --------|
                             ^             |
                             |             |
                             v             v
720575940622365991(R) --> AOTU008a --- > AOTU008
                                           ^ ^
720575940623374218(L) --> AOTU008b --------| |
                             ^               |
                             |               |
                             v               |
720575940629805327(R) --> AOTU008b ----------|

Note how we can map AOTU008a and AOTU008b between the two datasets without having
to go through AOTU008. This is because we have a direct mapping between AOTU008a and AOTU008b.


FlyWire left vs right vs hemibrain:

720575940643300974(L) --> AOTU008a --------|
                             ^             |
                             |             |
                             v             v
720575940622365991(R) --> AOTU008a ----> AOTU008 <----- 861237679
                                           ^ ^
720575940623374218(L) --> AOTU008b --------| |
                             ^               |
                             |               |
                             v               |
720575940629805327(R) --> AOTU008b ----------|

In this scenario, we need to go through AOTU008 to map AOTU008a and AOTU008b between the two datasets.

Each dataset is responsible for generating its own intrinsic mappings, which are then combined
in the mapper. The mapper then trims the graph to only include the shortest paths between datasets
and uses the connected components to assign labels that map between datasets.

"""

import os
import uuid
import functools
import itertools

import networkx as nx
import numpy as np
import pandas as pd

from numbers import Number
from collections import Counter
from abc import abstractmethod
from joblib import Parallel, delayed

from .datasets.core import DataSet
from .utils import collapse_neuron_nodes, printv


# TODO:
# - add method to quickly plot/export the graph with labels & annotations
# - add `use_sides` option (basically adding e.g. _L to the types)
# - add some quality control functions:
#   - labels with mismatch in numbers of neurons between datasets
#   - large groups of unmatched labels


def mark_stale(func):
    """Decorator to mark the instance as stale after a method has been called."""

    def wrapper(self, *args, **kwargs):
        res = func(self, *args, **kwargs)
        self._stale = True
        return res

    return wrapper


def with_verbosity(func):
    """Decorator to let a `verbose` keyword temporarily override `self.verbose`."""

    @functools.wraps(func)
    def wrapper(self, *args, verbose=None, **kwargs):
        old_verbose = self.verbose
        if verbose is not None:
            self.verbose = verbose
        try:
            return func(self, *args, **kwargs)
        finally:
            self.verbose = old_verbose

    return wrapper


def _split_prefixed_id(key):
    """Split a "{dataset}:{id}" mapping key into its parts.

    Returns a `(dataset_type, id)` tuple where the ID is cast to an integer if
    possible - that's what e.g. `DataSet.get_sides()` is keyed by.
    """
    dataset, _, id = key.partition(":")
    try:
        return dataset, int(id)
    except ValueError:
        return dataset, id


class BaseMapper:
    """Abstract base class for mappers."""

    _CACHE = {}

    def __init__(self, *datasets, verbose=True):
        self.verbose = verbose
        self._stale = True
        self.datasets = []
        self.add_dataset(*datasets)

    def __repr__(self):
        s = f"{self.type} with {len(self)} datasets"
        if len(self):
            s += ":"
            for ds in self.datasets:
                s += f"\n  {type(ds)}"
        return s

    def __len__(self):
        return len(self.datasets)

    def __str__(self):
        return self.__repr__()

    @property
    def type(self):
        return str(type(self))[:-2].split(".")[-1]

    @property
    def mappings_inv_(self):
        """Inverted mappings."""
        m = {}
        for k, v in self.mappings_.items():
            m[v] = m.get(v, []) + [k]
        return m

    @mark_stale
    def add_dataset(self, *datasets, skip_existing=True):
        """Add dataset(s)."""
        for ds in datasets:
            # We expect either an instance of a dataset or a dataset type
            if isinstance(ds, DataSet):
                dstype = type(ds)
            elif issubclass(ds, DataSet):
                dstype = ds
                ds = ds()  # initialise the dataset
            else:
                raise TypeError(f'Expected dataset(s), got "{type(ds)}"')
            # Check if we already have this dataset
            if dstype in [type(d) for d in self.datasets]:
                if skip_existing:
                    continue
                else:
                    # Pop the existing dataset
                    self.datasets = [d for d in self.datasets if type(d) != dstype]
                    # Mark as stale
                    self._stale = True
            self.datasets.append(ds)

        return self

    def report(self, *args, **kwargs):
        """Print a report."""
        if getattr(self, "verbose", False):
            print(*args, **kwargs)

    def get_mappings(self, strip_prefix=False):
        """Get mappings. Compile if necessary.

        Parameters
        ----------
        strip_prefix : bool
                       By default, mappings are keyed as {"dataset:id": label}.
                       If True, will strip the dataset prefix from the IDs and
                       convert the IDs to integers.

        Returns
        -------
        mappings : dict
                   Dictionary with mappings between IDs and labels.

        """
        if not hasattr(self, "mappings_") or self._stale:
            self.compile()

        if not strip_prefix:
            return self.mappings_
        else:
            return {_split_prefixed_id(k)[1]: v for k, v in self.mappings_.items()}

    def get_dataset_mappings(self, dataset):
        """Get mappings for the given dataset.

        Internally, we store mappings as `{"{dataset}:{id}": label}` to account
        for the same ID existing in multiple datasets. This method will return
        a dictionary with the mappings for the given dataset without the
        prefix.
        """
        if isinstance(dataset, DataSet):
            dataset = dataset.type
        elif not isinstance(dataset, str):
            raise ValueError("`dataset` must be a dataset type or label.")

        mappings = self.get_mappings()
        return {
            k.split(":")[1]: v
            for k, v in mappings.items()
            if k.startswith(f"{dataset}:")
        }

    def get_label_counts(self, split_sides=False, label_suspicious=True):
        """Get label counts per dataset.

        Parameters
        ----------
        split_sides : bool
                      If True, will split the counts by side (if available).
        label_suspicious : bool
                        If True, will check for labels that are suspiciously different
                        between datasets.

        Returns
        -------
        counts : pd.DataFrame
                 DataFrame with label counts per dataset.

        """
        if not hasattr(self, "mappings_") or self._stale:
            self.compile()

        # Invert the mappings
        # N.B. the keys are "{dataset}:{id}" - we must not look these up in `graph_`
        # because that graph contains collapsed neuron groups ("group_0", ...), not
        # individual neurons.
        mappings = [(_split_prefixed_id(k), v) for k, v in self.mappings_.items()]

        counts = pd.DataFrame()
        counts["label"] = list(set(self.mappings_.values()))

        # Track which column(s) belong to which dataset so we don't have to
        # guess from the column names further down
        ds_columns = {}
        # Only one dataset per type - same as in `.compile()`
        for ds in self._unique_datasets:
            ds_columns[ds.label] = []
            if not split_sides:
                n = Counter(l for (t, _), l in mappings if t == ds.type)
                counts[ds.label] = [n[l] for l in counts.label]
                ds_columns[ds.label].append(ds.label)
            else:
                # Get sides for all neurons; these are keyed by raw (unprefixed) ID
                sides = ds.get_sides(None)
                n = Counter(
                    (l, sides.get(i, None)) for (t, i), l in mappings if t == ds.type
                )
                for side in set(sides.values()):
                    # Skip side if unclear
                    if side in (None, "", np.nan, "na"):
                        continue

                    col = f"{ds.label}_{side}"
                    counts[col] = [n[(l, side)] for l in counts.label]
                    ds_columns[ds.label].append(col)

        if label_suspicious:
            # Check for labels that are suspiciously different between datasets
            counts["suspicious"] = False
            is_center = {
                c: c.endswith(("_C", "_M", "_center"))
                for cols in ds_columns.values()
                for c in cols
            }
            for ds1, ds2 in itertools.permutations(ds_columns, 2):
                for c1, c2 in itertools.product(ds_columns[ds1], ds_columns[ds2]):
                    # Make sure we don't compare e.g. "center" with "left"
                    if is_center[c1] != is_center[c2]:
                        continue
                    ratio = counts[[c1, c2]].min(axis=1) / counts[[c1, c2]].max(
                        axis=1
                    )
                    counts.loc[ratio < 0.5, "suspicious"] = True

        return counts

    def get_subgraph(self, nodes, full_graph=False):
        """Compiles a subgraph around the given nodes.

        This can be useful for inspecting the graph around a specific label.

        Parameters
        ----------
        nodes : list
                List of nodes to include in the subgraph.
        full_graph : bool
                If True will return the full subgraph where neurons aren't collapsed
                into group.

        Returns
        -------
        G : nx.Graph
            Subgraph including the given nodes and anything directly or indirectly
            connected to them.

        """
        if not hasattr(self, "graph_"):
            raise ValueError("Must compile first.")

        G = self.graph_ if not full_graph else self.graph_full_.to_undirected()

        if isinstance(nodes, (str, Number)):
            nodes = [nodes]

        miss = [n for n in nodes if n not in G]
        if any(miss):
            raise ValueError(f"Nodes {miss} not found in the graph.")

        # Collect all connected components that contain the given nodes
        nbunch = []
        for ccn in nx.connected_components(G):
            if any(n in ccn for n in nodes):
                nbunch.extend(ccn)

        # Generate subgraph
        G = G.subgraph(nbunch).copy()

        # To facilitate inspection, we will add source labels to the edges
        edge_sources = {}
        for e in G.edges(data=True):
            edge_sources[(e[0], e[1])] = []
            for k, v in e[2].items():
                if "type" in k.lower() and v is True:
                    edge_sources[(e[0], e[1])].append(k)

        nx.set_edge_attributes(
            G, {k: ",".join(v) for k, v in edge_sources.items()}, name="edge_sources"
        )

        return G

    def validate_dataset(self, ds):
        """Validate dataset(s)."""
        if isinstance(ds, (list, tuple)):
            for d in ds:
                self.validate_dataset(d)
            labels = [d.label for d in ds]
            if len(set(labels)) != len(labels):
                raise ValueError("All datasets must have unique labels.")
        else:
            # We expect either an instance of a dataset or a dataset type
            if not isinstance(ds, DataSet) and not issubclass(ds, DataSet):
                raise TypeError(f'Expected dataset(s), got "{type(ds)}"')

    @property
    def _unique_datasets(self):
        """Datasets with only one per dataset type.

        Having e.g. two FlyWire datasets is redundant because they will have
        the same labels.
        """
        return list({type(d): d for d in self.datasets}.values())

    @mark_stale
    def clear_cache(self):
        """Clear mappings."""
        self._CACHE.clear()

    @abstractmethod
    def compile(self, force_rebuild=False):
        """Build mappings between datasets.

        This method must:
         - be decorated with `@with_verbosity` so that it accepts a `verbose`
           keyword which, if not `None`, overrides `self.verbose` for the call
         - return a `{id: label}` dictionary
        """
        pass


class SimpleMapper(BaseMapper):
    """A mapper that uses simple string matching to map labels between datasets.

    Parameters
    ----------
    *datasets
                    List of datasets to map between. Alternatively, use the
                    `.add_dataset()` method to add datasets.
    strict :        bool
                    If False (default), will try to establish a mapping greedily
                    by looking for matching labels. If True, will only match labels
                    that are meant to be match - e.g. FlyWire "cell_type" to
                    maleCNS "flywire_type".
    verbose :       bool
                    If True, will print progress messages.
    """

    # Class-level cache for mappings
    _CACHE = {}

    @with_verbosity
    def compile(self, force_rebuild=False):
        """Build mappings between datasets.

        Parameters
        ----------
        force_rebuild : bool
                        By default, Mappers cache mappings between datasets. Use this
                        parameter to ignore any cached data and force a rebuild. Also
                        clears the cache for the individual datasets.
        verbose :       bool, optional
                        If provided, overrides `self.verbose` for this call only.

        """
        if not self.datasets:
            raise ValueError("No datasets to map between.")

        # N.B. that we really only need one dataset per dataset type! E.g. having two
        # FlyWire datasets is redundant because they will have the same labels.
        # In the future, we could implement "hemispheres", i.e. FlyWire left vs right
        # but the assumption is that the primary labels should already be the same.
        datasets = self._unique_datasets

        # Check if we already have a mapping for this combination of datasets
        # N.B. includes settings such as `meta_source` that change the labels
        ds_identifier = tuple(sorted(d._label_key() for d in datasets))
        ds_string = ", ".join([d.label for d in datasets])
        if ds_identifier in self._CACHE and not force_rebuild:
            self.report(
                f"Using cached across-dataset mapping for {ds_string}.",
                flush=True,
            )
            # Copy the mappings to the current instance
            other = self._CACHE[ds_identifier]
            for attr in ("mappings_",):
                if hasattr(other, attr):
                    setattr(self, attr, getattr(other, attr))

            return self

        # Clear dataset caches if we're forcing a rebuild
        # This will clear e.g. cached annotations
        if force_rebuild:
            for ds in self.datasets:
                ds.clear_cache()

        self.report(
            f"Building across-dataset mapping for {ds_string}... ",
            end="",
            flush=True,
        )
        # Get labels for all datasets
        mappings = {}
        for ds in datasets:
            # Here we simply grab all available labels in the dataset
            # These are `{id: label}` dictionarys which should be equivalent
            # to the "primary" labels in the label graph.
            # N.B. that we are prefixing the IDs with the dataset type to avoid
            # any potential conflicts where the same ID across multiple datasets.
            mappings.update(
                {f"{ds.type}:{n}": label for n, label in ds.get_labels(None).items()}
            )

        # Depending on the combination of datasets, we may have to collapse some of the labels.
        # For example, if FlyWire contains a `PS008,PS009` label, we will have to collapse
        # those two labels in the `hemibrain` (if present).
        # `collapse_types` will be a dictionary containing e.g.
        # {"PS009": "PS008,PS009", "PS008": "PS008,PS009"}
        collapse_types = {
            c: cc
            for cc in list(mappings.values())
            for c in cc.split(",")
            if ("," in cc)
        }

        # Update labels for collapsed types
        self.mappings_ = {k: collapse_types.get(v, v) for k, v in mappings.items()}
        self.report("Done.", flush=True)

        self._CACHE[ds_identifier] = self
        self._stale = False
        return self


class GraphMapper(BaseMapper):
    """A mapper using a label graph to map between datasets.

    This mapper generates a graph consisting of `id->label(s)` and `label-labels`
    edges, where the latter indicates either synonyms or less granular labels.

    We then process that graph to maximize the number of connected components
    (= maximize granularity of labels) while ensuring that we maintain a
    mapping between all involved datasets where possible.

    This relies on the individual datasets providing sensible labels graphs.
    See their `.compile_label_graph()` methods for more information.

    Parameters
    ----------
    *datasets
                    List of datasets to map between. Alternatively, use the
                    `.add_dataset()` method to add datasets.
    allow_indirect :  bool
                    If True, will allow mappings that go through other neurons. For example:

                      `MaleCNS:12345` -> `mcns_group_12345` -> `MaleCNS:54321` -> `AOTU001` -> `FlyWire:727891231`
                       (MCNS neuron)          (label)           (MCNS neuron)      (label)       (FlyWire neuron)

    strict :        bool
                    If False (default), will try to establish a mapping greedily
                    by looking for matching labels. If True, will only match labels
                    that are meant to be a match - e.g. FlyWire "cell_type" to
                    maleCNS "flywire_type" or FlyWire "male_cns_type" to male CNS "type".
    labels :        "first" | "all" | "id" | "random"
                    Determines how the label for a group of cross-matched neurons is chosen:
                      - "first" (default): the alphabetically first label in the group is used
                      - "all": all labels in the group are used, separated by commas
                      - "id": the lowest ID of the neurons in the group is used; non-unique
                        IDs are ignored
                      - "random": each group gets a random UUID; this is not deterministic
                        across runs!
    verbose :       bool
                    If True, will print progress messages.

    """

    # Class-level cache for mappings
    _CACHE = {}

    # TODOs:
    # - use direct mappings where available (e.g. the "hb123456" hemibrain types in FlyWire)

    def __init__(
        self,
        *datasets,
        allow_indirect=False,
        strict=False,
        labels="first",
        verbose=True,
    ):
        assert labels in ("first", "all", "random", "id"), "labels must be either 'first' or 'all'."

        self.strict = strict
        self._synonyms = {}
        self._graph_processors = []
        self._bad_labels = []
        self._good_labels = []
        self._label_mode = labels
        self.allow_indirect = allow_indirect
        super().__init__(*datasets, verbose=verbose)

    @mark_stale
    def add_synonym(self, label, synonym):
        """Add a synonym to the mapping.

        Parameters
        ----------
        label : str
                The label to add a synonym to.
        synonym : str
                The synonym to add.

        """
        self._synonyms[label] = self._synonyms.get(label, set()) | {synonym}
        return self

    @mark_stale
    def add_bad_labels(self, labels):
        """Add bad label(s) that should be ignored for the mapping."""
        if not isinstance(labels, (list, set, tuple, np.ndarray)):
            labels = [labels]

        self._bad_labels.extend(labels)
        return self

    @mark_stale
    def add_good_labels(self, labels):
        """Add good label(s) that should be included in the mapping even if they aren't present in all datasets."""
        if not isinstance(labels, (list, set, tuple, np.ndarray)):
            labels = [labels]

        self._good_labels.extend(labels)
        return self

    @mark_stale
    def add_graph_processor(self, processor):
        """Add a graph processor to the mapping.

        The processor is run after the graphs from individual datasets have
        been combined and before the mappings are generated. The processor
        should accept a graph as input and return a graph.

        This can be useful to e.g. add manual synonyms or to remove known
        pathological connections.

        IMPORTANT: the in- and output graph will be a directed graphs!
        E.g. the direction should be "node" -> "label".

        """
        if not callable(processor):
            raise ValueError("Processor must be callable.")

        self._graph_processors.append(processor)

        return self

    # Attributes produced by `.compile()` that are worth caching
    _CACHED_ATTRS = ("mappings_", "graph_", "graph_full_", "graph_grp_")

    def _dataset_graph(self, ds):
        """Compile the label graph for a single dataset and prep it for merging.

        This is shared between the single- and the multi-dataset code paths so
        that both produce graphs with the same node naming and attributes.
        """
        # Compile the label graph for this dataset
        G = ds.compile_label_graph(which_neurons="all", strict=self.strict)

        # Drop bad labels from the graph (if not present will be silently ignored)
        G.remove_nodes_from(self._bad_labels)

        # We may run into issues if the same ID exists in multiple datasets (e.g. MaleCNS & MaleVNC)
        # To account for that, we will prefix node IDs with the dataset type - e.g. "MaleCNS:12345"
        nx.relabel_nodes(
            G,
            {n: f"{ds.type}:{n}" for n in G.nodes if G.nodes[n].get("type", None)},
            copy=False,
        )

        # Here we set e.g. "FWR=True" so we can later identify which dataset(s)
        # a node belongs to. N.B. this can be multiple in case of labels!
        nx.set_node_attributes(G, True, ds.label)
        # Also set a normal node attribute for the neurons in this dataset
        # (this is mainly for convenience when inspecting the graph)
        neurons = [n for n in G.nodes if G.nodes[n].get("type", None) == "neuron"]
        nx.set_node_attributes(G, {n: ds.label for n in neurons}, name="dataset")

        # Track how many neurons from this dataset point towards a given label
        n_in = {}
        for n in neurons:
            for nn in G.neighbors(n):
                n_in[nn] = n_in.get(nn, 0) + 1
        nx.set_node_attributes(G, n_in, name=f"{ds.label}_in")

        return G

    def _apply_processors(self, G):
        """Run the registered graph processors over `G`."""
        for proc in self._graph_processors:
            G = proc(G)
            if not isinstance(G, nx.Graph):
                raise ValueError(f"Graph processor must return a graph, got {type(G)}")
        return G

    def _apply_synonyms(self, G):
        """Add manually defined synonyms to `G` (in place)."""
        for label, synonyms in self._synonyms.items():
            for syn in synonyms:
                # Because the graph is directed we have to add the edge both ways
                if (syn, label) not in G.edges:
                    G.add_edge(syn, label, weight=0)
                if (label, syn) not in G.edges:
                    G.add_edge(label, syn, weight=0)
        return G

    def _cache_identifier(self, ds_identifier):
        """Build a hashable identifier for this mapper's datasets *and* settings.

        Everything that changes the outcome of `.compile()` must go in here.
        Note that graph processors are keyed by identity, so e.g. re-defining
        the same lambda will (safely) miss the cache instead of returning a
        mapping that was generated with a different processor.
        """
        return (
            ds_identifier,
            self.allow_indirect,
            self.strict,
            self._label_mode,
            tuple(sorted({str(l) for l in self._bad_labels})),
            tuple(sorted({str(l) for l in self._good_labels})),
            tuple(
                sorted(
                    (str(k), tuple(sorted(str(s) for s in v)))
                    for k, v in self._synonyms.items()
                )
            ),
            tuple(self._graph_processors),
        )

    def _cache_payload(self):
        """Collect the results of `.compile()` for caching."""
        return {a: getattr(self, a) for a in self._CACHED_ATTRS if hasattr(self, a)}

    def _restore_from_cache(self, payload):
        """Copy cached results onto this instance.

        Mutable containers are copied so that two mappers sharing a cache entry
        don't alias (and hence mutate) each other's mappings. The graphs are
        shared as-is - they are expensive to copy and meant to be read-only.
        """
        for attr, value in payload.items():
            if isinstance(value, dict):
                value = value.copy()
            elif isinstance(value, list):
                value = list(value)
            setattr(self, attr, value)

    @with_verbosity
    def compile(self, force_rebuild=False):
        """Build mappings between datasets.

        Parameters
        ----------
        force_rebuild : bool
                        By default, Mappers cache mappings between datasets. Use this
                        parameter to ignore any cached data and force a rebuild. Also
                        clears the cache for the individual datasets.
        verbose :       bool, optional
                        If provided, overrides `self.verbose` for this call only.

        """
        if not self.datasets:
            raise ValueError("No datasets to map between.")

        # N.B. that we really only need one dataset per dataset type! E.g. having two
        # FlyWire datasets is redundant because they will have the same labels.
        # In the future, we could implement "hemispheres", i.e. FlyWire left vs right
        # but the assumption - right or wrong - is that the primary labels should already be the same.
        datasets = self._unique_datasets

        # Check if we already have a mapping for this combination of datasets and settings
        # N.B. includes settings such as `meta_source` that change the labels
        ds_identifier = tuple(sorted(d._label_key() for d in datasets))
        # Build a hashable identifier for this mapper instance
        self_identifier = self._cache_identifier(ds_identifier)
        ds_string = ", ".join([d.type for d in datasets])
        if self_identifier in self._CACHE and not force_rebuild:
            self.report(
                f"Using cached across-dataset mapping for {ds_string}.",
                flush=True,
            )
            self._restore_from_cache(self._CACHE[self_identifier])
            self._stale = False

            return self

        # Clear dataset caches if we're forcing a rebuild
        # This will clear e.g. cached annotations
        if force_rebuild:
            for ds in self.datasets:
                ds.clear_cache()

        # If we only have one dataset we only need to get to *a* label and that label
        # should ideally be the most granular label within reach. So for example,
        # a male CNS neuron might have type='MeTu4e' and `flywire_type='MeTu4'` in
        # which case we need to make sure to use 'MeTu4e' and not 'MeTu4'.
        if len(datasets) < 2:
            self.report(
                f"Building mapping for {ds_string}... ",
                end="",
                flush=True,
            )
            ds = datasets[0]
            # Generate a graph for the dataset. N.B. this prefixes the neuron nodes
            # as "{dataset}:{id}" - same as in the multi-dataset case below.
            G = self._dataset_graph(ds)

            # Run graph processors & add manual synonyms
            G = self._apply_processors(G)
            self._apply_synonyms(G)

            mappings = {}
            keep_edges = set()
            for n in ds.get_all_neurons():
                node = f"{ds.type}:{n}"
                # Neurons can go missing if e.g. their ID was listed as a bad label
                if node not in G:
                    continue
                # Get neighbors and sort by in-degree of the label
                # In addition we're also de-prioritizing `group` and `instance` based labels
                neighbors = sorted(
                    G.neighbors(node),
                    key=lambda x: (G.in_degree[x], "group" in x or "instance" in x),
                )
                if not neighbors:
                    continue
                mappings[node] = neighbors[0]  # use the most granular label
                keep_edges.add((node, neighbors[0]))

            # Subset the graph. N.B. we're using subgraph_view to make sure we
            # get all the nodes but only a subset of the edges
            G_trimmed = nx.subgraph_view(
                G, filter_edge=lambda e1, e2: (e1, e2) in keep_edges
            )

            # Store the mappings and the graphs. N.B. `graph_` must be undirected
            # because `get_subgraph()` runs connected components on it.
            self.mappings_ = mappings
            self.graph_ = G_trimmed.to_undirected()
            self.graph_grp_ = collapse_neuron_nodes(G).to_undirected()
            self.graph_full_ = G

            # Cache the results
            self._CACHE[self_identifier] = self._cache_payload()

            self.report("Done.", flush=True)
            self._stale = False
            return self

        self.report(
            f"Building across-dataset mapping for {ds_string}... ",
            end="\n",
            flush=True,
        )

        # Generate a graph consisting of `id->label(s)` for each dataset; these graphs
        # have a concept of primary, secondary, etc. labels where the primary label is
        # the most specific label and subsequent labels are either just synonyms or less
        # granular labels from other dataset
        graphs = [self._dataset_graph(ds) for ds in datasets]

        # Combine graphs
        G = nx.compose_all(graphs)

        # Run graph processors
        G = self._apply_processors(G)

        # Add manual synonyms
        self._apply_synonyms(G)

        # Update edge weights -> these should be the number of neurons that point to a label
        weights = nx.get_edge_attributes(graphs[0], "weight")
        for G2 in graphs[1:]:
            weights2 = nx.get_edge_attributes(G2, "weight")
            for n, w in weights2.items():
                weights[n] = weights.get(n, 0) + w
        nx.set_edge_attributes(G, weights, "weight")

        # Collapse neurons into groups - this should speed things up quite a lot
        G_grp = collapse_neuron_nodes(G).to_undirected()

        keep_edges = set()
        ds_labels = [d.label for d in datasets]
        for ccn in nx.connected_components(G_grp):
            # Get the subgraph for this connected component
            sg = G_grp.subgraph(ccn)

            # Check if this component actually contains neurons from all datasets
            sg_datasets = set(nx.get_node_attributes(sg, "dataset").values())
            if any(label not in sg_datasets for label in ds_labels):
                continue

            # Remove "dangling" labels that aren't actually necessary for connecting neurons
            # from different datasets.
            sg_keep_nodes = set()
            # N.B. this is a set because we're doing a lot of membership tests below
            neuron_nodes = {
                n for n in sg.nodes if sg.nodes[n].get("type", None) == "neuron"
            }
            for s, paths in nx.all_pairs_all_shortest_paths(sg):
                # Skip if the source is not a neuron
                if s not in neuron_nodes:
                    continue

                # Find paths to neurons in other datasets
                s_ds = sg.nodes[s].get("dataset", None)
                for t in neuron_nodes:
                    # This avoids keeping labels that just connect two sets of neurons from the same dataset
                    if s_ds == sg.nodes[t].get("dataset", None):
                        continue
                    # We only allow paths that go from neuron to neuron via labels, not via other neurons.
                    # N.B. `paths[t]` contains *all* shortest paths to `t` and we have to drop the
                    # offending paths individually: if we dropped `t` as soon as any one of its
                    # shortest paths hops via a neuron we would also throw away the perfectly
                    # legitimate label-only paths of the same length.
                    t_paths = paths[t]
                    if not self.allow_indirect:
                        t_paths = [
                            p
                            for p in t_paths
                            if not any(n in neuron_nodes for n in p[1:-1])
                        ]
                    sg_keep_nodes.update([i for p in t_paths for i in p])

            if len(sg_keep_nodes) != len(sg.nodes):
                sg = sg.subgraph(sg_keep_nodes)

                # Check again if this component actually contains neurons from all datasets
                sg_datasets = set(nx.get_node_attributes(sg, "dataset").values())
                if any(label not in sg_datasets for label in ds_labels):
                    continue

            # Get the number of labels in this connected component (after clean-up)
            labels = {
                n for n in sg.nodes if G_grp.nodes[n].get("type", None) != "neuron"
            }

            if len(labels) > 1:
                # Check if we can split this connected component into smaller components
                # without losing the mapping between datasets
                partitions = split_check_recursive(sg)
            else:
                partitions = [set(sg.nodes)]

            # Track edges needed to split the partitions
            for p in partitions:
                # Make subgraph for this partition
                sgp = sg.subgraph(p)

                # Get the edges in this partition and keep only those
                keep_edges.update(sgp.edges)

        # Subset to only include the nodes & edges we want to keep.
        # Note to self: in a previous version I had issues that some edges were not removed
        # Turned out that was because I collected the edges from the *undirected* graph
        # but tried to remove them from the *directed* graph which silently failed.
        # We have since changed the code such that the graph is always undirected.
        G_trimmed = G_grp.edge_subgraph(keep_edges)

        # Generate mappings between labels
        mappings = {}
        labels = {
            n
            for n in G_trimmed.nodes
            if G_trimmed.nodes[n].get("type", None) != "neuron"
        }
        # Iterate over all connected components
        for ccn in nx.connected_components(G_trimmed):
            # Immediately skip isolated nodes (e.g. unlabeled neurons but also labels with no cross-match)
            if len(ccn) == 1:
                continue

            # Get the subgraph for this connected component
            sg = G_trimmed.subgraph(ccn)

            # Now we have to make sure this connected component is actually connected to all datasets
            # It is possible that we had a group with a mix of compound and single labels from which one
            # subcomponent was extracted (via the shortest path) which then left the other label dangling.
            sg_datasets = set(nx.get_node_attributes(sg, "dataset").values())
            if any(label not in sg_datasets for label in ds_labels):
                printv(
                    f"  Skipping connected component due to missing datasets:\n    {ccn}",
                    verbose=self.verbose,
                )
                continue

            # Generate a new label for this connected component
            ccn_labels = ccn & labels

            # Make sure we first split compound labels
            # N.B. we're sorting the labels to make sure this is deterministic
            if self._label_mode == "all":
                new_label = ",".join(
                    sorted(
                        set(
                            [
                                l.strip()
                                for label in ccn_labels
                                for l in label.split(",")
                            ]
                        )
                    )
                )
            elif self._label_mode == "first":
                # Sort such that we prefer shorter, non-compound labels
                new_label = sorted(ccn_labels, key=lambda x: (len(x.split(",")), x))[0]
            elif self._label_mode in ("random", "id"):
                # For mode "id", we will later convert to lowest IDs when we can actually
                # check for duplicated IDs
                new_label = uuid.uuid4().hex
            else:
                raise ValueError(f"Unknown label mode: {self._label_mode}")

            # Assign the new label to the neurons in this connected component
            for id in [
                id
                for string in nx.get_node_attributes(sg, "ids").values()
                for id in string.split(",")
            ]:
                mappings[id] = new_label

        # Add good labels - note that this is will not be reflected in the (trimmed) graph
        n_good = 0
        for l in self._good_labels:
            if l not in G.nodes:
                self.report(
                    f"  Skipping good label '{l}' - not found in the graph.", flush=True
                )
                continue

            for n in G.predecessors(l):
                if not G.nodes[n].get("type", None) == "neuron":
                    continue
                if n in mappings:
                    continue
                mappings[n] = l
                n_good += 1

        if n_good:
            self.report(
                f"  Manually added {len(self._good_labels)} good labels to {n_good} neurons.",
                flush=True,
            )

        if self._label_mode == "id":
            ids, counts = np.unique([_split_prefixed_id(k)[1] for k in mappings], return_counts=True)
            duplicated_ids = ids[counts > 1]
            mappings_inv = {}
            for k, v in mappings.items():
                if v not in mappings_inv:
                    mappings_inv[v] = []
                mappings_inv[v].append(k)

            new_mappings = {}
            for k, v in mappings_inv.items():
                unique_ids = [_split_prefixed_id(i)[1] for i in v]
                unique_ids = [i for i in unique_ids if i not in duplicated_ids]

                if not unique_ids:
                    # If all IDs are duplicated, fall back to the random UUID
                    new_label = k
                else:
                    # Otherwise use the lowest ID
                    new_label = str(min(unique_ids))
                for id in v:
                    new_mappings[id] = new_label
            mappings = new_mappings

        # Store the results
        self.mappings_ = mappings
        self.graph_ = G_trimmed
        self.graph_grp_ = G_grp  # keep the trimmed graph for inspection
        self.graph_full_ = G  # keep the full graph for inspection

        # Cache the results
        self._CACHE[self_identifier] = self._cache_payload()

        self.report(
            f"  Found {len(set(self.mappings_.values())):,} unique labels covering {len(self.mappings_):,} neurons.",
            flush=True,
        )

        self.report("All Done.", flush=True)

        self._stale = False
        return self


def sanity_check_mapping(G, verbose=True):
    """Perform a sanity check on the mapping graph."""
    # Check that all neurons have a mapping
    indices = []
    records = []
    for ccn in nx.connected_components(G.to_undirected()):
        neurons = [n for n in ccn if G.nodes[n].get("type", None) == "neuron"]
        labels = [n for n in ccn if G.nodes[n].get("type", None) != "neuron"]

        # Split neurons into datasets
        datasets = {G.nodes[n].get("dataset", None) for n in neurons}
        counts = {
            ds: sum([G.nodes[n].get(f"{ds}", False) for n in neurons])
            for ds in datasets
        }
        records.append(counts)
        indices.append(",".join(labels))

    df = pd.DataFrame.from_records(records, index=indices)

    strange = df[(df.max(axis=1) / df.min(axis=1)) > 2]

    if not strange.empty:
        printv("Found some misbehaving labels:", verbose=verbose)
        printv(strange, verbose=verbose)

    return strange


def show_label_subgraph(x, labels, show_neurons=True, layout="shell"):
    """Quick visualization of a subgraph of the label graph.

    Parameters
    ----------
    G : nx.Graph | tuple
        The label graph. Can also be a tuple of datasets.
    labels : list
        List of labels to include in the subgraph.

    """
    if isinstance(x, GraphMapper):
        G = x.graph_
    elif isinstance(x, (nx.Graph, nx.DiGraph)):
        G = x
    else:
        raise ValueError("Unknown input.")

    if not isinstance(labels, (list, set, tuple)):
        labels = [labels]

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("This function requires matplotlib.")

    keep = set()
    for ccn in nx.connected_components(G.to_undirected()):
        if any(l in ccn for l in labels):
            keep.update(ccn)

    sg = G.subgraph(keep).copy()  # copy to avoid frozen graph issues

    if not show_neurons:
        neurons = [n for n in sg.nodes if sg.nodes[n].get("type", None) == "neuron"]
        sg.remove_nodes_from(neurons)

    colors = {
        n: "coral" if G.nodes[n].get("type", None) == "neuron" else "lightblue"
        for n in sg.nodes
    }

    if layout == "shell":
        pos = nx.layout.shell_layout(
            sg,
            nlist=[
                [n for n in sg.nodes if sg.nodes[n].get("type", None) != "neuron"],
                [n for n in sg.nodes if sg.nodes[n].get("type", None) == "neuron"],
            ],
        )
    elif layout == "layers":
        nx.set_node_attributes(
            G,
            {n: 0 if sg.nodes[n].get("type", None) else 1 for n in sg.nodes},
            name="subset",
        )
        pos = nx.layout.multipartite_layout(sg)
    else:
        raise ValueError(f"Unknown layout: {layout}")

    nx.draw(sg, with_labels=True, node_color=[colors[n] for n in sg.nodes], pos=pos)


def all_pairs_all_shortest_paths(
    G,
    sources=None,
    targets=None,
    weight=None,
    method="dijkstra",
    get_chunks="chunks",
    cores=None,
):
    """The parallel implementation first divides the nodes into chunks and then
    creates a generator to lazily compute all shortest paths between all nodes for
    each node in `node_chunk`, and then employs joblib's `Parallel` function to
    execute these computations in parallel across all available CPU cores.

    Parameters
    ----------
    get_chunks : str, function (default = "chunks")
        A function that takes in an iterable of all the nodes as input and returns
        an iterable `node_chunks`. The default chunking is done by slicing the
        `G.nodes` into `n` chunks, where `n` is the number of CPU cores.

    networkx.single_source_all_shortest_paths : https://github.com/networkx/networkx/blob/de85e3fe52879f819e7a7924474fc6be3994e8e4/networkx/algorithms/shortest_paths/generic.py#L606
    """

    def _process_node_chunk(node_chunk):
        # Note: the VAST majority of time is spending returning the data
        # to the parent process. The only thing we can do about this is
        # to return the amount of data we need to return
        res = [
            (
                n,
                dict(nx.shortest_path(G, source=n)),
            )
            for n in node_chunk
        ]
        # Slim down the payload
        if targets is not None:
            res = [
                (n, {t: paths.get(t, {}) for t in targets[np.isin(targets, paths)]})
                for n, paths in res
            ]

        return res

    if sources is None:
        nodes = G.nodes
    else:
        assert all(n in G.nodes for n in sources), "All sources must be in G.nodes"
        nodes = sources

    if cores is None:
        total_cores = max(1, os.cpu_count() // 2)

    if targets is not None:
        targets = np.asarray(targets)

    if get_chunks == "chunks":
        num_in_chunk = max(len(nodes) // (total_cores - 1), 1)
        node_chunks = chunks(nodes, num_in_chunk)
    else:
        node_chunks = get_chunks(nodes)

    paths_chunk_generator = (
        delayed(_process_node_chunk)(node_chunk) for node_chunk in node_chunks
    )

    for path_chunk in Parallel(n_jobs=total_cores)(paths_chunk_generator):
        for path in path_chunk:
            yield path


def chunks(iterable, n):
    it = iter(iterable)
    while True:
        x = tuple(itertools.islice(it, n))
        if not x:
            return
        yield x


def split_check_recursive(G, partitions=None, check_ratio=True, verbose=False):
    """Recursively split the graph in two until split is invalid.

    Invalid split means that one of the connected components does not
    contain neurons from all datasets.

    Parameters
    ----------
    G : nx.Graph
        The graph to split.
    partitions : list, optional
        List of partitions to append to. This is just to pass a list into the
        recursive function to collect the partitions. You should not pass this.
    check_ratio : bool, optional
        If True, will check if the ratio between datasets is similar in the
        split connected components.
    verbose : bool, optional
        If True, will print informative messages. Helpful for debugging.

    """
    if partitions is None:
        partitions = []

    # Find out which datasets are present
    neurons = [n for n in G.nodes if G.nodes[n].get("type", None) == "neuron"]
    ds = {G.nodes[n]["dataset"] for n in neurons}

    # Get the ratio between datasets in the full set
    # Note: we're checking the "size" of each node representing a group of neurons ("group_xyz").
    # We do NOT want to use the labels (e.g. "PI1,PI2,PI3") because their "{dataset}_in" properties
    # have not been updated.
    n_ds = {d: 0 for d in ds}
    for n in neurons:
        n_ds[G.nodes[n]["dataset"]] += G.nodes[n].get("size", 0)

    try:
        ratio = max(n_ds.values()) / min(n_ds.values())
    except ZeroDivisionError:
        ratio = None

    # Split in two. Note: this may not actually split into 2 connected components!
    split = nx.community.greedy_modularity_communities(G, best_n=2, weight="weight")

    printv(
        f"Trying to split {G.nodes} into {len(split)} groups ({n_ds} = {ratio}):",
        verbose=verbose,
        flush=True,
        end=" ",
    )

    # Check if the split is valid
    valid = len(split) > 1
    for group in split:
        # If the set of datasets in this connected component is not the same as the
        # set of datasets in the entire graph, we must reject the split
        neurons = [n for n in group if G.nodes[n].get("type", None) == "neuron"]
        if not ds == {G.nodes[n].get("dataset", None) for n in neurons}:
            valid = False
            printv(
                f" REJECTED due to invalid group {list(group)}.",
                flush=True,
                verbose=verbose,
            )
            break

        # Check if the ratios between datasets are similar
        if ratio and check_ratio:
            n_ds = {d: 0 for d in ds}
            n_ds = {d: 0 for d in ds}
            for n in neurons:
                n_ds[G.nodes[n]["dataset"]] += G.nodes[n].get("size", 0)

            ratio2 = max(n_ds.values()) / min(n_ds.values())
            # Reject split if the ratios get much worse
            if (ratio2 / ratio > 2.5) or (ratio / ratio2 > 2.5):
                valid = False
                printv(
                    f"REJECTED due to invalid ratios for group {list(group)} ({n_ds} = {ratio2} vs {ratio}).",
                    flush=True,
                    verbose=verbose,
                )
                break

    if not valid:
        partitions.append(set(G.nodes))
    else:
        printv("ACCEPTED!", verbose=verbose, flush=True)
        for neuron_set in split:
            split_check_recursive(
                G.subgraph(neuron_set).copy(), partitions=partitions, verbose=verbose
            )

    return partitions


def extract_mappings(mappings, dataset):
    """Extract mappings for a given dataset (if necessary)."""
    if isinstance(dataset, type):
        dataset = dataset().type
    elif isinstance(dataset, DataSet):
        dataset = dataset.type
    elif not isinstance(dataset, str):
        raise ValueError(
            f"`dataset` must be a Dataset or a string, got {type(dataset)}"
        )

    # First, check if the mappings are actually in the "{dataset}:{id}" format
    all_str = all(isinstance(k, str) for k in mappings)
    any_str = any(isinstance(k, str) for k in mappings)

    if not all_str and any_str:
        raise ValueError("Mixed keys in mappings.")

    if all_str:
        return {
            _split_prefixed_id(k)[1]: v
            for k, v in mappings.items()
            if k.startswith(dataset)
        }
    else:
        return mappings
