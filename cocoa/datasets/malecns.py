import copy

import numpy as np
import pandas as pd
import neuprint as neu
import networkx as nx

from pathlib import Path

from .janelia import JaneliaDataSet
from .scenes import _get_mcns_scene
from .ds_utils import (
    _get_mcns_meta,
    _get_neuprint_mcns_client,
    _get_mcns_types,
    _get_mcns_sides,
    _add_types,
    _get_clio_client,
    _parse_neuprint_roi,
    _find_column,
    MCNS_BAD_TYPES,
    NEUPRINT_MCNS_DATASET,
)
from ..utils import collapse_neuron_nodes

__all__ = ["MaleCNS"]


# Neurons with cell bodies in the central brain
CENTRAL_BRAIN_CLASSES = (
    "central",
    "central_tbc",
    "endocrine",
    "visual_projection",
    "visual_projection_tbc",
    "visual_centrifugal",
    "visual_centrifugal_tbc",
    "descending",
)


VNC_INTRINSIC_CLASSES = ("intrinsic_neuron", "ascending")
_DEFAULT_NEUROGLANCER_SOURCE = "precomputed://gs://flyem-male-cns/v0.9/segmentation"


class MaleCNS(JaneliaDataSet):
    """Male CNS dataset.

    See https://neuprint.janelia.org/?dataset=male-cns%3Av0.9&qt=findneurons for more information.

    Parameters
    ----------
    label :             str
                        A label used for reporting, plotting, etc.
    up/downstream :     bool
                        Whether to use up- and/or downstream connectivity.
    use_types :         bool
                        Whether to group by type.  Note that this may be overwritten
                        when used in the context of a `cocoa.Clustering`.
    backfill_types :    str | iterable, optional
                        A list of columns to use (in order) to backfill the `type`
                        column. Ignored if ``use_types=False``. If `True`, will use
                        all available type columns.
    exclude_bad_types : bool
                        Whether to exclude known bad types such as "KC" or "FB".
    exclude_autapses :  bool
                        Whether to exclude autapses from the connectivity vectors.
    use_side :          bool | 'relative'
                        Only relevant if `group_by_type=True`:
                         - if `True`, will split cell types into left/right/center
                         - if `relative`, will label cell types as `ipsi` or
                           `contra` depending on the side of the connected neuron
    rois :              str | list thereof, optional
                        Restrict connectivity to these regions of interest. Works
                        with super-level ROIs: e.g. "Brain" or "VNC" will be
                        automatically parsed into the appropriate sub-ROIs.
    meta_source :       "neuprint" (default) | "clio"
                        Source for annotations. You can also provide a specific
                        dataset by passing e.g. "neuprint/male-cns:v0.9". If not
                        specified, will use the latest version available.
    exclude_queries :   bool
                        If True (default), will exclude connections between query
                        neurons from the connectivity vector.
    cn_object :         str | pd.DataFrame
                        Either a DataFrame or path to a `.feather` connectivity file which
                        will be loaded into a DataFrame. The DataFrame is expected to
                        come from `neuprint.fetch_adjacencies` and include all relevant
                        IDs.

    """

    _flybrains_space = "JRCFIB2022Mraw"
    _type_columns = ("type", "flywireType", "mancType", "hemibrainType")
    _color = "cyan"

    def __init__(
        self,
        label="maleCNS",
        upstream=True,
        downstream=True,
        use_types=False,
        backfill_types=True,
        exclude_bad_types=True,
        exclude_autapses=True,
        use_sides=False,
        rois=None,
        meta_source="neuprint",
        exclude_queries=False,
        cn_object=None,
    ):
        assert use_sides in (True, False, "relative")
        super().__init__(label=label)
        self.upstream = upstream
        self.downstream = downstream
        self.use_types = use_types
        self.use_sides = use_sides
        self.exclude_queries = exclude_queries
        self.meta_source = meta_source
        self.cn_object = cn_object
        self.exclude_bad_types = exclude_bad_types
        self.exclude_autapses = exclude_autapses

        if isinstance(backfill_types, str):
            backfill_types = [backfill_types]
        elif isinstance(backfill_types, np.ndarray):
            backfill_types = backfill_types.tolist()
        elif isinstance(backfill_types, bool):
            if not backfill_types:
                backfill_types = None
            else:
                backfill_types = (
                    "flywire_type",
                    "hemibrain_type",
                    "manc_type",
                    "group",
                    "instance",
                )
        elif not isinstance(backfill_types, (list, tuple)):
            raise ValueError(
                "`backfill_types` must be a str, a list or tuple or `None`"
            )
        # N.B. must be hashable for the (cached) type helpers
        self.backfill_types = tuple(backfill_types) if backfill_types else None
        self.rois = rois
        self._neuroglancer_source = _DEFAULT_NEUROGLANCER_SOURCE

    @property
    def neuprint_client(self):
        """Return neuprint client."""
        if self.meta_source.startswith("neuprint") and "/" in self.meta_source:
            dataset = self.meta_source.split("/")[-1]
        else:
            dataset = NEUPRINT_MCNS_DATASET
        return _get_neuprint_mcns_client(dataset=dataset)

    @property
    def rois(self):
        return getattr(self, "_rois", None)

    @rois.setter
    def rois(self, value):
        if value is not None:
            value = _parse_neuprint_roi(value, client=self.neuprint_client)
        self._rois = value

    @classmethod
    def hemisphere(cls, hemisphere, label=None, **kwargs):
        """Generate a dataset for given MCNS (central brain) hemisphere.

        We will include neurons with cell bodies in the central brain.
        Connectivity will be restricted to the "Brain" ROI.

        Parameters
        ----------
        hemisphere :    str
                        "left" or "right"
        label :         str, optional
                        Label for the dataset. If not provided will generate
                        one based on the hemisphere.
        **kwargs
            Additional keyword arguments for the dataset.

        Returns
        -------
        ds :            MaleCNS
                        A dataset for the specified hemisphere.

        See Also
        --------
        MaleCNS.hemisegments()
                        Class method to generate a dataset for VNC hemisegments.

        """
        assert hemisphere in ("left", "right"), f"Invalid hemisphere '{hemisphere}'"

        hemisphere = {"left": "L", "right": "R"}[hemisphere]

        if label is None:
            label = f"MaleCNS({hemisphere[0]})"
        ds = cls(label=label, rois="Brain", **kwargs)

        ann = ds.get_annotations()
        to_add = ann[
            ((ann.somaSide == hemisphere) | (ann.rootSide == hemisphere))
            & ann["class"].isin(CENTRAL_BRAIN_CLASSES)
        ].bodyId.values
        ds.add_neurons(to_add)

        return ds

    @classmethod
    def hemisegments(cls, hemisegments, label=None, **kwargs):
        """Generate a dataset for left or right VNC hemisegments.

        Parameters
        ----------
        hemisegments :  str
                        "left" or "right"
        label :         str, optional
                        Label for the dataset. If not provided will generate
                        one based on the hemisegments.
        **kwargs
            Additional keyword arguments for the dataset.

        Returns
        -------
        ds :            MaleCNS
                        A dataset for the specified hemisegments.

        See Also
        --------
        MaleCNS.hemisphere()
                        Class method to generate a dataset for brain hemispheres.

        """
        assert hemisegments in (
            "left",
            "right",
        ), f"Invalid hemisegments '{hemisegments}'"

        hemisegments = {"left": "L", "right": "R"}[hemisegments]

        if label is None:
            label = f"MaleCNS({hemisegments[0]} VNC)"
        ds = cls(label=label, rois="VNC", **kwargs)

        ann = ds.get_annotations()
        to_add = ann[
            ((ann.somaSide == hemisegments) | (ann.rootSide == hemisegments))
            & ann["class"].isin(VNC_INTRINSIC_CLASSES)
        ].bodyId.values

        ds.add_neurons(to_add)

        return ds

    def copy(self):
        """Make copy of dataset."""
        x = type(self)(label=self.label)
        x.neurons = self.neurons.copy()
        x.upstream = self.upstream
        x.downstream = self.downstream
        x.use_types = self.use_types
        x.backfill_types = self.backfill_types
        x.use_sides = self.use_sides
        x.exclude_queries = self.exclude_queries
        x.exclude_bad_types = self.exclude_bad_types
        x.exclude_autapses = self.exclude_autapses
        x.meta_source = self.meta_source
        x.cn_object = self.cn_object
        x.rois = self.rois

        return x

    @classmethod
    def clear_cache(cls):
        """Clear cached data (e.g. annotations). Does not clear data cached on disk."""
        _get_mcns_meta.cache_clear()
        _get_mcns_types.cache_clear()
        _get_mcns_meta.cache_clear()
        print("Cleared cached male CNS data.")

    def get_annotations(self, source=None, clear_cache=False):
        """Return annotations.

        Parameters
        ----------
        source :    "neuprint" | "clio"
                    Source for annotations. If `None`, will use the default source set during
                    dataset creation. You can provide a specific dataset by passing
                    e.g. "neuprint/male-cns:v0.9".
        clear_cache : bool
                    Whether to clear the cache before fetching the data.

        """
        if source is None:
            source = self.meta_source

        if clear_cache:
            _get_mcns_meta.cache_clear()

        # Clio returns a "bodyid" column, neuprint a "bodyId" column
        ann = _get_mcns_meta(source=source).copy()

        return ann

    def get_all_neurons(self):
        """Get a list of all neurons in this dataset."""
        return self.get_annotations().bodyId.values

    def get_labels(self, x):
        """Fetch labels for given IDs.

        Parameters
        ----------
        x :         int | list | np.ndarray | None
                    Body IDs to fetch labels for. If `None`, will return all labels.

        """
        # Fetch all types for this version
        types = _get_mcns_types(
            add_side=False,
            source=self.meta_source,
            backfill_types=self.backfill_types,
        )

        if x is None:
            return types

        if not isinstance(x, (list, np.ndarray)):
            x = [x]
        x = np.asarray(x).astype(np.int64)

        return np.array([types.get(i, i) for i in x])

    def get_sides(self, x):
        """Fetch labels for given IDs.

        Parameters
        ----------
        x :         int | list | np.ndarray | None
                    Body IDs to fetch labels for. If `None`, will return all labels.

        """
        # Fetch all sides for this version
        sides = _get_mcns_sides(source=self.meta_source)

        if x is None:
            return sides

        if not isinstance(x, (list, np.ndarray)):
            x = [x]
        x = np.asarray(x).astype(np.int64)

        return np.array([sides.get(i, i) for i in x])

    def get_ngl_scene(self, in_flywire_space=False):
        client = _get_clio_client("CNS")
        seg_source = f"dvid://{client.meta['dvid']}/{client.meta['uuid']}/segmentation?dvid-service=https://ngsupport-bmcp5imp6q-uk.a.run.app"
        if not in_flywire_space:
            scene = copy.deepcopy(client.meta["neuroglancer"])
            scene.layers.append(
                {
                    "source": {
                        "url": seg_source,
                        "subsources": {"default": True, "meshes": True},
                    },
                    "name": client.meta["tag"],
                }
            )

        else:
            scene = copy.deepcopy(_get_mcns_scene())
            scene["layers"][0]["source"] = seg_source
        return scene

    def label_exists(self, x):
        """Check if labels exists in dataset."""
        x = np.asarray(x)

        # This graph contains all possible labels in this dataset,
        # including synonyms and split compound types
        G = self.compile_label_graph(which_neurons="all")

        # Remove the neurons themselves
        G.remove_nodes_from(
            [k for k, v in nx.get_node_attributes(G, "type").items() if v == "neuron"]
        )

        return np.isin(x, list(G.nodes))

    def compile_label_graph(
        self, which_neurons="all", collapse_neurons=False, strict=False
    ):
        """Compile label graph.

        For the MaleCNS, this means:
         1. Use the `type` plus columns defined in `backfill_types`
         2. Split compound `types` and `flywire_types` such that e.g. "PS008,PS009"
            produces two edges: (PS008,PS009 -> PS008) and (PS008,PS009 -> PS009)

        Parameters
        ----------
        which_neurons : "all" | "self"
                        Whether to use only the neurons in this dataset or all neurons
                        in the entire MaleCNS dataset (default).
        collapse_neurons : bool
                        If True, will collapse neurons with the same connectivity into
                        a single node. Useful for e.g. visualization.
        strict :        bool
                        If True, will prefix the labels with the type of the label (e.g. "malecns:PS008").

        Returns
        -------
        G : nx.DiGraph
            A graph with neurons and labels as nodes.

        Examples
        --------
        >>> import cocoa as cc
        >>> import networkx as nx
        >>> G = cc.MaleCNS().compile_label_graph()
        >>> nx.write_gml(G, "MCNS_label_graph.gml", stringizer=str)

        """
        assert which_neurons in ("self", "all"), "Invalid `which_neurons`"

        ann = self.get_annotations()

        # Subset to the neurons in this dataset
        if which_neurons == "self":
            if not len(self):
                raise ValueError("No neurons in dataset")
            ann = ann[ann.bodyId.isin(self.neurons)].copy()

        # Drop some known bad types
        if self.exclude_bad_types:
            ann.loc[ann.type.isin(MCNS_BAD_TYPES), "type"] = None

        # Some clean-up
        if "group" in ann.columns:
            # First drop any groups that exist only once unless they are for central neurons
            grp_counts = ann[
                ann.group.notnull() & (ann.somaSide != "C")
            ].group.value_counts()
            ann.loc[ann.group.isin(grp_counts[grp_counts == 1].index), "group"] = None

            # `group` is a body ID of one of the neurons in that group (e.g. 10063)
            # However, that identity neuron often doesn't have the group itself
            # so we need to manually fix that
            groups = (
                ann[ann.group.notnull()]
                .set_index("bodyId")["group"]
                .astype(int)
                .astype(str)
                .to_dict()
            )
            # For each {bodyID: group} also add {group: group}
            groups.update({int(v): v for v in groups.values()})

            # Rename groups to "mcns_group_{group}"
            groups = {k: f"mcns_group_{v}" for k, v in groups.items()}

            ann["group"] = ann.bodyId.map(groups)

        if "instance" in ann.columns:
            # Instance is a bit of a mixed bag: we can get things like
            # `{bodyID}_L` or `({type})_L`, where the latter is a tentative type
            # which we will ignore for now

            # First get {ID}_L types
            num_inst = ann.instance.str.extract("^([0-9]+)_[LRM]$")
            num_inst.columns = ["instance"]
            num_inst["bodyId"] = ann.bodyId.values
            num_inst = num_inst[num_inst.instance.notnull()]
            num_inst = num_inst.set_index("bodyId").instance.to_dict()
            num_inst.update({v: v for v in num_inst.values()})

            # Rename these ID instances to "mcns_instance_{ID}"
            num_inst = {k: f"mcns_instance_{v}" for k, v in num_inst.items()}

            ann["instance"] = ann.bodyId.map(num_inst)

            # Now we need to drop any instances that exist only once unless they are for central neurons
            inst_counts = ann[
                ann.instance.notnull() & (ann.somaSide != "C")
            ].instance.value_counts()
            ann.loc[
                ann.instance.isin(inst_counts[inst_counts == 1].index), "instance"
            ] = None

        # Add dataset prefix to labels
        # (instance and group are already prefixed)
        if strict:
            ann = ann.copy()  # avoid SettingWithCopyWarning
            for col, name in zip(
                ("type", "hemibrain_type", "flywire_type", "manc_type"),
                ("malecns", "hemibrain", "flywire", "manc"),
            ):
                # Map column to the correct column in the annotation
                col = _find_column(col, ann)
                if not col:
                    continue
                notnull = ann[col].notnull()
                ann.loc[notnull, col] = f"{name}:" + ann.loc[notnull, col].astype(str)

        # Initialise graph
        G = nx.DiGraph()

        # Add neuron nodes
        G.add_nodes_from(ann.bodyId, type="neuron")

        # Add labels
        cols = ["type"]
        if self.backfill_types:
            cols.extend(self.backfill_types)

        for col in cols:
            # Map column to the correct column in the annotation
            col = _find_column(col, ann)
            # Skip if this column doesn't exist
            if not col:
                continue
            # Get entries where this column is not null
            this = ann[ann[col].notnull()]
            # Add edges
            G.add_edges_from(zip(this.bodyId, this[col]))

            # Track which column(s) this label came from
            nx.set_edge_attributes(
                G, {e: {col: True} for e in zip(this.bodyId, this[col])}
            )

            # Take care of compound types
            comp = this[
                this[col].str.contains(",", na=False)
                & ~this[col].str.startswith(
                    "(", na=False
                )  # ignore e.g. "(M_adPNm4,M_adPNm5)b"
                & ~this[col].str.startswith("CB.", na=False)  # ignore e.g. "CB.FB3,4A9"
            ][col].values

            for c, count in zip(*np.unique(comp, return_counts=True)):
                # We have to avoid splitting e.g. "DVMn 3a, b" into "DVMn 3a" and "b"
                # If any of the split labels is just a single letter, we'll skip it
                if any(len(s.strip()) == 1 for s in c.split(",")):
                    continue

                for c2 in c.split(","):
                    G.add_edge(c.strip(), c2.strip(), weight=count)
                    nx.set_edge_attributes(G, {(c.strip(), c2.strip()): {col: True}})

        # For known antonyms (i.e. labels that are the same in another dataset but do not indicate matches)
        # we will use the node properties to indicate which datasets it must not be matched against.
        # For example:
        # G.nodes['node']['antonyms_in'] = ("MCNS")

        if collapse_neurons:
            G = collapse_neuron_nodes(G)

        return G

    def compile(self, collapse_types=False, collapse_rois=True):
        """Compile connectivity vector."""
        client = self.neuprint_client

        x = self.neurons.astype(np.int64)

        if not len(x):
            raise ValueError("No body IDs provided")

        if self.use_types:
            # Types is a {bodyId: type} dictionary
            if hasattr(self, "types_"):
                types = self.types_
            else:
                types = _get_mcns_types(
                    add_side=False,
                    backfill_types=self.backfill_types,
                    source=self.meta_source,
                )

        # Fetch connectivity vectors
        if self.upstream:
            # print("Fetching upstream connectivity... ", end="", flush=True)
            if isinstance(self.cn_object, pd.DataFrame):
                us = self.cn_object[self.cn_object.bodyId_post.isin(x)]
                if self.rois is not None:
                    us = us[us.roi.isin(self.rois)]
                us = us.copy()  # avoid SettingWithCopyWarning
            else:
                _, us = neu.fetch_adjacencies(
                    targets=neu.NeuronCriteria(bodyId=x, client=client),
                    rois=self.rois,
                    client=client,
                )
            if self.exclude_queries:
                us = us[~us.bodyId_pre.isin(x)]
            if self.exclude_autapses:
                us = us[us.bodyId_pre != us.bodyId_post].copy()
            us.rename(
                {"bodyId_pre": "pre", "bodyId_post": "post"}, axis=1, inplace=True
            )
            # Collapse ROIs here before we (potentially) add types
            if collapse_rois:
                us = us.groupby(["pre", "post"], as_index=False).weight.sum()

            if self.use_types:
                us = _add_types(
                    us,
                    types=types,
                    col="pre",
                    sides=None
                    if not self.use_sides
                    else _get_mcns_sides(source=self.meta_source),
                    sides_rel=True if self.use_sides == "relative" else False,
                )
            # print("Done!")

        if self.downstream:
            # print("Fetching downstream connectivity... ", end="", flush=True)
            if isinstance(self.cn_object, pd.DataFrame):
                ds = self.cn_object[self.cn_object.bodyId_pre.isin(x)]
                if self.rois is not None:
                    ds = ds[ds.roi.isin(self.rois)]
                ds = ds.copy()  # avoid SettingWithCopyWarning
            else:
                _, ds = neu.fetch_adjacencies(
                    sources=neu.NeuronCriteria(bodyId=x, client=client),
                    rois=self.rois,
                    client=client,
                )
            if self.exclude_queries:
                ds = ds[~ds.bodyId_post.isin(x)]
            if self.exclude_autapses:
                ds = ds[ds.bodyId_pre != ds.bodyId_post].copy()
            ds.rename(
                {"bodyId_pre": "pre", "bodyId_post": "post"}, axis=1, inplace=True
            )
            # Collapse ROIs here before we (potentially) add types
            if collapse_rois:
                ds = ds.groupby(["pre", "post"], as_index=False).weight.sum()

            if self.use_types:
                ds = _add_types(
                    ds,
                    types=types,
                    col="post",
                    sides=None if not self.use_sides else _get_mcns_meta(),
                    sides_rel=True if self.use_sides == "relative" else False,
                )

        if self.upstream and self.downstream:
            self.edges_ = pd.concat((us, ds), axis=0).drop_duplicates()
        elif self.upstream:
            self.edges_ = us
        elif self.downstream:
            self.edges_ = ds
        else:
            raise ValueError("`upstream` and `downstream` must not both be False")

        if collapse_types:
            # Make sure to keep "roi" if it still exits
            cols = [c for c in ["pre", "post", "roi"] if c in self.edges_.columns]
            self.edges_ = self.edges_.groupby(cols, as_index=False).weight.sum()

        # Keep track of whether this used types and side
        self.edges_types_used_ = self.use_types
        self.edges_sides_used_ = self.use_sides

        return self


def _collapse_connectivity_types(type_dict, source="clio"):
    """Remove connectivity type suffixes from {ID: type} dictionary."""
    type_dict = type_dict.copy()
    hb_meta = _get_mcns_meta(source=source)
    cn2morph = hb_meta.set_index("type").morphology_type.to_dict()
    for k, v in type_dict.items():
        new_v = ",".join([cn2morph.get(t, t) for t in v.split(",")])
        type_dict[k] = new_v
    return type_dict
