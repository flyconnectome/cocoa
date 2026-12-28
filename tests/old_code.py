"""Runs the code from before the rework, and returns its results as plain tables.

Goes away together with that code. The new code needs functions that return the same tables.
"""

from contextlib import contextmanager
from unittest.mock import patch

import pandas as pd

import cocoa as cc

from cocoa.cluster_utils import extract_homogeneous_clusters
from cocoa.composition import EqualBalance, ProportionalBalance
from cocoa.datasets import ds_utils, hemibrain, malecns
from reference_data import MAX_DIST, read

# Names of the old dataset classes, which are part of the keys in mappings
NAMES = {"Hemibrain": "hemibrain", "MaleCNS": "malecns"}


def live_datasets():
    return cc.Hemibrain(meta_source="github"), cc.MaleCNS(meta_source="neuprint/male-cns:v1.0")


@contextmanager
def offline_datasets():
    """Hemibrain and male CNS with the recorded annotations and edges."""
    ann = {name: read(f"{name}_annotations") for name in NAMES.values()}

    def recorded(name):
        # A copy, because the old code changes these tables in place
        return lambda *args, **kwargs: ann[name].drop(columns="query")

    hb, mcns = recorded("hemibrain"), recorded("malecns")
    with (
        patch.multiple(ds_utils, _get_hemibrain_meta=hb, _get_mcns_meta=mcns),
        patch.object(hemibrain, "_get_hemibrain_meta", hb),
        patch.object(malecns, "_get_mcns_meta", mcns),
        patch.object(cc.Hemibrain, "neuprint_client", None),
        patch.object(cc.MaleCNS, "neuprint_client", None),
    ):
        _clear_caches()
        try:
            yield _dataset(cc.Hemibrain, ann), _dataset(cc.MaleCNS, ann)
        finally:
            _clear_caches()


def _dataset(cls, ann):
    name = NAMES[cls.__name__]
    edges = read(f"{name}_edges").rename(columns={"pre": "bodyId_pre", "post": "bodyId_post"})
    return cls(label=name, cn_object=edges).add_neurons(ann[name].bodyId[ann[name]["query"]].values)


def _clear_caches():
    for f in ("_get_hemibrain_types", "_get_mcns_types", "_get_hb_sides", "_get_mcns_sides"):
        getattr(ds_utils, f).cache_clear()
    cc.GraphMapper._CACHE.clear()


def mapping(datasets, strict=False):
    """`dataset, id, label` of all neurons with a label that exists in both datasets."""
    labels = cc.GraphMapper(*datasets, strict=strict, verbose=False).compile().mappings_
    keys = [key.split(":") for key in labels]
    table = pd.DataFrame(
        {
            "dataset": [NAMES[name] for name, _ in keys],
            "id": [int(i) for _, i in keys],
            "label": list(labels.values()),
        }
    )
    return table.sort_values(["dataset", "id"], ignore_index=True)


def align(datasets):
    """The tables `neurons` (one row each), `features` (values above zero) and `linkage`."""
    cl = cc.Clustering(*datasets).compile(verbose=False)
    neurons = pd.DataFrame(
        {
            "dataset": cl.vect_sources_,
            "id": cl.vect_.index,
            "label": cl.vect_labels_,
            "cn_frac": cl.cn_frac_.values,
        }
    )
    features = cl.vect_.set_axis(pd.MultiIndex.from_frame(neurons[["dataset", "id"]]))
    features.columns = features.columns.set_names(["direction", "label"])
    features = features.stack(["direction", "label"], future_stack=True).rename("weight")
    features = features[features > 0].sort_index().reset_index()
    linkage = pd.DataFrame(cl.get_linkage("ward"), columns=["a", "b", "height", "size"])
    return {"neurons": neurons, "features": features, "linkage": linkage}


def clusters(linkage, datasets):
    """Clusters for a dendrogram, with one column for each balance rule."""
    rules = {"equal": EqualBalance(), "proportional": ProportionalBalance()}
    return pd.DataFrame(
        {
            name: extract_homogeneous_clusters(
                linkage.values, datasets.values, eval_func=rule, max_dist=MAX_DIST
            )
            for name, rule in rules.items()
        }
    )
