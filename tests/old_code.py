"""Runs the code from before the rework on the recorded inputs, without a network.

Goes away together with that code. The recorded results stay: the new code has to give the
same ones, or there has to be a reason.
"""

from pathlib import Path

import pandas as pd

import cocoa as cc

from cocoa.datasets import ds_utils, hemibrain, malecns

REFERENCE = Path(__file__).resolve().parent / "reference"


def read(name):
    return pd.read_parquet(REFERENCE / f"{name}.parquet")


def offline_datasets():
    """Hemibrain and male CNS with the recorded annotations and edges."""
    ann = {n: read(f"{n}_annotations") for n in ("hemibrain", "malecns")}

    for module in (ds_utils, hemibrain, malecns):
        for name, key in (("_get_hemibrain_meta", "hemibrain"), ("_get_mcns_meta", "malecns")):
            if hasattr(module, name):
                setattr(module, name, _constant(ann[key].drop(columns="query")))
    for f in ("_get_hemibrain_types", "_get_mcns_types", "_get_hb_sides", "_get_mcns_sides"):
        getattr(ds_utils, f).cache_clear()

    class Hemibrain(cc.Hemibrain):
        neuprint_client = None

    class MaleCNS(cc.MaleCNS):
        neuprint_client = None

    out = []
    for cls, key in ((Hemibrain, "hemibrain"), (MaleCNS, "malecns")):
        edges = read(f"{key}_edges").rename(columns={"pre": "bodyId_pre", "post": "bodyId_post"})
        ds = cls(label=key, cn_object=edges)
        out.append(ds.add_neurons(ann[key].bodyId[ann[key]["query"]].values))
    return out


def _constant(table):
    # The old code changes these tables in place
    def get(*args, **kwargs):
        return table.copy()

    get.cache_clear = lambda: None
    return get
