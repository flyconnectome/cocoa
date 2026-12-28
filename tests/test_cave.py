import logging

import numpy as np
import pandas as pd

import cocoa as cc

from cocoa.datasets.cave import _fetch_edges, _fetch_synapses


class Server:
    """Returns two synapses per neuron, but cuts results short for more than two neurons."""

    datastack_name = "made_up"

    def __init__(self):
        self.materialize, self.queries = self, 0

    def synapse_query(self, pre_ids=None, post_ids=None, **kwargs):
        self.queries += 1
        ids = np.atleast_1d(pre_ids if pre_ids is not None else post_ids)
        if len(ids) > 2:
            logging.getLogger("caveclient.base").warning("Limited query to 4 rows")
            ids = ids[:2]
        return pd.DataFrame({"id": range(2 * len(ids)), "pre_pt_root_id": np.repeat(ids, 2), "post_pt_root_id": 9})


def test_results_that_were_cut_short_are_fetched_again():
    server = Server()
    edges = _fetch_edges(np.arange(1, 8), None, server, 1)
    assert dict(zip(edges.pre, edges.weight)) == dict.fromkeys(range(1, 8), 2)
    assert server.queries > 4


def test_no_neurons():
    edges = _fetch_synapses(np.array([], dtype=int), None, Server(), 1, aggregate=True)
    assert edges.empty and list(edges.columns) == ["pre", "post", "weight"]


def test_copies_keep_settings():
    ds = cc.FlyWire(filtered=False, min_score=30).copy()
    assert (ds.filtered, ds.min_score) == (False, 30)
