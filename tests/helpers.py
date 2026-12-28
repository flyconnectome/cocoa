"""Neurons for tests of the new interface."""

import numpy as np
import pandas as pd

import cocoa as cc

from reference_data import read

SIDES = {"L": "left", "R": "right", "M": "center"}  # as connecto translates them


def neurons(name):
    """Those of the reference data."""
    ann = read(f"{name}_annotations").rename(columns={"bodyId": "id"})
    if "somaSide" in ann:
        ann["side"] = ann.somaSide.fillna(ann.rootSide).map(SIDES)
    ids = np.sort(ann["id"][ann["query"]])
    return cc.Neurons(name, ids, edges=read(f"{name}_edges"), annotations=ann)


def made_up(dataset, ids=(1, 2), shift=0, **kwargs):
    """Neurons 1 and 2 on either side, with partners of type P (two of them) and Q."""
    edges = pd.DataFrame({"pre": [1, 1, 2, 5, 1], "post": [3, 4, 5, 1, 2], "weight": [1, 2, 3, 4, 5]})
    ann = pd.DataFrame({"id": [1, 2, 3, 4, 5, 6], "type": ["A", "B", "P", "P", "Q", None],
                        "side": ["left", "right", None, None, None, None]})
    edges[["pre", "post"]] += shift
    ann["id"] += shift
    settings = {"labels": "type", "annotations": ann, "edges": edges} | kwargs
    return cc.Neurons(dataset, [i + shift for i in ids], **settings)
