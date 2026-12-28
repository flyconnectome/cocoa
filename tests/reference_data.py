"""Results of cocoa 0.3 on public data, which newer code has to reproduce.

The inputs are all annotations of hemibrain v1.2.1 and male CNS v1.0, and the connections of 1,120
neurons in 24 hemibrain types and their counterparts (column `query`). The types cover the
different ways in which labels match: the same name in both, one type that is split into several,
and several types with one compound label.

What is expected was calculated by the last version of the old code, with tools/make_reference.py
of v0.3.1 and the commits after it. Neurons are identified by `dataset` ("hemibrain" or "malecns")
and `id` in all tables.
"""

from pathlib import Path

import pandas as pd

FOLDER = Path(__file__).resolve().parent / "reference"

# Everything above this height in the dendrogram is split for the recorded clusters. Without
# it, types that hemibrain covers only in part (LC24 to LC26) stop the splitting at the very top.
MAX_DIST = 3


def read(name):
    return pd.read_parquet(FOLDER / f"{name}.parquet")

