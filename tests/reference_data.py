"""Results of cocoa 0.3 on public data, which newer code has to reproduce.

Made by tools/make_reference.py, which also explains the data. Neurons are identified by
`dataset` ("hemibrain" or "malecns") and `id` in all tables.
"""

from pathlib import Path

import pandas as pd

from cocoa.composition import EqualBalance, ProportionalBalance

FOLDER = Path(__file__).resolve().parent / "reference"

# Settings of the recorded clusters. Everything above MAX_DIST in the dendrogram is split.
# Without it, types that hemibrain covers only in part (LC24 to LC26) stop the splitting at
# the very top.
MAX_DIST = 3
RULES = {"equal": EqualBalance(), "proportional": ProportionalBalance()}


def read(name):
    return pd.read_parquet(FOLDER / f"{name}.parquet")


def save(df, name):
    FOLDER.mkdir(parents=True, exist_ok=True)
    df.reset_index(drop=True).to_parquet(
        FOLDER / f"{name}.parquet", compression="zstd", compression_level=19
    )
