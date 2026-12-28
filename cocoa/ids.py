"""IDs of neurons."""

from collections.abc import Iterable

import numpy as np
import pandas as pd


def as_ids(ids, what: str = "IDs") -> np.ndarray:
    """IDs from a number or any collection of them, without missing ones."""
    ids = as_series(ids).dropna()
    if pd.api.types.infer_dtype(ids) in ("floating", "mixed-integer-float"):
        raise TypeError(
            f"{what} must be whole numbers, as decimals cannot hold large ones exactly. If some are "
            'missing, pandas makes decimals of all of them, unless they are read as "Int64".'
        )
    return ids.to_numpy(np.int64)


def with_ids(table: pd.DataFrame, what: str) -> pd.DataFrame:
    """A table with proper IDs in its column `id`, without the rows that have none."""
    if "id" not in table:
        raise ValueError(f"The {what} need a column `id` with the IDs of neurons.")
    table = table[table["id"].notna()]
    return table.assign(id=as_ids(table["id"], f"IDs in the {what}")).reset_index(drop=True)


def as_series(x) -> pd.Series:
    # Sets, for example. All arrays and series have a dtype.
    if isinstance(x, Iterable) and not isinstance(x, str) and not hasattr(x, "dtype"):
        x = list(x)
    return pd.Series(x)
