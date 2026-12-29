"""Features that are used to compare neurons."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, issparse

__all__ = ["Features"]


@dataclass(frozen=True)
class Features:
    """Features that are used to compare neurons, with one row per neuron.

    Args:
        X: A sparse matrix. For connectivity, the numbers of synapses.
        columns: What each column is. For connectivity, the `direction` of the connection and the
            `label` of the partners.
    """

    X: csr_matrix
    columns: pd.DataFrame

    def __post_init__(self):
        if self.X.shape[1] != len(self.columns):
            raise ValueError(
                f"The matrix has {self.X.shape[1]:,} columns, but {len(self.columns):,} are named."
            )

    def __repr__(self):
        rows, columns = self.X.shape
        filled = self.X.nnz / max(rows * columns, 1)
        return f"<Features: {rows:,} neurons x {columns:,} columns, {filled:.1%} filled>"

    def rows(self, which) -> "Features":
        """The features of some neurons, by their row."""
        return Features(self.X[which], self.columns)


def by_direction(X, names) -> Features:
    """Features from a table with a column for each partner downstream, and then upstream.

    Leaves out empty columns.
    """
    used = np.flatnonzero(X.getnnz(axis=0))
    columns = pd.DataFrame(
        {
            "direction": np.repeat(["downstream", "upstream"], len(names))[used],
            "label": np.tile(np.asarray(names, dtype=object), 2)[used],
        }
    )
    return Features(X[:, used], columns)


def as_features(given, columns, n: int) -> Features:
    """Features from anything that looks like a table with one row per neuron."""
    if isinstance(given, Features):
        given = Features(csr_matrix(given.X, dtype=np.float32), given.columns.reset_index(drop=True))
    else:
        if isinstance(given, pd.DataFrame):
            columns = list(given.columns) if columns is None else columns
            sparse = len(given.columns) and all(isinstance(t, pd.SparseDtype) for t in given.dtypes)
            given = given.sparse.to_coo() if sparse else given.to_numpy()
        X = csr_matrix(given, dtype=np.float32) if issparse(given) else csr_matrix(np.asarray(given, dtype=np.float32))
        if columns is None:
            columns = np.arange(X.shape[1]).astype(str)
        if not isinstance(columns, pd.DataFrame):
            columns = pd.DataFrame({"label": [str(c) for c in columns]})
        given = Features(X, columns.reset_index(drop=True))
    if not given.X.has_canonical_format:
        # The same place can be listed several times, which means the sum
        given = Features(given.X.copy(), given.columns)
        given.X.sum_duplicates()
    if given.X.shape[0] != n:
        raise ValueError(f"There are {n:,} neurons, but {given.X.shape[0]:,} rows of features.")
    if not np.isfinite(given.X.data).all():
        raise ValueError("Some features are missing or infinite.")
    return given
