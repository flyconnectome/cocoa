import numpy as np
import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt

from scipy.sparse import coo_array


class EffectiveConnectivity:
    """Effective connectivity model.

    Parameters
    ----------
    adjacency :     np.ndarray | scipy.sparse.coo_matrix
                    Adjacency matrix of the network.
    labels :        iterable

    """
    def __init__(self, adjacency, labels):
        if isinstance(adjacency, np.ndarray):
            assert adjacency.ndim == 2
            assert adjacency.shape[0] == adjacency.shape[1]

            adjacency = coo_array(adjacency)

        self.adjacency = adjacency
        self.labels = labels

    @classmethod
    def from_pandas_edgelist(cls, edges, source_col="pre", target_col="post", weight_col="weight"):
        """Create effective connectivity model from pandas DataFrame.

        Parameters
        ----------
        edges :     pd.DataFrame
                    DataFrame with columns.
        source_col : str
                    Column name for source nodes.
        target_col : str
                    Column name for target nodes.
        weight_col : str
                    Column name for edge weights.

        """
        # Map node IDs to indices
        id2ix = {fw_id: ix for ix, fw_id in enumerate(np.unique(edges[[source_col, target_col]].values.flatten()))}
        ix2id = {ix: fw_id for fw_id, ix in id2ix.items()}
        labels = [ix2id[ix] for ix in range(len(id2ix))]

        adjacency = coo_array(
            (edges[weight_col], (edges[source_col].map(id2ix), edges[target_col].map(id2ix))),
            shape=(len(id2ix), len(id2ix))
        )

        return cls(adjacency, labels=labels)
