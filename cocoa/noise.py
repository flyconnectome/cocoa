"""What a connectome would look like if it had been reconstructed more, or less, completely.

- `thin` makes data less complete, for example to see whether clusters depend on completeness.
- `sample` draws what another reconstruction of the same brain could look like.
- `upscale` gives the synapses to expect if none had been missed.

To judge whether connections differ between two connectomes, use `cocoa.differences`. Synapses that
were missed one by one explain only part of how much even the two sides of one brain differ.
"""

import re
import warnings

from collections.abc import Mapping

import numpy as np
import pandas as pd

__all__ = ["sample", "thin", "upscale"]

Completeness = float | Mapping | pd.Series | pd.DataFrame


def upscale(edges: pd.DataFrame, seen: Completeness) -> pd.DataFrame:
    """The synapses to expect if all of them had been found.

    ```python
    seen = co.Hemibrain().client.fetch_roi_completeness()
    cc.noise.upscale(n.edges, seen)
    ```

    Args:
        edges: Connections with the columns `pre`, `post` and `weight`. Also with `roi` if `seen`
            differs between neuropils, as from `Neurons(..., by_roi=True)`.
        seen: Which fraction of the synapses was found: a number, or one for each neuropil. Also the
            table that neuPrint has. A synapse is only found if the neurons at both of its ends
            were, so the fractions for pre- and postsynapses are multiplied then. Connections in
            other neuropils get the average.

    Returns:
        A table with `pre`, `post` and `weight`, summed over neuropils. The weights have decimals.
    """
    weight = edges.weight / _per_edge(edges, seen)
    return weight.groupby([edges.pre, edges.post], observed=True).sum().reset_index()


def thin(
    edges: pd.DataFrame, *, seen: Completeness = 1.0, target: Completeness, n: int | None = None, seed: int | None = 0
) -> pd.DataFrame:
    """Leave out synapses at random, as if this data had been less complete.

    ```python
    male, female = (ds.client.fetch_roi_completeness() for ds in (co.MaleCNS(), co.FlyWire()))
    n = cc.Neurons(co.MaleCNS(), ids, by_roi=True)
    fewer = cc.noise.thin(n.edges, seen=male, target=female)
    p = cc.align(cc.Neurons(co.MaleCNS(), ids, edges=fewer))
    ```

    Args:
        edges: Connections with the columns `pre`, `post` and `weight`, and `roi` if completeness
            differs between neuropils.
        seen: Which fraction of the synapses was found in this data. See `upscale`.
        target: Which fraction is to be left. Neuropils that have less already stay as
            they are. Those that are not named get the average, so give those that the other dataset
            does not have a 0.
        n: How many times to draw. A single time if left out.
        seed: For the random numbers. The same seed gives the same result.

    Returns:
        As for `sample`.
    """
    left = _per_edge(edges, target, target=True) / _per_edge(edges, seen)
    if (more := left > 1 + 1e-9).any():
        share = edges.weight.to_numpy()[more].sum() / edges.weight.sum()
        warnings.warn(
            f"{share:.0%} of the synapses are in neuropils that are less complete than the target already. "
            "They stay as they are.",
            stacklevel=2,
        )
    left = np.minimum(left, 1)
    return _draw(edges, lambda random, weight: random.binomial(weight, left), n, seed)


def sample(
    edges: pd.DataFrame,
    *,
    seen: Completeness = 1.0,
    target: Completeness,
    false: float = 0.0,
    n: int | None = None,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Draw what another reconstruction of the same brain could look like.

    First, this draws how many synapses were missed, given those that were seen, and then which of
    all of these would be found. So it varies more than this data does from the truth: use it for the
    range to expect, and `thin` to get data that is less complete.

    Connections that were missed altogether stay unknown. Those with only a few synapses come out
    somewhat too strong, as many of them were seen by luck.

    Args:
        edges: Connections with the columns `pre`, `post` and `weight`, and `roi` if completeness
            differs between neuropils. If only connections between types matter, add them up with
            `cocoa.label_edges` first. That is much faster, and just as exact.
        seen: Which fraction of the synapses was found in this data. See `upscale`.
        target: Which fraction is found in the other reconstruction. See `thin`. Multiply it with the fraction of
            synapses that a detector finds, if that differs, too.
        false: Synapses to add that do not exist, as a fraction of those that are found. They are added
            to connections in proportion to their strength.
        n: How many times to draw. A single time if left out.
        seed: For the random numbers. The same seed gives the same result.

    Returns:
        A table like `edges`, without neuropils. With `n`, one column of synapses for each draw
        instead, and `pre` and `post` as the index.
    """
    if not 0 <= false < 1:
        raise ValueError(f"`false` must be a fraction from 0 to 1, not {false}.")
    seen, target = _per_edge(edges, seen), _per_edge(edges, target, target=True)

    def draw(random, weight):
        # On average, this makes the total weight / seen
        missed = random.negative_binomial(np.maximum(weight, 1), seen) * (weight > 0)
        return random.binomial(weight + missed, target) + random.poisson(weight / seen * target * false)

    return _draw(edges, draw, n, seed)


def _draw(edges, draw, n, seed) -> pd.DataFrame:
    """Draw new weights once, for a table like `edges`, or several times."""
    weight = edges.weight.to_numpy()
    if (weight != np.round(weight)).any():
        raise ValueError("Synapses can only be drawn from whole numbers. Use the original connections.")
    weight = weight.astype(np.int64)
    pairs = edges.groupby(["pre", "post"], observed=True, sort=False)
    group, index = pairs.ngroup().to_numpy(), pairs.size().index
    random = np.random.default_rng(seed)
    draws = np.empty((len(index), n or 1), dtype=np.int32)
    for i in range(draws.shape[1]):
        draws[:, i] = np.bincount(group, draw(random, weight), len(index))
    if n is not None:
        return pd.DataFrame(draws, index)
    result = index.to_frame(index=False).assign(weight=draws[:, 0])
    return result[result.weight > 0].reset_index(drop=True)


def _per_edge(edges, completeness, *, target=False) -> np.ndarray:
    """The completeness of the neuropil of each connection.

    A `target` can have nothing in some neuropils, such as a dataset with only a part of the brain. Data
    that was seen cannot, so their completeness is unknown.
    """
    if isinstance(completeness, (int, float)):
        found = np.broadcast_to(float(completeness), len(edges))
    else:
        if "roi" not in edges:
            raise ValueError(
                "Completeness differs between neuropils, but the connections do not say where they are. "
                "Use `Neurons(..., by_roi=True)`, or a single number."
            )
        if isinstance(completeness, pd.DataFrame):
            if missing := {"roi", "roipre", "roipost", "totalpre", "totalpost"} - set(completeness):
                raise ValueError(f"The table of completeness has no column {', '.join(sorted(missing))}.")
            table = completeness.drop_duplicates("roi").set_index("roi")
            covered = table[(table.roipre > 0) & (table.roipost > 0)]

            def fraction(x):
                return (x.roipre / x.totalpre) * (x.roipost / x.totalpost)

            average, table = fraction(covered.sum()), fraction(table).fillna(0) if target else fraction(covered)
        else:
            table = pd.Series(completeness, dtype=float)
            average = table[table > 0].mean()
        table = table.groupby(_plain).first()
        # Such as "NotPrimary", for synapses that are in no neuropil
        codes, rois = pd.factorize(edges.roi)
        known = np.array([table.get(_plain(roi), np.nan) for roi in rois] + [np.nan])  # the last is for none
        found = known[codes]
        unknown = edges.weight.to_numpy()[np.isnan(found)].sum() / max(edges.weight.sum(), 1)
        if unknown > 0.1:
            some = [str(roi) for roi, x in zip(rois, known) if np.isnan(x)][:5]
            warnings.warn(
                f"{unknown:.0%} of the synapses are in neuropils of unknown completeness, such as "
                f"{', '.join(some) or 'none at all'}. They get the average, {average:.0%}.",
                stacklevel=3,
            )
        found = np.where(np.isnan(found), average, found)
    nothing = target and not isinstance(completeness, (int, float))
    if len(found) and not ((0 < found.min() or nothing and found.min() == 0) and found.max() <= 1):
        raise ValueError("Completeness must be a fraction, above 0 and up to 1.")
    return found


def _plain(roi) -> str:
    """Neuropils have different names on different servers: "MB_CA_R" is "CA(R)"."""
    return re.sub(r"_([LR])$", r"(\1)", str(roi).removeprefix("MB_"))
