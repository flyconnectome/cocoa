"""Simulate the effect of completeness on synapse counts.

- `thin` randomly removes synapses, for example to test whether clusters depend on completeness.
- `sample` simulates a second reconstruction of the same brain.
- `upscale` estimates the synapse counts of a complete reconstruction.

Do not use these functions to test whether connections differ between two connectomes. Missing
synapses explain only part of the variability, even between the two sides of one brain. Use
`cocoa.differences`, or `cocoa.t_test` for the method of Berg et al. (2026), instead.
"""

import re
import warnings

from collections.abc import Mapping

import numpy as np
import pandas as pd

__all__ = ["sample", "thin", "upscale"]

Completeness = float | Mapping | pd.Series | pd.DataFrame


def upscale(edges: pd.DataFrame, seen: Completeness) -> pd.DataFrame:
    """Estimate the synapse counts of a complete reconstruction.

    ```python
    seen = co.Hemibrain().client.fetch_roi_completeness()
    cc.noise.upscale(n.edges, seen)
    ```

    Args:
        edges: Connections with the columns `pre`, `post` and `weight`. `roi` is also required if `seen`
            differs between neuropils. Use `Neurons(..., by_roi=True)` to get it.
        seen: The fraction of synapses that were found (completeness): one number, one number per neuropil,
            or the completeness table from neuPrint. For the table, the fractions of pre- and postsynapses
            are multiplied, because a connection requires both neurons. Neuropils without a value get the
            average.

    Returns:
        A table with `pre`, `post` and `weight`, summed over neuropils. The weights have decimals.
    """
    weight = edges.weight / _per_edge(edges, seen)
    return weight.groupby([edges.pre, edges.post], observed=True).sum().reset_index()


def thin(
    edges: pd.DataFrame, *, seen: Completeness = 1.0, target: Completeness, n: int | None = None, seed: int | None = 0
) -> pd.DataFrame:
    """Randomly remove synapses to simulate a less complete reconstruction.

    ```python
    male, female = (ds.client.fetch_roi_completeness() for ds in (co.MaleCNS(), co.FlyWire()))
    n = cc.Neurons(co.MaleCNS(), ids, by_roi=True)
    fewer = cc.noise.thin(n.edges, seen=male, target=female)
    p = cc.align(cc.Neurons(co.MaleCNS(), ids, edges=fewer))
    ```

    Args:
        edges: Connections with the columns `pre`, `post` and `weight`, and `roi` if completeness
            differs between neuropils.
        seen: The completeness of this data. See `upscale`.
        target: The completeness to simulate. Neuropils that are already less complete are not changed.
            Neuropils without a value get the average. Set neuropils that are missing from the other dataset
            to 0.
        n: The number of simulations. By default, a single one.
        seed: Seed for the random number generator.

    Returns:
        The same as `sample`.
    """
    left = _per_edge(edges, target, target=True) / _per_edge(edges, seen)
    if (more := left > 1 + 1e-9).any():
        share = edges.weight.to_numpy()[more].sum() / edges.weight.sum()
        warnings.warn(
            f"{share:.0%} of the synapses are in neuropils that are already less complete than the target. "
            "These are not changed.",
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
    """Simulate a second reconstruction of the same brain.

    This first draws the number of missed synapses based on the observed ones, and then draws which of all
    synapses are found. The result includes the uncertainty of both reconstructions. Use it to estimate the
    expected range of synapse counts, and use `thin` to create less complete data.

    Connections without any observed synapse remain missing. The strength of connections with only a few
    synapses is overestimated.

    Args:
        edges: Connections with the columns `pre`, `post` and `weight`, and `roi` if completeness
            differs between neuropils. For connections between types, sum them up with `cocoa.label_edges`
            first. This is much faster and gives the same result.
        seen: The completeness of this data. See `upscale`.
        target: The completeness of the second reconstruction. See `thin`. Multiply it by the recall of the
            synapse detection if this also differs.
        false: The number of false positive synapses to add, as a fraction of the synapses that are found.
            They are added in proportion to the strength of each connection.
        n: The number of simulations. By default, a single one.
        seed: Seed for the random number generator.

    Returns:
        A table like `edges`, summed over neuropils. If `n` is given, a table with one column per
        simulation, and `pre` and `post` as the index.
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
