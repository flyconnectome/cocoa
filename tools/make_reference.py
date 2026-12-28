"""Record what cocoa 0.3 calculates, for the tests to compare against.

    python tools/make_reference.py inputs         # needs neuPrint access
    python tools/make_reference.py full-mapping   # needs neuPrint access
    python tools/make_reference.py expected       # offline, from the inputs

The last two were run with the code of the `pre-rework` tag plus one fix: neuron groups are
numbered in a fixed order, as the mapping of about 20 neurons changed from session to
session before. Do not run them with newer code, as the tests would then compare that code
with itself.

Inputs are public data: hemibrain v1.2.1 and male CNS v1.0.
"""

import sys

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent / "tests" / "reference"
MCNS = "neuprint/male-cns:v1.0"

# Clusters higher up in the dendrogram than this are always split. Without it, types that
# hemibrain covers only in part (LC24 to LC26) stop the splitting at the very top.
MAX_DIST = 3

# Hemibrain types to start from. They cover the different ways in which labels match.
TYPES = {
    "same name in both": ["FC1A", "FC1B", "FC1C", "FC1D", "FC1E", "FC1F", "AOTU041", "AOTU042", "DA1_lPN"],
    "one type, split into several": ["OCG01", "LAL043", "LAL133", "PS227", "FS3"],
    "several types, one compound label": ["LC24", "LC25", "LC26", "SLP317", "SLP318", "SMP363", "SMP364", "PI1", "PI2", "PI3"],
}

# Columns with labels, or that are needed to choose neurons
MCNS_COLUMNS = ["bodyId", "type", "flywireType", "hemibrainType", "mancType", "group", "instance", "somaSide", "rootSide", "superclass"]
HB_COLUMNS = ["bodyId", "type", "morphology_type", "instance", "side", "cell_class"]


def labels_in(s):
    """Sets of single labels, with compound labels split."""
    return s.fillna("").str.split(",").map(lambda x: {i.strip() for i in x} - {""})


def make_inputs():
    import cocoa as cc
    import neuprint as neu

    hb = cc.Hemibrain(meta_source="github")
    mcns = cc.MaleCNS(meta_source=MCNS)
    ann = {
        "hemibrain": hb.get_annotations()[HB_COLUMNS],
        "malecns": mcns.get_annotations()[MCNS_COLUMNS],
    }

    wanted = {t for types in TYPES.values() for t in types}
    has = lambda s: labels_in(s).map(lambda x: bool(x & wanted))  # noqa: E731
    queries = {
        "hemibrain": ann["hemibrain"].bodyId[has(ann["hemibrain"].type)],
        "malecns": ann["malecns"].bodyId[
            has(ann["malecns"].type) | has(ann["malecns"].hemibrainType)
        ],
    }

    for name, ds in (("hemibrain", hb), ("malecns", mcns)):
        ids = np.sort(queries[name].values.astype(np.int64))
        crit = neu.NeuronCriteria(bodyId=ids, client=ds.neuprint_client)
        parts = []
        for kwargs in ({"targets": crit}, {"sources": crit}):
            _, e = neu.fetch_adjacencies(**kwargs, client=ds.neuprint_client)
            parts.append(e.groupby(["bodyId_pre", "bodyId_post"], as_index=False).weight.sum())
        edges = pd.concat(parts).drop_duplicates().sort_values(["bodyId_pre", "bodyId_post"])
        edges.columns = ["pre", "post", "weight"]

        # Only neurons that occur in the edges, to keep the files small
        a = ann[name]
        a = a[a.bodyId.isin(np.union1d(edges.pre, edges.post))].sort_values("bodyId")
        a = a.assign(query=a.bodyId.isin(ids))
        print(f"{name}: {len(ids):,} neurons, {len(edges):,} edges, {len(a):,} annotated")
        save(edges.astype({"weight": np.int32}), f"{name}_edges")
        save(a, f"{name}_annotations")


def make_expected():
    import cocoa as cc

    from cocoa.composition import EqualBalance, ProportionalBalance

    sys.path.insert(0, str(HERE.parent))
    from old_code import offline_datasets

    hb, mcns = offline_datasets()

    mapping = {}
    for strict in (False, True):
        m = cc.GraphMapper(hb, mcns, strict=strict, verbose=False).compile()
        mapping["strict" if strict else "default"] = pd.Series(m.mappings_)
    mapping = pd.DataFrame(mapping).sort_index().rename_axis("neuron").reset_index()
    save(mapping, "expected_mapping")

    cl = cc.Clustering(hb, mcns).compile(verbose=False)

    # One row per value that is not zero
    features = cl.vect_.copy()
    features.index = pd.MultiIndex.from_arrays(
        [cl.vect_sources_, features.index], names=["dataset", "id"]
    )
    features.columns = features.columns.set_names(["direction", "label"])
    features = features.stack(["direction", "label"], future_stack=True)
    features = features[features > 0].rename("weight").sort_index().reset_index()
    save(features, "expected_features")

    neurons = pd.DataFrame(
        {
            "dataset": cl.vect_sources_,
            "id": cl.vect_.index,
            "label": cl.vect_labels_,
            "cn_frac": cl.cn_frac_.values,
        }
    )
    Z = cl.get_linkage(method="ward")
    for name, rule in (("equal", EqualBalance()), ("proportional", ProportionalBalance())):
        neurons[f"cluster_{name}"] = cl.extract_homogeneous_clusters(
            eval_func=rule, linkage=Z, max_dist=MAX_DIST
        )
    save(neurons, "expected_neurons")
    save(pd.DataFrame({"height": Z[:, 2]}), "expected_ward_heights")

    print(
        f"{len(mapping):,} mapped neurons, {len(neurons):,} rows, {len(features):,} values, "
        f"{neurons.cluster_equal.nunique()} / {neurons.cluster_proportional.nunique()} clusters"
    )


def make_full_mapping():
    """Mapping between the complete datasets."""
    import cocoa as cc

    hb, mcns = cc.Hemibrain(meta_source="github"), cc.MaleCNS(meta_source=MCNS)
    m = cc.GraphMapper(hb, mcns, verbose=False).compile().mappings_
    save(
        pd.Series(m, name="default").sort_index().rename_axis("neuron").reset_index(),
        "expected_full_mapping",
    )


def save(df, name):
    HERE.mkdir(parents=True, exist_ok=True)
    df.reset_index(drop=True).to_parquet(HERE / f"{name}.parquet", compression="zstd")


if __name__ == "__main__":
    {
        "inputs": make_inputs,
        "expected": make_expected,
        "full-mapping": make_full_mapping,
    }[sys.argv[1]]()
