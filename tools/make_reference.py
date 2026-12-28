"""Record what cocoa 0.3 calculates, for the tests to compare against.

    python tools/make_reference.py inputs         # needs neuPrint access
    python tools/make_reference.py full-mapping   # needs neuPrint access
    python tools/make_reference.py expected       # offline, from the inputs

The last two were run with the code of the `pre-rework` tag plus one fix: names of neuron
groups no longer depend on the session, as the mapping of about 20 neurons did before. Do not
run them with newer code, as the tests would then compare that code with itself.

Inputs are public data: hemibrain v1.2.1 and male CNS v1.0.
"""

import sys

from pathlib import Path

import numpy as np
import pandas as pd

import cocoa as cc

from cocoa.cluster_utils import extract_homogeneous_clusters
from cocoa.datasets.ds_utils import _split_compound

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
import old_code  # noqa: E402

from reference_data import MAX_DIST, RULES, save  # noqa: E402

# Hemibrain types to start from. They cover the different ways in which labels match.
TYPES = {
    "same name in both": ["FC1A", "FC1B", "FC1C", "FC1D", "FC1E", "FC1F", "AOTU041", "AOTU042", "DA1_lPN"],
    "one type, split into several": ["OCG01", "LAL043", "LAL133", "PS227", "FS3"],
    "several types, one compound label": ["LC24", "LC25", "LC26", "SLP317", "SLP318", "SMP363", "SMP364", "PI1", "PI2", "PI3"],
}

# Columns with labels, or that are needed to choose neurons
MCNS_COLUMNS = ["bodyId", "type", "flywireType", "hemibrainType", "mancType", "group", "instance", "somaSide", "rootSide", "superclass"]
HB_COLUMNS = ["bodyId", "type", "morphology_type", "instance", "side", "cell_class"]


def make_inputs():
    wanted = {t for types in TYPES.values() for t in types}

    def has_wanted(labels):
        return labels.fillna("").map(lambda x: not wanted.isdisjoint(_split_compound(x)))

    hb, mcns = old_code.live_datasets()
    # The recorded edges are complete. Leaving some out is up to the code that uses them.
    mcns.exclude_autapses = False
    for name, ds, columns in (("hemibrain", hb, HB_COLUMNS), ("malecns", mcns, MCNS_COLUMNS)):
        ann = ds.get_annotations()[columns]
        query = has_wanted(ann.type)
        if "hemibrainType" in ann:
            query |= has_wanted(ann.hemibrainType)
        edges = ds.add_neurons(ann.bodyId[query].values).compile().edges_
        edges = edges.sort_values(["pre", "post"]).astype({"weight": np.int32})

        # Only neurons that occur in the edges, to keep the files small
        ann = ann.assign(query=query)[ann.bodyId.isin(np.union1d(edges.pre, edges.post))]
        print(f"{name}: {len(ds):,} neurons, {len(edges):,} edges, {len(ann):,} annotated")
        save(edges, f"{name}_edges")
        save(ann.sort_values("bodyId"), f"{name}_annotations")


def make_expected():
    with old_code.offline_datasets() as datasets:
        save(old_code.mapping(datasets), "expected_mapping")
        save(old_code.mapping(datasets, strict=True), "expected_mapping_strict")
        tables = old_code.align(datasets)
    for name, table in tables.items():
        save(table, f"expected_{name}")

    clusters = {
        name: extract_homogeneous_clusters(
            tables["linkage"].values, tables["neurons"].dataset.values, eval_func=rule, max_dist=MAX_DIST
        )
        for name, rule in RULES.items()
    }
    save(pd.DataFrame(clusters), "expected_clusters")
    print({k: len(v) for k, v in tables.items()}, {k: len(set(v)) for k, v in clusters.items()})


def make_full_mapping():
    """Mapping between the complete datasets."""
    save(old_code.mapping(old_code.live_datasets()), "expected_full_mapping")


if __name__ == "__main__":
    {
        "inputs": make_inputs,
        "expected": make_expected,
        "full-mapping": make_full_mapping,
    }[sys.argv[1]]()
