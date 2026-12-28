import numpy as np
import pandas as pd
import pytest

from pandas.testing import assert_frame_equal

import old_code as code

from reference_data import read


@pytest.fixture(scope="module")
def datasets():
    with code.offline_datasets() as datasets:
        yield datasets


@pytest.fixture(scope="module")
def aligned(datasets):
    return code.align(datasets)


@pytest.mark.parametrize("strict", [False, True])
def test_mapping(datasets, strict):
    expected = read("expected_mapping_strict" if strict else "expected_mapping")
    assert_frame_equal(code.mapping(datasets, strict=strict), expected)


@pytest.mark.parametrize("table", ["neurons", "features"])
def test_alignment(aligned, table):
    assert_frame_equal(aligned[table], read(f"expected_{table}"), check_dtype=False)


def test_dendrogram(aligned):
    # Merges of the same height may come in any order, so compare the heights only
    np.testing.assert_allclose(
        aligned["linkage"].height, read("expected_linkage").height, rtol=1e-3, atol=1e-4
    )


def test_clusters():
    """Cuts the recorded dendrogram, so this does not depend on how dendrograms are made."""
    found = code.clusters(read("expected_linkage"), read("expected_neurons").dataset)
    expected = read("expected_clusters")
    for rule in expected:
        # The numbers of clusters are arbitrary, so compare which neurons are together
        pairs = pd.DataFrame({"found": found[rule], "expected": expected[rule]}).drop_duplicates()
        assert pairs.found.is_unique and pairs.expected.is_unique, rule
