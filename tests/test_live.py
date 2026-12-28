"""Tests against live servers. Separate from the offline tests, which replace the live data."""

import pytest

from pandas.testing import assert_frame_equal

import old_code as code

from reference_data import read

pytestmark = pytest.mark.network


def test_full_mapping():
    """Fails if the published hemibrain annotations change, which is not cocoa's fault."""
    assert_frame_equal(code.mapping(code.live_datasets()), read("expected_full_mapping"))
