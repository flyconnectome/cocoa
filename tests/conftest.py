import pytest

import cocoa as cc

from helpers import neurons


@pytest.fixture(scope="session")
def reference():
    """The reference data, aligned. Do not change it, but take a `subset`."""
    mapper = cc.GraphMapper(min_share=0)  # which cocoa 0.3 did not have
    return cc.align(neurons("hemibrain"), neurons("malecns"), mapper=mapper, verbose=False)
