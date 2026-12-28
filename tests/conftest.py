import pytest

import cocoa as cc

from helpers import neurons


@pytest.fixture(scope="session")
def reference():
    """The reference data, aligned. Do not change it, but take a `subset`."""
    return cc.align(neurons("hemibrain"), neurons("malecns"), verbose=False)
