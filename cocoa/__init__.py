"""Compare neurons between connectomes. See https://flyconnectome.github.io/cocoa/.

Coding agents: https://flyconnectome.github.io/cocoa/llms.txt says how to use this in short, and links to
the documentation as Markdown.
"""

from . import noise
from .__version__ import __version__
from .alignment import align
from .clusters import EqualBalance, ProportionalBalance
from .comparison import agreement, differences, label_edges, t_test, type_connections
from .edges import read_edges
from .features import Features
from .labels import RECIPES, Recipe, make_labels
from .mapping import GraphMapper
from .neighbors import Neighbors, two_hop
from .neurons import Neurons
from .project import Project
from .storage import open as open  # not in __all__, where it would replace that of Python
from .viewer import show

__all__ = [
    "agreement", "align", "differences", "EqualBalance", "Features", "GraphMapper",
    "label_edges", "make_labels", "Neighbors", "Neurons", "noise", "Project", "ProportionalBalance", "read_edges",
    "Recipe", "RECIPES", "show", "two_hop",
    "t_test", "type_connections",
    "__version__",
]
