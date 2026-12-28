# There is some weird behaviour with importing the utils module here vs that in the datasets module.
# Relative imports are fine but to make the base utils module available at top level we have to
# import it before the datasets module, and give it another name.
from . import utils as core_utils

from .cluster import *
from .plotting import *
from .datasets import *
from .cluster_utils import *
from .composition import *
from .compare import *
from .mappers import SimpleMapper, GraphMapper

# The new interface, see docs/PLAN.md. Its GraphMapper is in cocoa.mapping, until the old one goes.
from .alignment import align
from .edges import read_edges
from .features import Features
from .labels import RECIPES, Recipe, make_labels
from .neighbors import Neighbors, two_hop
from .neurons import Neurons
from .project import Project
from .storage import open
from .viewer import show


