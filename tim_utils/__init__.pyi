# Type stub for ``tim_utils/__init__.py``.
#
# At runtime the convenience names below are resolved lazily by a module-level
# ``__getattr__`` (PEP 562) and ``__all__`` is computed from the installed
# libraries. Static analysers (pyright/Pylance, mypy) can follow neither, so this
# stub spells the names out as ordinary imports. Type checkers read this file
# *instead of* ``__init__.py``; it does not change runtime behaviour.
#
# Keep in sync with ``__init__.py`` (``_LAZY`` and ``__all__``);
# ``tests/test_stubs.py`` checks that the two agree.
#
# Optional libraries (torch, matplotlib, plotly, pyarrow) are declared
# unconditionally: a stub cannot express "only if installed". If one of them is
# missing from the analysed environment, the corresponding name (e.g. ``T``)
# simply has an unknown type; no error is reported in user code. The flip side
# is that the checker will not warn that ``T`` is absent at runtime after
# ``from tim_utils import *`` when torch is not installed.

# Standard-library names re-exported by ``tim_utils``.
import os as os
import re as re
import subprocess as subprocess
import sys as sys
import time as time
import types as types
import warnings as warnings
from functools import partial as partial
from types import SimpleNamespace as SimpleNamespace

# Third-party convenience aliases (lazy at runtime).
import joblib as joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objs as go
import pyarrow.parquet as pq
import scipy as scipy
import sklearn as sklearn
import torch as T

# Package modules (lazy at runtime); ``tim`` is the historical alias of ``utils``.
from . import copulas as copulas
from . import forest_flow as forest_flow
from . import gan as gan
from . import kde as kde
from . import syn_data as syn_data
from . import utils as tim
from . import utils as utils

__version__: str

__all__ = [
    "os",
    "time",
    "re",
    "subprocess",
    "warnings",
    "sys",
    "partial",
    "types",
    "SimpleNamespace",
    "np",
    "pd",
    "scipy",
    "sklearn",
    "joblib",
    "T",
    "plt",
    "go",
    "pq",
    "tim",
    "utils",
    "kde",
    "copulas",
    "forest_flow",
    "gan",
    "syn_data",
]
