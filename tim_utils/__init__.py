"""tim_utils: common imports and utility functions for data-science work.

``import tim_utils`` is intentionally lightweight: third-party libraries and
subpackages are imported lazily on first attribute access (PEP 562), so heavy
optional dependencies such as torch, plotly or pyarrow are only loaded when
actually used.

Historical convenience names are preserved::

    import tim_utils
    tim_utils.np, tim_utils.pd, tim_utils.T          # numpy, pandas, torch
    tim_utils.tim.KernelDensity                      # tim_utils.utils

    from tim_utils import *    # np, pd, scipy, sklearn, T, joblib, plt, go, pq, tim, ...

``from tim_utils import *`` exports the same names as before. It imports every
listed library that is installed (as the old eager ``__init__`` did) and
silently skips optional libraries that are not installed.
"""
import importlib.util as _importlib_util
import sys as _sys

# Cheap standard-library names historically re-exported by ``tim_utils``.
import os
import time
import re
import subprocess
import warnings
import sys
from functools import partial
import types
from types import SimpleNamespace

from ._lazy import make_lazy_getattr as _make_lazy_getattr, lazy_dir as _lazy_dir
from . import scipy_patches as _scipy_patches

try:
    from importlib.metadata import version as _pkg_version, PackageNotFoundError as _PNFE

    try:
        __version__ = _pkg_version("tim_utils")
    except _PNFE:  # running from a source checkout without installation
        __version__ = "0.2.0"
    del _pkg_version, _PNFE
except ImportError:  # pragma: no cover
    __version__ = "0.2.0"

# Backward-compatible alias: the module formerly named ``tim_utils/scipy.py``
# (which shadowed the real SciPy when scripts were run from inside the package
# directory) is now ``tim_utils.scipy_patches``. ``from tim_utils.scipy import
# patch_beta_fitstart`` keeps working through this sys.modules entry, while the
# *attribute* ``tim_utils.scipy`` remains the real SciPy library as before.
_sys.modules.setdefault(__name__ + ".scipy", _scipy_patches)

# name -> (module to import, attribute of that module or None for the module itself)
# Static analysers cannot see these names; they read ``__init__.pyi`` instead.
# Keep the two in sync (``tests/test_stubs.py`` checks this).
_LAZY = {
    # third-party convenience aliases (previously imported eagerly)
    "np": ("numpy", None),
    "pd": ("pandas", None),
    "scipy": ("scipy", None),
    "sklearn": ("sklearn", None),
    "joblib": ("joblib", None),
    "T": ("torch", None),
    "plt": ("matplotlib.pyplot", None),
    "go": ("plotly.graph_objs", None),
    "pq": ("pyarrow.parquet", None),
    # package modules
    "tim": (".utils", None),
    "utils": (".utils", None),
    "kde": (".kde", None),
    "copulas": (".copulas", None),
    "forest_flow": (".forest_flow", None),  # needs xgboost only when fitting
    "gan": (".gan", None),
    "syn_data": (".syn_data", None),
}

# Top-level distribution each lazy name needs; used to build ``__all__`` so that
# ``from tim_utils import *`` does not fail when an optional extra is missing.
_REQUIRES = {
    "np": "numpy",
    "pd": "pandas",
    "scipy": "scipy",
    "sklearn": "sklearn",
    "joblib": "joblib",
    "T": "torch",
    "plt": "matplotlib",
    "go": "plotly",
    "pq": "pyarrow",
    "gan": "torch",
}


def _available(name):
    dep = _REQUIRES.get(name)
    return dep is None or _importlib_util.find_spec(dep) is not None


__all__ = [
    "os", "time", "re", "subprocess", "warnings", "sys", "partial", "types", "SimpleNamespace",
] + [name for name in _LAZY if _available(name)]

__getattr__ = _make_lazy_getattr(globals(), _LAZY)
__dir__ = _lazy_dir(globals(), _LAZY)
