# Type stub for ``tim_utils/syn_data/__init__.py``.
#
# The names below are loaded lazily at runtime (module ``__getattr__``, PEP 562)
# so that importing the package does not import torch. This stub makes them
# visible to static analysers, including after ``from tim_utils.syn_data import *``.
# Keep in sync with ``_LAZY`` in ``__init__.py`` (checked by ``tests/test_stubs.py``).

from . import alpha_beta_prec_recall as alpha_beta_prec_recall
from . import memorization as memorization
from . import new_alpha_beta as new_alpha_beta
from .alpha_beta_prec_recall import OneClassLayer as OneClassLayer
from .alpha_beta_prec_recall import compute_metrics as compute_metrics
from .memorization import MemorizationReport as MemorizationReport
from .memorization import memorization_check as memorization_check
from .new_alpha_beta import compute_alpha_beta as compute_alpha_beta

__all__ = [
    "alpha_beta_prec_recall",
    "new_alpha_beta",
    "memorization",
    "compute_metrics",
    "OneClassLayer",
    "compute_alpha_beta",
    "memorization_check",
    "MemorizationReport",
]
