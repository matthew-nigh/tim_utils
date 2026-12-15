"""Synthetic-data quality metrics (alpha-precision, beta-recall, authenticity).

The metric modules require torch (``pip install "tim_utils[torch]"``); they are
imported lazily so ``import tim_utils.syn_data`` itself is cheap.
"""
from .._lazy import make_lazy_getattr as _make_lazy_getattr, lazy_dir as _lazy_dir

# Mirrored for static analysers in ``__init__.pyi`` (checked by tests/test_stubs.py).
_LAZY = {
    "alpha_beta_prec_recall": (".alpha_beta_prec_recall", None),
    "new_alpha_beta": (".new_alpha_beta", None),
    "compute_metrics": (".alpha_beta_prec_recall", "compute_metrics"),
    "OneClassLayer": (".alpha_beta_prec_recall", "OneClassLayer"),
    "compute_alpha_beta": (".new_alpha_beta", "compute_alpha_beta"),
}

__all__ = list(_LAZY)
__getattr__ = _make_lazy_getattr(globals(), _LAZY)
__dir__ = _lazy_dir(globals(), _LAZY)
