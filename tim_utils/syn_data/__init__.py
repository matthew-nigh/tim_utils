"""Synthetic-data quality metrics (alpha-precision, beta-recall, authenticity, memorization).

The alpha-precision / beta-recall / authenticity modules (``compute_metrics``,
``OneClassLayer``, ``compute_alpha_beta``) require torch
(``pip install "tim_utils[torch]"``). The memorization check
(``memorization_check``, ``MemorizationReport``: distance to closest record and
a Gower-distance authenticity score, for any generator) needs numpy and pandas
only. Everything is imported lazily, so ``import tim_utils.syn_data`` itself is
cheap and does not import torch.
"""
from .._lazy import make_lazy_getattr as _make_lazy_getattr, lazy_dir as _lazy_dir

# Mirrored for static analysers in ``__init__.pyi`` (checked by tests/test_stubs.py).
_LAZY = {
    "alpha_beta_prec_recall": (".alpha_beta_prec_recall", None),
    "new_alpha_beta": (".new_alpha_beta", None),
    "memorization": (".memorization", None),
    "compute_metrics": (".alpha_beta_prec_recall", "compute_metrics"),
    "OneClassLayer": (".alpha_beta_prec_recall", "OneClassLayer"),
    "compute_alpha_beta": (".new_alpha_beta", "compute_alpha_beta"),
    "memorization_check": (".memorization", "memorization_check"),
    "MemorizationReport": (".memorization", "MemorizationReport"),
}

__all__ = list(_LAZY)
__getattr__ = _make_lazy_getattr(globals(), _LAZY)
__dir__ = _lazy_dir(globals(), _LAZY)
