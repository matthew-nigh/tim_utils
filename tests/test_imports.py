import importlib
import subprocess
import sys

import pytest

CORE_MODULES = [
    "tim_utils",
    "tim_utils.utils",
    "tim_utils.kde",
    "tim_utils.copulas",
    "tim_utils.copulas.copulas",
    "tim_utils.forest_flow",
    "tim_utils.syn_data",
    "tim_utils.syn_data.memorization",  # numpy / pandas only, unlike the other syn_data modules
    "tim_utils.scipy_patches",
]
TORCH_MODULES = [
    "tim_utils.gan",
    "tim_utils.gan.gan",
    "tim_utils.syn_data.alpha_beta_prec_recall",
    "tim_utils.syn_data.new_alpha_beta",
]


@pytest.mark.parametrize("name", CORE_MODULES)
def test_import_core_modules(name):
    importlib.import_module(name)


@pytest.mark.parametrize("name", TORCH_MODULES)
def test_import_torch_modules(name):
    pytest.importorskip("torch")
    importlib.import_module(name)


def test_version():
    import tim_utils

    assert isinstance(tim_utils.__version__, str) and tim_utils.__version__


def test_import_is_lazy():
    """`import tim_utils` must not eagerly import heavy optional dependencies."""
    heavy = "('torch', 'plotly', 'pyarrow', 'matplotlib', 'matplotlib.pyplot', 'xgboost')"
    probe = "print(','.join(m for m in {} if m in sys.modules))".format(heavy)

    def loaded(imports):
        code = f"import sys, {imports}; {probe}"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        return set(filter(None, out.stdout.strip().split(",")))

    # Core deps may pull some of these in themselves (pandas >= 3 imports pyarrow
    # when it is installed); only flag modules that tim_utils adds on top.
    baseline = loaded("numpy, pandas, scipy.stats, sklearn.neighbors, sklearn.cluster, sklearn.mixture")
    ours = loaded("tim_utils, tim_utils.utils, tim_utils.kde, tim_utils.copulas, tim_utils.syn_data, "
                  "tim_utils.syn_data.memorization, tim_utils.forest_flow")
    assert ours - baseline == set()


def test_legacy_namespace_aliases():
    import numpy
    import pandas
    import scipy

    import tim_utils

    assert tim_utils.np is numpy
    assert tim_utils.pd is pandas
    assert tim_utils.scipy is scipy  # the real SciPy, not the patches module
    assert tim_utils.tim is tim_utils.utils
    assert tim_utils.tim.KernelDensity is tim_utils.kde.KernelDensity
    assert tim_utils.tim.Copula is tim_utils.copulas.Copula
    assert tim_utils.tim.ForestFlow is tim_utils.forest_flow.ForestFlow
    with pytest.raises(AttributeError):
        tim_utils.does_not_exist  # pyright: ignore[reportAttributeAccessIssue]  # intentional


def test_legacy_optional_aliases():
    pytest.importorskip("torch")
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly")
    pytest.importorskip("pyarrow")
    import matplotlib.pyplot
    import torch

    import tim_utils

    assert tim_utils.T is torch
    assert tim_utils.plt is matplotlib.pyplot
    assert tim_utils.tim.GAN is tim_utils.gan.GAN
    assert tim_utils.go.__name__ == "plotly.graph_objs"
    assert tim_utils.pq.__name__ == "pyarrow.parquet"


def test_star_import():
    ns = {}
    exec("from tim_utils import *", ns)
    for name in ["np", "pd", "scipy", "sklearn", "tim", "utils", "kde", "copulas", "forest_flow", "syn_data",
                 "os", "re", "sys", "time", "partial", "SimpleNamespace"]:
        assert name in ns, name


def test_scipy_module_alias():
    from tim_utils.scipy import patch_beta_fitstart
    from tim_utils.scipy_patches import patch_beta_fitstart as p2

    assert patch_beta_fitstart is p2
