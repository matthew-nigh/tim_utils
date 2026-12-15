# Type stub for the module name ``tim_utils.scipy``.
#
# ``tim_utils/scipy.py`` was renamed to ``scipy_patches.py`` because, as a real
# file, it shadowed SciPy when scripts were run from inside the package
# directory. ``tim_utils/__init__.py`` keeps ``from tim_utils.scipy import
# patch_beta_fitstart`` working through a ``sys.modules`` alias, which static
# analysers cannot see. This stub-only module (deliberately without a ``.py``
# twin, so nothing can shadow SciPy at runtime) declares the alias for them.
#
# Note: the *attribute* ``tim_utils.scipy`` is the real SciPy library (see
# ``__init__.pyi``); only the import path ``tim_utils.scipy`` refers to this
# module. Prefer ``tim_utils.scipy_patches`` in new code.

from .scipy_patches import patch_beta_fitstart as patch_beta_fitstart

__all__ = ["patch_beta_fitstart"]
