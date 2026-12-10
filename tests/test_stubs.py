"""Keep the static typing view (``*.pyi`` stubs, ``TYPE_CHECKING`` blocks) in
sync with the lazily-loaded runtime names.

Static analysers cannot follow the PEP 562 ``__getattr__`` used by
``tim_utils``, ``tim_utils.utils`` and ``tim_utils.syn_data``, so those names are
spelled out for them separately. These tests fail if the two views drift apart
(e.g. a name is added to ``_LAZY`` but not to the stub).
"""
import ast
import importlib
import importlib.util
from pathlib import Path

import pytest

import tim_utils

PKG_DIR = Path(tim_utils.__file__).parent


def _bindings(stmts, package):
    """Map each name bound by the import statements in ``stmts`` to (module, attr).

    ``package`` is the package relative imports are resolved against (the module
    itself for an ``__init__``, otherwise its parent package).
    """
    out = {}
    for node in stmts:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname is None:  # ``import a.b`` binds ``a``
                    top = a.name.split(".")[0]
                    out[top] = (top, None)
                else:
                    out[a.asname] = (a.name, None)
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package) \
                if node.level else node.module
            for a in node.names:
                out[a.asname or a.name] = (base, a.name)
    return out


def _resolve(module, attr):
    obj = importlib.import_module(module)
    if attr is None:
        return obj
    try:
        return getattr(obj, attr)
    except AttributeError:  # ``from pkg import submodule``
        return importlib.import_module(f"{module}.{attr}")


def _dep_missing(module_name, name):
    requires = getattr(importlib.import_module(module_name), "_REQUIRES", {})
    dep = requires.get(name)
    return dep is not None and importlib.util.find_spec(dep) is None


def _literal_all(tree):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("no literal __all__ found")


def _check_bindings(module_name, bindings):
    """Every statically declared name must be the very object the runtime gives."""
    mod = importlib.import_module(module_name)
    for name, (target, attr) in sorted(bindings.items()):
        if _dep_missing(module_name, name) or importlib.util.find_spec(target.split(".")[0]) is None:
            continue
        try:
            expected = _resolve(target, attr)
        except ModuleNotFoundError as exc:
            if (exc.name or "").split(".")[0] == "tim_utils":
                raise  # a wrong path in the stub, not a missing optional library
            continue
        assert getattr(mod, name) is expected, f"{module_name}.{name} != {target}:{attr}"


@pytest.mark.parametrize(
    "module_name, stub",
    [("tim_utils", "__init__.pyi"), ("tim_utils.syn_data", "syn_data/__init__.pyi")],
)
def test_package_stub_matches_runtime(module_name, stub):
    mod = importlib.import_module(module_name)
    tree = ast.parse((PKG_DIR / stub).read_text())
    bindings = _bindings(tree.body, module_name)
    stub_all = _literal_all(tree)

    # Same public names: the stub's __all__ is the runtime __all__ before
    # optional libraries are filtered out, and every name in it is declared.
    assert set(mod._LAZY) <= set(stub_all)
    assert [n for n in stub_all if not _dep_missing(module_name, n)] == mod.__all__
    assert set(bindings) == set(stub_all)
    _check_bindings(module_name, bindings)


def test_package_stub_declares_version():
    tree = ast.parse((PKG_DIR / "__init__.pyi").read_text())
    assert any(
        isinstance(n, ast.AnnAssign) and getattr(n.target, "id", None) == "__version__"
        for n in tree.body
    )


def test_utils_type_checking_block_matches_lazy_names():
    import tim_utils.utils as tu

    tree = ast.parse((PKG_DIR / "utils.py").read_text())
    blocks = [
        n for n in tree.body
        if isinstance(n, ast.If) and "TYPE_CHECKING" in ast.unparse(n.test)
    ]
    assert len(blocks) == 1
    bindings = _bindings(blocks[0].body, "tim_utils")  # package of utils.py
    assert set(bindings) == set(tu._LAZY)
    _check_bindings("tim_utils.utils", bindings)

    # The literal __all__ is what checkers see; at runtime only names whose
    # optional dependency is missing may be dropped from it.
    static_all = _literal_all(tree)
    assert [n for n in static_all if not _dep_missing("tim_utils.utils", n)] == tu.__all__
    for name in tu.__all__:
        getattr(tu, name)


def test_scipy_alias_stub():
    import tim_utils.scipy_patches as sp

    tree = ast.parse((PKG_DIR / "scipy.pyi").read_text())
    assert not (PKG_DIR / "scipy.py").exists()  # must stay stub-only (no SciPy shadowing)
    assert _literal_all(tree) == sp.__all__
    bindings = _bindings(tree.body, "tim_utils")  # package of the scipy.pyi module
    assert set(bindings) == set(sp.__all__)
    for name, (target, attr) in bindings.items():
        assert _resolve(target, attr) is getattr(sp, name)


def test_py_typed_marker():
    assert (PKG_DIR / "py.typed").is_file()
