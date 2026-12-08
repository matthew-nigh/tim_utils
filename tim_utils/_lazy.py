"""Helper for PEP 562 lazy attributes (module-level ``__getattr__``).

Used so that ``import tim_utils`` (and ``tim_utils.utils``) stay cheap while the
historical convenience names (``np``, ``pd``, ``T``, ``plt``, ``go``, ``pq`` ...)
keep working: the underlying library is imported on first attribute access.
"""
import importlib


def make_lazy_getattr(module_globals, mapping):
    """Return a module ``__getattr__`` resolving names from ``mapping`` lazily.

    ``mapping`` maps ``attribute name -> (module path, attribute or None)``.
    Relative module paths (starting with ``.``) are resolved against the
    calling module's package. The resolved value is cached in the module's
    globals so the import cost is only paid once.
    """
    module_name = module_globals["__name__"]
    package = module_globals.get("__package__") or module_name

    def __getattr__(name):
        try:
            target, attr = mapping[name]
        except KeyError:
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}") from None
        value = importlib.import_module(target, package=package)
        if attr is not None:
            value = getattr(value, attr)
        module_globals[name] = value
        return value

    return __getattr__


def lazy_dir(module_globals, mapping):
    """Return a module ``__dir__`` that also lists the lazy names."""

    def __dir__():
        return sorted(set(module_globals) | set(mapping))

    return __dir__
