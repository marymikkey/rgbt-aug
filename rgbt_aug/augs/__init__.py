"""Every module in this package is imported here, so a new algorithm only needs its own
file (or a class in an existing one) with NUMBER set. Nothing to edit in this file."""

import importlib
import pkgutil

from ..base import REGISTRY

for _m in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_m.name}")

globals().update(REGISTRY)


def catalog():
    """(number, class) sorted by the assignment numbering."""
    return sorted(((c.NUMBER, c) for c in REGISTRY.values()), key=lambda t: (t[0], t[1].__name__))
