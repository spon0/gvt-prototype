"""The entity providers that ship with gvt.

Imported once, on the first run (see :func:`gvt.registry.ensure_builtin_providers`).
Each module is imported on its own and a failure is logged rather than raised, so a
scenario with satellites still runs in a build where the weather extension is missing
and vice versa.

Providers from elsewhere don't belong here: an extension registers its own kinds when
it starts up, which is the whole point of the registry.
"""
from __future__ import annotations

from .._log import info, warn

#: Built-in provider modules, in the order they are imported.
MODULES = ("weather", "satellite")

loaded: list[str] = []
missing: dict[str, str] = {}

for _name in MODULES:
    try:
        __import__(f"{__name__}.{_name}")
        loaded.append(_name)
    except Exception as _exc:  # noqa: BLE001 - an optional dependency, usually
        missing[_name] = f"{type(_exc).__name__}: {_exc}"
        warn(f"entity provider '{_name}' not available ({missing[_name]})")

if loaded:
    info(f"entity providers loaded: {', '.join(loaded)}")
