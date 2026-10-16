"""Turning a file into a :class:`~gvt.model.Simulation`.

Four front doors, one model behind them:

    scenario.yaml / .yml    mapping -> Simulation.from_mapping
    scenario.toml           same, via tomllib (stdlib)
    scenario.json           same, via json (stdlib)
    scenario.py             executed; whatever Simulation it defines is taken

The Python door is the one that matters long term - a scenario that needs a loop, a
computed orbit or a glob off disk is a program, not a document - and it is already
here, so a YAML scenario can be ported to Python without anything downstream noticing.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

from ._log import info
from .model import ScenarioError, Simulation

#: What ``load()`` will read, in the order they are tried for an extensionless path.
SUFFIXES = (".yaml", ".yml", ".toml", ".json", ".py")

#: A module-level name holding (or returning) the Simulation, in a .py scenario.
PYTHON_ENTRY_POINTS = ("simulation", "SIMULATION", "build_simulation", "simulation_main", "main")


def load(path: str | os.PathLike, **kwargs: Any) -> Simulation:
    """Load a scenario file. Dispatches on the suffix; see :data:`SUFFIXES`.

    ``kwargs`` are passed to a Python scenario's entry-point function, if it takes any,
    which is how one file can serve several runs (``load("s.py", region="pacific")``).
    """
    file = _resolve(path)
    suffix = file.suffix.lower()
    if suffix == ".py":
        simulation = load_python(file, **kwargs)
    elif suffix in (".yaml", ".yml"):
        simulation = Simulation.from_mapping(_read_yaml(file), source=file.name)
    elif suffix == ".toml":
        simulation = Simulation.from_mapping(_read_toml(file), source=file.name)
    elif suffix == ".json":
        simulation = Simulation.from_mapping(_read_json(file), source=file.name)
    else:
        raise ScenarioError(f"{file}: don't know how to read '{suffix}' scenarios; "
                            f"expected one of {', '.join(SUFFIXES)}")
    simulation.source = str(file)
    for warning in simulation.validate():
        info(f"{file.name}: {warning}")
    info(f"loaded {simulation}")
    return simulation


def loads(text: str, *, fmt: str = "yaml", source: str = "<string>") -> Simulation:
    """Parse a scenario out of a string - handy in tests and in a REPL."""
    fmt = fmt.lower().lstrip(".")
    if fmt in ("yaml", "yml"):
        data = _yaml_module().safe_load(text)
    elif fmt == "toml":
        data = _toml_module().loads(text)
    elif fmt == "json":
        data = json.loads(text)
    else:
        raise ScenarioError(f"loads(): unsupported format {fmt!r}")
    return Simulation.from_mapping(data or {}, source=source)


def load_python(path: str | os.PathLike, **kwargs: Any) -> Simulation:
    """Execute a .py scenario and take the Simulation it defines.

    The file is imported as a module of its own (not exec'd into this namespace), so
    it can hold helpers, constants and classes like any other Python file. It may
    either assign a module-level ``simulation`` or define ``build_simulation()``;
    :data:`PYTHON_ENTRY_POINTS` lists the names tried, in order.

    A scenario file is code and runs with the app's privileges - the same trust you
    give any script you point Kit at.
    """
    file = _resolve(path)
    name = f"gvt_scenario_{file.stem}"
    spec = importlib.util.spec_from_file_location(name, file)
    if spec is None or spec.loader is None:
        raise ScenarioError(f"{file}: cannot be imported as a Python module")
    module = importlib.util.module_from_spec(spec)
    # Registered under its own name so dataclasses/pickle inside it behave, and so a
    # reload picks up edits rather than serving a cached module.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - the author's own traceback is what matters
        sys.modules.pop(name, None)
        raise ScenarioError(f"{file.name} raised {type(exc).__name__}: {exc}") from exc

    for attr in PYTHON_ENTRY_POINTS:
        found = getattr(module, attr, None)
        if found is None:
            continue
        value = found(**kwargs) if callable(found) else found
        if isinstance(value, Simulation):
            value.source = str(file)
            return value
        if callable(found):
            raise ScenarioError(f"{file.name}: {attr}() returned {type(value).__name__}, "
                                "expected a gvt.Simulation")
    raise ScenarioError(
        f"{file.name}: no scenario found. Assign a module-level 'simulation = gvt.Simulation(...)' "
        f"or define 'build_simulation()' returning one (tried: {', '.join(PYTHON_ENTRY_POINTS)})")


def find(path: str | os.PathLike) -> Path | None:
    """The scenario file at ``path``, trying each known suffix. None if there is none."""
    try:
        return _resolve(path)
    except ScenarioError:
        return None


# ---------------------------------------------------------------------- internals
def _resolve(path: str | os.PathLike) -> Path:
    file = Path(str(path)).expanduser()
    if file.is_file():
        return file
    if not file.suffix:  # "scenarios/pacific" -> pacific.yaml, pacific.py, ...
        for suffix in SUFFIXES:
            candidate = file.with_suffix(suffix)
            if candidate.is_file():
                return candidate
    if file.is_dir():
        raise ScenarioError(f"{file} is a directory; name the scenario file inside it")
    raise ScenarioError(f"no scenario file at {file}")


def _yaml_module() -> Any:
    """PyYAML, installed on demand inside Kit.

    It is the one loader with a dependency. Kit's pipapi handles it at run time rather
    than at extension-enable time, so a TOML/JSON/Python scenario works in an
    air-gapped build with no wheel available.
    """
    try:
        import yaml

        return yaml
    except ImportError:
        pass
    try:
        import omni.kit.pipapi

        omni.kit.pipapi.install("pyyaml", module="yaml")
        import yaml

        return yaml
    except Exception as exc:  # noqa: BLE001
        raise ScenarioError(
            "PyYAML is not available, so .yaml scenarios can't be read "
            f"({type(exc).__name__}: {exc}). Use .toml or .json (both stdlib), or "
            "add pyyaml to the extension's [python.pipapi] requirements.") from None


def _read_yaml(file: Path) -> Mapping[str, Any]:
    with open(file, "r", encoding="utf-8") as fh:
        data = _yaml_module().safe_load(fh)
    return _require_mapping(data, file)


def _toml_module() -> Any:
    """tomllib (Python 3.11+, which Kit 110 is), or tomli on an older interpreter."""
    try:
        import tomllib

        return tomllib
    except ImportError:
        pass
    try:
        import tomli

        return tomli
    except ImportError:
        raise ScenarioError(
            "this Python has no tomllib (added in 3.11) and no tomli, so .toml scenarios "
            "can't be read here. Kit 110 runs 3.12, so this only bites outside Kit - use "
            "a .yaml, .json or .py scenario, or pip install tomli.") from None


def _read_toml(file: Path) -> Mapping[str, Any]:
    with open(file, "rb") as fh:
        return _require_mapping(_toml_module().load(fh), file)


def _read_json(file: Path) -> Mapping[str, Any]:
    with open(file, "r", encoding="utf-8") as fh:
        return _require_mapping(json.load(fh), file)


def _require_mapping(data: Any, file: Path) -> Mapping[str, Any]:
    if data is None:
        raise ScenarioError(f"{file.name} is empty")
    if not isinstance(data, Mapping):
        raise ScenarioError(f"{file.name}: expected a mapping at the top level, "
                            f"got {type(data).__name__}")
    return data
