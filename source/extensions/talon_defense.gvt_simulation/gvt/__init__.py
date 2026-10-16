"""gvt - the Geospatial Virtual Testbed's simulation model and scenario loader.

A scenario says *when* the simulation is and *what is in it*. This package defines that
(:class:`Simulation`, :class:`TimeContext`, :class:`Entity`), reads it from a file, and
builds it into the open stage by handing each entity to whichever extension registered
its kind.

Run one:

    import gvt
    gvt.run("C:/scenarios/pacific.yaml")      # applies the time context, builds entities
    print(gvt.running().report())
    gvt.stop()

Write one in Python instead of YAML - same objects, so nothing downstream changes:

    import gvt
    simulation = gvt.Simulation(
        name="pacific",
        time=gvt.TimeContext(start="2026-10-16T12:00:00Z", scale=1000),
        settings={"earth_radius": 63.71},
    )
    simulation.add("weather", "pwat", glob="C:/data/gfs/*.pwat.*.grib2",
                   select={"shortName": "pwat"}, cmap="turbo")
    simulation.add("satellite", "ISS", tle=[LINE1, LINE2], trail_minutes=90)

Add a new kind of entity from any extension:

    @gvt.entity("road_network")
    def build_roads(entity, ctx):
        ...
        return handle

Importing ``gvt`` pulls in no Kit modules and no entity providers, so the model and the
loaders are usable in a plain Python process (validating a scenario in CI, say). The
providers load on the first run, or on demand via ``gvt.kinds()``.
"""
from __future__ import annotations

from typing import Any

from .clock import SIMULATION_TIME_UPDATED, SimClock
from .loaders import PYTHON_ENTRY_POINTS, SUFFIXES, find, load, load_python, loads
from .model import (
    EARTH_RADIUS_KM,
    Entity,
    EntityError,
    ScenarioError,
    Simulation,
    TimeContext,
)
from .registry import Provider, describe, entity, kinds, provider_for, register, registered, unregister
from .runner import BuildContext, EntityHandle, SimulationRunner

__all__ = [
    "Simulation", "TimeContext", "Entity", "EntityError", "ScenarioError",
    "EARTH_RADIUS_KM", "SIMULATION_TIME_UPDATED", "SimClock",
    "load", "loads", "load_python", "find", "SUFFIXES", "PYTHON_ENTRY_POINTS",
    "entity", "register", "unregister", "provider_for", "registered", "kinds", "describe", "Provider",
    "SimulationRunner", "BuildContext", "EntityHandle",
    "run", "stop", "running", "reload",
]

__version__ = "0.1.0"

_RUNNING: list[SimulationRunner] = []


def run(scenario: "str | Simulation", *, stage: Any = None, clock: Any = None,
        strict: bool = False, replace: bool = True, **kwargs: Any) -> SimulationRunner:
    """Load (if needed) and run a scenario. Returns the runner.

    ``scenario`` is a path to a .yaml/.toml/.json/.py file or a Simulation you built
    yourself. ``clock`` is the host's simulation clock; when omitted the Kit extension
    supplies the one it resolved at startup. ``replace`` stops whatever was running
    first, which is what you want when iterating on a scenario file.
    """
    if replace:
        stop()
    simulation = scenario if isinstance(scenario, Simulation) else load(scenario, **kwargs)
    if clock is None:
        clock = _default_clock()
    runner = SimulationRunner(simulation, stage=stage, clock=clock, strict=strict).start()
    _RUNNING.append(runner)
    return runner


def stop() -> None:
    """Stop every running scenario, newest first."""
    while _RUNNING:
        _RUNNING.pop().stop()


def running() -> SimulationRunner | None:
    """The scenario currently running, if any."""
    return _RUNNING[-1] if _RUNNING else None


def reload(**kwargs: Any) -> SimulationRunner | None:
    """Re-read the running scenario's file and rebuild it - the edit/see loop."""
    current = running()
    if current is None:
        return None
    source = current.simulation.source
    if not source:
        raise ScenarioError("the running scenario was built in memory, so there is no file to reload")
    return run(source, stage=current.stage, clock=current.clock, strict=current.strict, **kwargs)


def _default_clock() -> Any:
    """The host clock the Kit extension found, if this process has one."""
    try:
        from .extension import host_clock

        return host_clock()
    except Exception:  # noqa: BLE001 - no Kit, or the extension isn't enabled
        return None


# Kit instantiates the omni.ext.IExt subclasses it finds in the module named by
# [[python.module]] - which is this package. The class has to be an attribute of `gvt`
# itself: left in gvt/extension.py alone, Kit imports this package, finds no IExt, and
# on_startup is never called (the extension loads and silently does nothing). Guarded
# so `import gvt` still works in a plain Python process, where omni.ext isn't there.
# Last in the file on purpose: extension.py imports run()/stop() from this namespace.
try:
    import omni.ext  # noqa: F401
except ImportError:  # not running inside Kit
    pass
else:
    from .extension import GvtSimulationExtension, host_clock  # noqa: F401
