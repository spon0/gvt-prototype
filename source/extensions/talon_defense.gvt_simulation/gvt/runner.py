"""Running a :class:`~gvt.model.Simulation`: apply its time, build its entities, tear down.

The runner is deliberately ignorant of what any entity is. It applies the time context
to the host clock, hands each entity to whichever provider claims its kind, and keeps
the handles so the whole scenario can be taken down again in one call. Everything an
entity needs from the outside - the stage, the clock, the shared settings, shared
resources - arrives through :class:`BuildContext`.

    runner = SimulationRunner(sim, stage=stage, clock=manager).start()
    print(runner.report())
    runner.stop()
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import registry
from ._log import error, info, warn
from .clock import SimClock
from .model import EARTH_RADIUS_KM, Entity, ScenarioError, Simulation

#: Teardown methods looked for on whatever a provider returns, in order.
TEARDOWN_METHODS = ("close", "stop", "remove", "destroy", "shutdown")


class BuildContext:
    """What a provider is given: the scene, the clock, the settings, shared resources.

    Providers should read their configuration from ``setting()`` (shared, scenario-wide)
    and from the entity's own params (per entity), and should put anything expensive
    that several entities share behind ``resource()``.
    """

    def __init__(self, simulation: Simulation, *, stage: Any = None, clock: Any = None,
                 runner: "SimulationRunner | None" = None):
        self.simulation = simulation
        self.runner = runner
        self._stage = stage
        self.clock: SimClock = clock if isinstance(clock, SimClock) else SimClock(clock)

    # ------------------------------------------------------------------ the scene
    @property
    def stage(self) -> Any:
        """The USD stage, fetched from Kit on first use if it wasn't passed in."""
        if self._stage is None:
            import omni.usd

            self._stage = omni.usd.get_context().get_stage()
            if self._stage is None:
                raise ScenarioError("no USD stage is open, so nothing can be built")
        return self._stage

    @property
    def has_clock(self) -> bool:
        return bool(self.clock)

    # ------------------------------------------------------------------ config
    def setting(self, path: str, default: Any = None) -> Any:
        """Dotted lookup into the scenario's shared settings."""
        return self.simulation.setting(path, default)

    @property
    def earth_radius(self) -> float:
        """Earth's radius in stage units (``settings.earth_radius``)."""
        return self.simulation.earth_radius

    @property
    def units_per_km(self) -> float:
        """Multiply kilometres by this to get stage units. The one scale everyone shares."""
        return self.simulation.units_per_km

    def km_to_units(self, km: Any) -> Any:
        return km * self.units_per_km

    # ------------------------------------------------------------------ sharing
    def resource(self, key: str, factory: Callable[[], Any]) -> Any:
        """A per-run singleton: built on first ask, torn down after the entities.

        This is how, say, four weather entities end up sharing one WeatherLayers
        manager (and one decode, one clock subscription) instead of four.
        """
        if self.runner is None:
            return factory()
        return self.runner._resource(key, factory)


@dataclass
class EntityHandle:
    """What became of one entity. ``obj`` is whatever its provider returned."""

    entity: Entity
    status: str                      # built | skipped | no provider | failed
    obj: Any = None
    detail: str = ""
    seconds: float = 0.0

    @property
    def name(self) -> str:
        return self.entity.name

    @property
    def kind(self) -> str:
        return self.entity.kind

    @property
    def ok(self) -> bool:
        return self.status == "built"

    def __str__(self) -> str:
        detail = f" - {self.detail}" if self.detail else ""
        timing = f" [{self.seconds * 1e3:.0f} ms]" if self.seconds >= 0.05 else ""
        return f"{self.status:<12} {self.kind:<10} {self.name}{detail}{timing}"


@dataclass
class SimulationRunner:
    """Builds a Simulation into a live scene, and takes it back down.

    Args:
        simulation: what to build.
        stage: the USD stage; fetched from Kit on demand if omitted.
        clock: the host's simulation clock (a ``GvtManager``-shaped object, or a
            :class:`~gvt.clock.SimClock`). Without one, the time context can't be
            applied and entities that animate say so.
        strict: raise on an entity whose kind has no provider, or whose provider
            fails, instead of recording it and carrying on. Off by default: a scenario
            is usually written ahead of the extensions that implement all of it.
    """

    simulation: Simulation
    stage: Any = None
    clock: Any = None
    strict: bool = False

    handles: list[EntityHandle] = field(default_factory=list, init=False)
    time_notes: list[str] = field(default_factory=list, init=False)
    started: bool = field(default=False, init=False)
    _resources: dict[str, Any] = field(default_factory=dict, init=False)
    _resource_order: list[str] = field(default_factory=list, init=False)
    _context: BuildContext | None = field(default=None, init=False)

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> "SimulationRunner":
        """Apply the time context, then build every enabled entity. Idempotent-ish:
        starting a running scenario is a no-op with a warning, not a double build."""
        if self.started:
            warn(f"'{self.simulation.name}' is already running; stop() it first")
            return self
        self.simulation.validate()
        registry.ensure_builtin_providers()
        self._context = BuildContext(self.simulation, stage=self.stage, clock=self.clock, runner=self)
        self.started = True

        self.time_notes = self.simulation.time.apply(self._context.clock)
        for note in self.time_notes:
            info(f"time: {note}")

        for entity in self.simulation.entities:
            self.handles.append(self._build(entity))
        built = sum(1 for h in self.handles if h.ok)
        info(f"'{self.simulation.name}': {built}/{len(self.handles)} entit"
             f"{'y' if len(self.handles) == 1 else 'ies'} built")
        return self

    def stop(self) -> None:
        """Tear the scenario down: entities in reverse order, then shared resources."""
        for handle in reversed(self.handles):
            if handle.obj is None:
                continue
            try:
                _teardown(handle.obj)
            except Exception as exc:  # noqa: BLE001 - one bad teardown must not strand the rest
                warn(f"{handle.entity}: teardown failed ({type(exc).__name__}: {exc})")
        for key in reversed(self._resource_order):
            try:
                _teardown(self._resources.get(key))
            except Exception as exc:  # noqa: BLE001
                warn(f"resource '{key}': teardown failed ({type(exc).__name__}: {exc})")
        info(f"'{self.simulation.name}' stopped ({len(self.handles)} entities, "
             f"{len(self._resource_order)} shared resource(s))")
        self.handles.clear()
        self._resources.clear()
        self._resource_order.clear()
        self._context = None
        self.started = False

    def __enter__(self) -> "SimulationRunner":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()

    # ------------------------------------------------------------------ reading
    @property
    def context(self) -> BuildContext:
        if self._context is None:
            raise ScenarioError("the scenario is not running")
        return self._context

    def __getitem__(self, name: str) -> EntityHandle:
        for handle in self.handles:
            if handle.name == name:
                return handle
        raise KeyError(name)

    def objects(self, kind: str | None = None) -> list[Any]:
        """What the providers returned, for poking at a running scenario from a REPL."""
        return [h.obj for h in self.handles
                if h.ok and (kind is None or h.kind.lower() == kind.lower())]

    @property
    def failures(self) -> list[EntityHandle]:
        return [h for h in self.handles if h.status in ("failed", "no provider")]

    def report(self) -> str:
        """A few lines an operator can read: what time it is, what got built, what didn't."""
        lines = [str(self.simulation)]
        if self.simulation.source:
            lines.append(f"  source: {self.simulation.source}")
        lines += [f"  time: {note}" for note in self.time_notes]
        scale = f"{self.simulation.earth_radius:g} units / {EARTH_RADIUS_KM:g} km"
        lines.append(f"  scale: earth radius {scale} ({self.simulation.units_per_km:.6g} units/km)")
        lines += [f"  {handle}" for handle in self.handles]
        if not self.handles:
            lines.append("  (nothing built)")
        missing = sorted({h.kind for h in self.handles if h.status == "no provider"})
        if missing:
            lines.append(f"  no provider for: {', '.join(missing)}. "
                         f"Registered kinds: {', '.join(registry.kinds()) or 'none'}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ internals
    def _build(self, entity: Entity) -> EntityHandle:
        if not entity.enabled:
            return EntityHandle(entity, "skipped", detail="disabled in the scenario")
        provider = registry.provider_for(entity.kind)
        if provider is None:
            message = (f"{entity}: nothing provides kind '{entity.kind}'. "
                       f"Registered: {', '.join(registry.kinds()) or 'none'}")
            if self.strict:
                raise ScenarioError(message)
            warn(message)
            return EntityHandle(entity, "no provider",
                                detail=f"kind '{entity.kind}' has no provider loaded")
        begun = _time.perf_counter()
        try:
            obj = provider.build(entity, self.context)
        except Exception as exc:  # noqa: BLE001 - one entity must not sink the scenario
            if self.strict:
                raise
            error(f"{entity}: {type(exc).__name__}: {exc}")
            return EntityHandle(entity, "failed", detail=f"{type(exc).__name__}: {exc}",
                                seconds=_time.perf_counter() - begun)
        # A provider that made several things (a satellite group, say) can say so by
        # exposing `summary`; it lands in the report next to the entity.
        summary = getattr(obj, "summary", "")
        return EntityHandle(entity, "built", obj=obj, seconds=_time.perf_counter() - begun,
                            detail=summary if isinstance(summary, str) else "")

    def _resource(self, key: str, factory: Callable[[], Any]) -> Any:
        if key not in self._resources:
            self._resources[key] = factory()
            self._resource_order.append(key)
            info(f"shared resource '{key}' created")
        return self._resources[key]


def _teardown(obj: Any) -> None:
    """Take down whatever a provider handed back.

    A provider may return nothing, a callable to undo itself, or an object with any of
    :data:`TEARDOWN_METHODS` - so a provider can hand back the thing it made (a layer,
    a prim wrapper) without writing a wrapper just to be torn down.
    """
    if obj is None:
        return
    for method in TEARDOWN_METHODS:
        fn = getattr(obj, method, None)
        if callable(fn):
            fn()
            return
    if callable(obj):
        obj()
