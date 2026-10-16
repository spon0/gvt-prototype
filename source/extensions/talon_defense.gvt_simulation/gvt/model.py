"""The simulation model: what a scenario *is*, independent of how it was written.

A scenario file - YAML, TOML, JSON or Python - is only a way to end up with a
:class:`Simulation`. Everything downstream (the runner, the entity providers, the UI)
sees this model and nothing else, so adding a new file format never touches them, and a
hand-written Python scenario is not a second-class citizen: it builds the same objects
the YAML loader builds.

    sim = Simulation(name="demo", time=TimeContext(start="2026-10-16T12:00:00Z", scale=1000))
    sim.add("weather", "pwat", glob="C:/data/gfs/*.pwat.*.grib2", select={"shortName": "pwat"})
    sim.add("satellite", "ISS", tle=[...])
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping

UTC = _dt.timezone.utc

#: Earth's mean radius in km - the reference for ``settings.earth_radius`` (stage units).
EARTH_RADIUS_KM = 6371.0


class ScenarioError(Exception):
    """A scenario file (or the object built from one) is not usable."""


class EntityError(ScenarioError):
    """One entity is missing something, or was given something it can't use."""


def as_datetime(value: Any, *, what: str = "time") -> _dt.datetime | None:
    """Accept what the file formats actually hand us, and always return UTC.

    YAML and TOML parse timestamps into ``datetime`` themselves (TOML aware, YAML
    usually naive); JSON hands over a string; a Python scenario passes a real
    ``datetime``. ``"now"`` is useful for a scenario meant to run against live data.
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in ("now", "utcnow"):
            return _dt.datetime.now(UTC).replace(microsecond=0)
        try:
            # fromisoformat takes "+00:00" but not the "Z" everyone writes
            parsed = _dt.datetime.fromisoformat(text.replace("Z", "+00:00").replace("z", "+00:00"))
        except ValueError as exc:
            raise ScenarioError(f"{what}: {value!r} is not an ISO 8601 datetime ({exc})") from None
        value = parsed
    elif isinstance(value, _dt.date) and not isinstance(value, _dt.datetime):
        value = _dt.datetime(value.year, value.month, value.day)
    elif not isinstance(value, _dt.datetime):
        raise ScenarioError(f"{what}: expected a datetime or ISO 8601 string, got {type(value).__name__}")
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


@dataclass
class TimeContext:
    """When the simulation is, and how fast it runs.

    Every field is optional and ``None`` means "leave the host clock alone", so a
    scenario can set only the start date and inherit the speed the operator chose.
    ``end`` is advisory: the runner reports it, nothing stops at it yet.
    """

    start: Any = None            # datetime | ISO 8601 string | "now" | None
    scale: float | None = None   # simulated seconds per real second
    paused: bool | None = None
    end: Any = None

    def __post_init__(self) -> None:
        self.start = as_datetime(self.start, what="time.start")
        self.end = as_datetime(self.end, what="time.end")
        if self.scale is not None:
            self.scale = float(self.scale)
            if self.scale < 0:
                raise ScenarioError(f"time.scale must not be negative (got {self.scale})")
        if self.paused is not None:
            self.paused = bool(self.paused)
        if self.start and self.end and self.end < self.start:
            raise ScenarioError(f"time.end ({self.end:%Y-%m-%dT%H:%MZ}) is before "
                                f"time.start ({self.start:%Y-%m-%dT%H:%MZ})")

    @property
    def span(self) -> _dt.timedelta | None:
        return None if not (self.start and self.end) else self.end - self.start

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "TimeContext":
        if not data:
            return cls()
        known = {"start", "scale", "paused", "end"}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ScenarioError(f"time: unknown key(s) {unknown}; expected {sorted(known)}")
        return cls(**{k: data[k] for k in known if k in data})

    def apply(self, clock: Any) -> list[str]:
        """Write this context onto a host clock, reporting what actually took.

        Returns one line per field applied (or skipped because the host has no setter),
        which is what the runner shows the operator. The order matters: the start time
        is set before the pause state, so a scenario that starts paused holds at its
        own start instead of at wherever the clock happened to be.
        """
        if clock is None:
            return ["clock: no host clock, time context not applied"]
        notes: list[str] = []
        if self.start is not None:
            if clock.can_set_now and clock.set_now(self.start):
                notes.append(f"start {self.start:%Y-%m-%d %H:%M:%S}Z")
            else:
                notes.append(f"start {self.start:%Y-%m-%d %H:%M:%S}Z NOT set (host clock is read-only)")
        if self.scale is not None:
            if clock.can_set_scale and clock.set_scale(self.scale):
                notes.append(f"scale {self.scale:g}x")
            else:
                notes.append(f"scale {self.scale:g}x NOT set (host clock has no speed control)")
        if self.paused is not None:
            if clock.can_pause and clock.set_paused(self.paused):
                notes.append("paused" if self.paused else "running")
            else:
                notes.append(f"{'paused' if self.paused else 'running'} NOT set (host clock can't pause)")
        return notes or ["clock: nothing to set"]


class Entity:
    """One thing present in the simulation: a weather field, a satellite, a road network.

    Deliberately generic. ``kind`` picks the provider that builds it (see
    :mod:`gvt.registry`) and everything else is that provider's business, so a new
    entity type needs no change here:

        Entity("satellite", "ISS", tle=[line1, line2], trail_minutes=90)
    """

    __slots__ = ("kind", "name", "enabled", "params", "source")

    def __init__(self, kind: str, name: str | None = None, *, enabled: bool = True,
                 source: str = "", **params: Any):
        if not kind or not str(kind).strip():
            raise EntityError(f"entity {name or '<unnamed>'}: 'kind' is required")
        self.kind = str(kind).strip()
        self.name = str(name).strip() if name else self.kind
        self.enabled = bool(enabled)
        self.params = dict(params)
        self.source = source

    # ------------------------------------------------------------------ params
    def get(self, key: str, default: Any = None, *, cast: Any = None, required: bool = False) -> Any:
        """Read a param, with an error that says which entity and key are at fault."""
        if key not in self.params or self.params[key] is None:
            if required:
                raise EntityError(f"{self}: '{key}' is required")
            return default
        value = self.params[key]
        if cast is None:
            return value
        try:
            return cast(value)
        except (TypeError, ValueError) as exc:
            raise EntityError(f"{self}: '{key}' = {value!r} is not a valid "
                              f"{getattr(cast, '__name__', cast)} ({exc})") from None

    def pick(self, *keys: str) -> dict[str, Any]:
        """The subset of params in ``keys`` that was actually set (for **kwargs)."""
        return {k: self.params[k] for k in keys if k in self.params and self.params[k] is not None}

    def unknown_params(self, *known: str) -> list[str]:
        """Params the provider doesn't recognise - a typo in a scenario file, usually."""
        return sorted(set(self.params) - set(known))

    # ------------------------------------------------------------------ plumbing
    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, source: str = "") -> "Entity":
        if not isinstance(data, Mapping):
            raise ScenarioError(f"{source or 'entity'}: expected a mapping, got {type(data).__name__}")
        params = {k: v for k, v in data.items() if k not in ("kind", "name", "enabled")}
        try:
            return cls(data.get("kind"), data.get("name"), enabled=data.get("enabled", True),
                       source=source, **params)
        except EntityError as exc:
            raise EntityError(f"{source}: {exc}" if source else str(exc)) from None

    def to_mapping(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "name": self.name}
        if not self.enabled:
            out["enabled"] = False
        out.update(self.params)
        return out

    def __str__(self) -> str:
        where = f" ({self.source})" if self.source else ""
        return f"{self.kind} '{self.name}'{where}"

    def __repr__(self) -> str:
        return f"Entity({self.kind!r}, {self.name!r}, {', '.join(f'{k}={v!r}' for k, v in self.params.items())})"


@dataclass
class Simulation:
    """A time context plus the entities present in it. The whole scenario.

    ``settings`` is shared, free-form configuration that entity providers read by
    dotted path, so each provider namespaces its own (``weather.base_radius``,
    ``satellite.marker_radius``) without this model knowing what any of it means.
    """

    name: str = "simulation"
    description: str = ""
    time: TimeContext = field(default_factory=TimeContext)
    settings: dict[str, Any] = field(default_factory=dict)
    entities: list[Entity] = field(default_factory=list)
    source: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.time, Mapping):
            self.time = TimeContext.from_mapping(self.time)
        elif self.time is None:
            self.time = TimeContext()
        self.entities = [e if isinstance(e, Entity) else Entity.from_mapping(e)
                         for e in (self.entities or [])]

    # ------------------------------------------------------------------ building
    def add(self, entity: "Entity | str", name: str | None = None, **params: Any) -> Entity:
        """Add an entity, by object or by kind: ``sim.add("weather", "pwat", glob=...)``."""
        made = entity if isinstance(entity, Entity) else Entity(entity, name, **params)
        self.entities.append(made)
        return made

    def extend(self, entities: Iterable["Entity | Mapping[str, Any]"]) -> "Simulation":
        for e in entities:
            self.add(e if isinstance(e, Entity) else Entity.from_mapping(e))
        return self

    # ------------------------------------------------------------------ reading
    def setting(self, path: str, default: Any = None) -> Any:
        """Dotted lookup into ``settings``: ``sim.setting("weather.base_radius", 66.0)``."""
        node: Any = self.settings
        for part in path.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return default if node is None else node

    @property
    def earth_radius(self) -> float:
        """Earth's radius in stage units - what every geospatial entity scales against."""
        return float(self.setting("earth_radius", 63.71))

    @property
    def units_per_km(self) -> float:
        return self.earth_radius / EARTH_RADIUS_KM

    def of_kind(self, *kinds: str) -> list[Entity]:
        wanted = {k.lower() for k in kinds}
        return [e for e in self.entities if e.kind.lower() in wanted]

    @property
    def active(self) -> list[Entity]:
        return [e for e in self.entities if e.enabled]

    def __iter__(self) -> Iterator[Entity]:
        return iter(self.entities)

    def __len__(self) -> int:
        return len(self.entities)

    def __getitem__(self, name: str) -> Entity:
        for e in self.entities:
            if e.name == name:
                return e
        raise KeyError(name)

    # ------------------------------------------------------------------ checking
    def validate(self) -> list[str]:
        """Problems that don't depend on any provider. Raises on duplicate names.

        Returns warnings (things worth saying but not worth refusing to run over),
        so the caller decides how loud to be.
        """
        warnings: list[str] = []
        seen: dict[str, Entity] = {}
        for e in self.entities:
            if e.name in seen:
                raise ScenarioError(
                    f"two entities are both named '{e.name}' ({seen[e.name].kind} and {e.kind}); "
                    "names address entities at runtime, so they have to be unique")
            seen[e.name] = e
        if not self.entities:
            warnings.append("the scenario defines no entities")
        if not self.active:
            warnings.append("every entity is disabled")
        return warnings

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, source: str = "") -> "Simulation":
        if not isinstance(data, Mapping):
            raise ScenarioError(f"{source or 'scenario'}: expected a mapping at the top level, "
                                f"got {type(data).__name__}")
        known = {"name", "description", "time", "settings", "entities"}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ScenarioError(f"{source or 'scenario'}: unknown top-level key(s) {unknown}; "
                                f"expected {sorted(known)}")
        raw = data.get("entities") or []
        if isinstance(raw, Mapping):   # entities keyed by name, rather than a list
            raw = [{**dict(body or {}), "name": name} for name, body in raw.items()]
        if not isinstance(raw, list):
            raise ScenarioError(f"{source or 'scenario'}: 'entities' must be a list "
                                f"(or a mapping of name -> entity), got {type(raw).__name__}")
        entities = [Entity.from_mapping(item, source=f"{source}#entities[{i}]" if source else f"entities[{i}]")
                    for i, item in enumerate(raw)]
        return cls(name=str(data.get("name", "simulation")),
                   description=str(data.get("description", "")),
                   time=TimeContext.from_mapping(data.get("time")),
                   settings=dict(data.get("settings") or {}),
                   entities=entities, source=source)

    def to_mapping(self) -> dict[str, Any]:
        """Round-trip back to something a YAML/JSON dump can write."""
        time: dict[str, Any] = {}
        if self.time.start:
            time["start"] = self.time.start.strftime("%Y-%m-%dT%H:%M:%SZ")
        if self.time.end:
            time["end"] = self.time.end.strftime("%Y-%m-%dT%H:%M:%SZ")
        if self.time.scale is not None:
            time["scale"] = self.time.scale
        if self.time.paused is not None:
            time["paused"] = self.time.paused
        out: dict[str, Any] = {"name": self.name}
        if self.description:
            out["description"] = self.description
        if time:
            out["time"] = time
        if self.settings:
            out["settings"] = dict(self.settings)
        out["entities"] = [e.to_mapping() for e in self.entities]
        return out

    def __str__(self) -> str:
        kinds = ", ".join(sorted({e.kind for e in self.active})) or "nothing"
        when = f"{self.time.start:%Y-%m-%d %H:%MZ}" if self.time.start else "host clock"
        return f"Simulation '{self.name}': {len(self.active)} entit{'y' if len(self.active) == 1 else 'ies'} ({kinds}) at {when}"
