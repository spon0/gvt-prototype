"""Weather entities: GRIB fields and u/v wind, drawn by talon_defense.weather_overlay.

    entities:
      - { name: pwat, kind: weather, glob: "C:/data/gfs/*.pwat.*.grib2",
          select: { shortName: pwat }, cmap: turbo, opacity_ramp: [20, 60, 0.0, 0.15] }
      - { name: wind10m, kind: wind, glob: "C:/data/gfs/*.wind10m.*.grib2",
          select_u: { shortName: 10u }, select_v: { shortName: 10v }, mode: arrows }

Every weather entity in a scenario shares one ``WeatherLayers`` manager - one clock
subscription, one decode pool, one panel - built as a shared resource on the first
weather entity and closed when the scenario stops. Scenario-wide knobs live under
``settings.weather``; anything on an individual entity is per-layer.
"""
from __future__ import annotations

from typing import Any

from .._log import info, warn
from ..model import Entity, EntityError
from ..registry import entity

#: Per-entity params the shell accepts (the rest of WeatherLayers.add's kwargs).
SHELL_PARAMS = ("cmap", "vmin", "vmax", "opacity", "opacity_ramp", "log_scale",
                "stride", "radius", "visible")
#: Per-entity params for u/v wind, on top of the shell's.
WIND_PARAMS = SHELL_PARAMS + ("mode", "step_deg", "length", "speed_ref", "width", "paths_v")

#: settings.weather.* - how the shared manager is built. Defaults match the overlay's.
MANAGER_SETTINGS = {
    "root": ("/World/Weather", str),
    "base_radius": (66.0, float),
    "separation": (0.3, float),
    "unlit": (False, bool),
    "ambient": (50.0, float),
    "emissive_intensity": (1000.0, float),
    "material": ("mdl", str),
    "double_sided": (True, bool),
    "max_points": (400_000, int),
    "backend": ("auto", str),
    "fractional_cutout": (False, bool),
    "hours_per_second": (4.0, float),
    "interpolate": (True, bool),
}

RESOURCE_KEY = "weather.layers"


@entity("weather", "grib", doc="A GRIB scalar field as a transparent shell around the globe.")
def build_weather(entity_: Entity, ctx: Any) -> Any:
    """Add one scalar field to the shared WeatherLayers manager."""
    _warn_unknown(entity_, ("glob", "paths", "select") + SHELL_PARAMS)
    layers = _manager(ctx)
    layers.add(entity_.name, _glob(entity_), entity_.get("select", {}),
               **entity_.pick(*SHELL_PARAMS))
    return _LayerHandle(layers, (entity_.name,))


@entity("wind", "uv_wind", doc="u/v wind as a speed shell, arrows, or both (one decode).")
def build_wind(entity_: Entity, ctx: Any) -> Any:
    """Add a u/v pair: a speed shell, direction arrows, or both."""
    _warn_unknown(entity_, ("glob", "paths", "select_u", "select_v") + WIND_PARAMS)
    layers = _manager(ctx)
    made = layers.add_wind(entity_.name, _glob(entity_),
                           entity_.get("select_u", required=True),
                           entity_.get("select_v", required=True),
                           **entity_.pick(*WIND_PARAMS))
    # add_wind names the arrows "<name>_arrows" in "both" mode; take down what it made.
    return _LayerHandle(layers, tuple(layer.name for layer in made.values()))


# ---------------------------------------------------------------------- internals
def _glob(entity_: Entity) -> Any:
    """Where the GRIB files are. ``glob`` is the scenario spelling, ``paths`` the API's."""
    found = entity_.get("glob") or entity_.get("paths")
    if not found:
        raise EntityError(f"{entity_}: 'glob' is required (a path or glob of GRIB files)")
    return found


def _manager(ctx: Any) -> Any:
    """The scenario's one WeatherLayers manager, created on first use."""
    return ctx.resource(RESOURCE_KEY, lambda: _make_manager(ctx))


def _make_manager(ctx: Any) -> Any:
    from talon_defense.weather_overlay import WeatherLayers, open_panel

    options: dict[str, Any] = {}
    for name, (default, cast) in MANAGER_SETTINGS.items():
        value = ctx.setting(f"weather.{name}", default)
        options[name] = bool(value) if cast is bool else cast(value)
    root = options.pop("root")

    # The weather overlay follows the host clock the same way everything else does, so
    # it shows whatever instant the scenario's time context put the app at.
    host = ctx.clock.host if ctx.has_clock else None
    manager = WeatherLayers(ctx.stage, root=root, clock="simulation" if host else "wall",
                            sim_clock=host, **options)
    if host is None:
        warn("weather: no host simulation clock, so the layers run on their own wall clock")
    manager.start(play=bool(ctx.setting("weather.play", True)))
    if ctx.setting("weather.panel", True):
        open_panel(manager)
    info(f"weather: manager at {root} (radius {options['base_radius']:g}, "
         f"separation {options['separation']:g})")
    return manager


class _LayerHandle:
    """Removes just this entity's layer(s), leaving the shared manager to the runner."""

    def __init__(self, manager: Any, names: tuple[str, ...]):
        self.manager = manager
        self.names = names

    @property
    def layers(self) -> list[Any]:
        return [self.manager[n] for n in self.names if n in self.manager]

    def set_visible(self, visible: bool) -> None:
        for name in self.names:
            if name in self.manager:
                self.manager.set_visible(name, visible)

    def close(self) -> None:
        for name in self.names:
            if name in self.manager:
                self.manager.remove(name)

    def __str__(self) -> str:
        return f"weather layers {', '.join(self.names)}"


def _warn_unknown(entity_: Entity, known: tuple[str, ...]) -> None:
    unknown = entity_.unknown_params(*known)
    if unknown:
        warn(f"{entity_}: ignoring unknown param(s) {unknown}; "
             f"this provider reads {sorted(known)}")
