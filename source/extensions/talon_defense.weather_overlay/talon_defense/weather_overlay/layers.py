"""Several weather variables on one globe: nested shells, one clock, per-layer visibility.

    from talon_defense.weather_overlay import WeatherLayers, OpacityRamp

    w = WeatherLayers(base_radius=64.0, separation=0.3, hours_per_second=6)
    w.add("pwat", "C:/data/gfs/*.pwat.*.grib2", {"shortName": "pwat"},
          cmap="viridis", opacity=OpacityRamp(20, 60, 0.0, 0.85))
    w.add("t2m", "C:/data/gfs/*.t2m.*.grib2", {"shortName": "2t"},
          cmap="coolwarm", vmin=240, vmax=320, opacity=0.35)
    w.toggle("t2m"); w.solo("pwat"); w.seek(24); w.play()

Each layer is its own shell prim under one parent, at its own radius:

    /World/Weather            Xform - hide this to hide every layer at once
      /World/Weather/pwat     radius base_radius
      /World/Weather/t2m      radius base_radius + separation
      ...

Why not USD instancing: instances share their primvars, and every variable needs
its own per-vertex colors and opacity, so instances would all show the same field.

One clock drives every layer, on absolute valid time, so variables from different
runs or with different step lengths always show the same forecast time. A layer
whose data starts later (or ends earlier) holds its nearest frame.

Hidden layers upload nothing: the per-frame cost (blend + colormap + upload) is
paid per *visible* layer. Overdraw is the other budget - each visible transparent
shell adds an any-hit intersection per ray, so a handful is comfortable, a dozen
is not.
"""
from __future__ import annotations

import datetime as _dt
import time
from typing import Any, Callable, Iterable, Mapping

import numpy as np
from pxr import Sdf, Tf, Usd, UsdGeom

from . import _log
from .player import blended_values, frame_at, subscribe_update, wrap_hours, _release
from .sim_clock import SimClock
from .style import OpacityRamp, Style
from .vector import VectorSequence
from .usd_sphere import GribSphere, enable_fractional_cutout_opacity

_MANAGERS: list["WeatherLayers"] = []


def weather_layers() -> "WeatherLayers | None":
    """The most recently created manager (what the extension autostarted, if any)."""
    return _MANAGERS[-1] if _MANAGERS else None


class WeatherLayer:
    """One variable: its own shell, GRIB sequence, style and visibility."""

    def __init__(self, name: str, stage: Usd.Stage, path: str | Sdf.Path, sequence: Any,
                 style: Style, radius: float, *, unlit: bool = True,
                 emissive_intensity: float = 1000.0, ambient: float = 50.0,
                 material: str = "mdl",
                 double_sided: bool = False, backend: str = "auto",
                 layer: Sdf.Layer | None = None, lookahead: int = 3):
        self.name = name
        self.sequence = sequence
        self.style = style
        self.lookahead = lookahead
        self.sphere = GribSphere(stage, path, sequence.grid, radius=radius, unlit=unlit,
                                 emissive_intensity=emissive_intensity, ambient=ambient,
                                 material=material,
                                 double_sided=double_sided, backend=backend, layer=layer)
        self.times: list[_dt.datetime] = list(sequence.times)
        self.hours_abs = np.asarray(sequence.hours, dtype=np.float64)  # re-based by set_epoch
        self._visible = True
        self._last_key: tuple | None = None
        self.opacity_scale = 1.0

    # ---------------------------------------------------------------- time
    def set_epoch(self, epoch: _dt.datetime) -> None:
        """Re-base this layer's time axis onto the manager's shared epoch."""
        self.hours_abs = np.array([(t - epoch).total_seconds() / 3600.0 for t in self.times])
        self._last_key = None

    @property
    def time_range(self) -> tuple[_dt.datetime, _dt.datetime]:
        return self.times[0], self.times[-1]

    def covers(self, hours_abs: float) -> bool:
        return bool(self.hours_abs[0] <= hours_abs <= self.hours_abs[-1])

    # ---------------------------------------------------------------- visibility
    @property
    def visible(self) -> bool:
        return self._visible

    def set_visible(self, visible: bool) -> None:
        """Show/hide with USD visibility: instant, keeps the geometry loaded."""
        if visible == self._visible:
            return
        self._visible = bool(visible)
        self.sphere.set_visible(self._visible)
        if self._visible:
            self._last_key = None  # re-upload on the next tick, it may be stale

    def set_active(self, active: bool) -> None:
        """Drop the prim from the scene entirely (frees renderer memory, slow to come back)."""
        prim = self.sphere.stage.GetPrimAtPath(self.sphere.path)
        if prim:
            with Usd.EditContext(self.sphere.stage, self.sphere.layer):
                prim.SetActive(bool(active))
        self._last_key = None

    # ---------------------------------------------------------------- per frame
    def render_at(self, hours_abs: float, *, interpolate: bool = True, force: bool = False) -> bool:
        """Show this layer's data at a shared absolute time. Returns True if it uploaded."""
        if not self._visible:
            return False
        h = min(max(hours_abs, self.hours_abs[0]), self.hours_abs[-1])  # hold ends, no looping here
        i, w = frame_at(self.hours_abs, h, interpolate)
        key = (i, round(w, 3))
        if key == self._last_key and not force:
            return False
        values = blended_values(self.sequence, i, w, self.lookahead, loop=False)
        if values is None:
            return False  # still decoding
        if self.style.vmin is None or self.style.vmax is None:
            self.style.autoscale(values)
        self.sphere.set_field(values, self.style)
        self._last_key = key
        return True

    def is_valid(self) -> bool:
        return self.sphere.is_valid()

    def restyle(self, style: Style | None = None) -> None:
        if style is not None:
            self.style = style
        self._last_key = None

    def set_opacity_scale(self, value: float) -> None:
        """Fade the whole layer without re-uploading (material="mdl")."""
        self.opacity_scale = float(value)
        self.sphere.set_opacity_scale(self.opacity_scale)

    def set_ambient(self, value: float) -> None:
        """How bright this layer stays on the night side (light-intensity scale)."""
        self.sphere.set_ambient(value)

    @property
    def units(self) -> str:
        return str(getattr(self.sequence, "meta", {}).get("units", ""))

    def close(self, remove_prim: bool = True) -> None:
        self.sequence.close()
        if remove_prim:
            self.sphere.remove()

    def __repr__(self) -> str:
        return (f"<WeatherLayer {self.name} {len(self.times)} frames "
                f"r={self.sphere.radius:g} {'visible' if self._visible else 'hidden'}>")


class ArrowLayer:
    """Wind arrows (BasisCurves) driven by a VectorSequence, on the shared clock."""

    def __init__(self, name: str, stage: Usd.Stage, path: str | Sdf.Path, vector: VectorSequence,
                 style: Style, radius: float, *, step_deg: float = 5.0, length: float = 1.2,
                 speed_ref: float = 40.0, width: float = 0.18, unlit: bool = True,
                 emissive_intensity: float = 1000.0, ambient: float = 50.0,
                 material: str = "mdl",
                 layer: Sdf.Layer | None = None, lookahead: int = 3):
        from .arrows import WindArrows

        self.name = name
        self.sequence = vector
        self.style = style
        self.lookahead = lookahead
        self.arrows = WindArrows(stage, path, vector.grid, radius=radius, step_deg=step_deg,
                                 length=length, speed_ref=speed_ref, width=width, unlit=unlit,
                                 emissive_intensity=emissive_intensity, ambient=ambient,
                                 material=material, layer=layer)
        self.sphere = self.arrows  # same knobs (radius, opacity scale, emissive) for the UI
        self.times: list[_dt.datetime] = list(vector.times)
        self.hours_abs = np.asarray(vector.hours, dtype=np.float64)
        self._visible = True
        self._last_key: tuple | None = None
        self.opacity_scale = 1.0

    # time / visibility behave exactly like a shell layer
    set_epoch = WeatherLayer.set_epoch
    time_range = WeatherLayer.time_range
    covers = WeatherLayer.covers
    visible = WeatherLayer.visible
    restyle = WeatherLayer.restyle
    units = WeatherLayer.units

    def set_visible(self, visible: bool) -> None:
        if visible == self._visible:
            return
        self._visible = bool(visible)
        self.arrows.set_visible(self._visible)
        if self._visible:
            self._last_key = None

    def set_active(self, active: bool) -> None:
        prim = self.arrows.stage.GetPrimAtPath(self.arrows.path)
        if prim:
            with Usd.EditContext(self.arrows.stage, self.arrows.layer):
                prim.SetActive(bool(active))
        self._last_key = None

    def is_valid(self) -> bool:
        return self.arrows.is_valid()

    def set_opacity_scale(self, value: float) -> None:
        self.opacity_scale = float(value)
        self.arrows.set_opacity_scale(self.opacity_scale)

    def set_ambient(self, value: float) -> None:
        self.arrows.set_ambient(value)

    def render_at(self, hours_abs: float, *, interpolate: bool = True, force: bool = False) -> bool:
        if not self._visible:
            return False
        h = min(max(hours_abs, self.hours_abs[0]), self.hours_abs[-1])
        i, w = frame_at(self.hours_abs, h, interpolate)
        key = (i, round(w, 3))
        if key == self._last_key and not force:
            return False
        self.sequence.prefetch(range(i + 1, i + 1 + self.lookahead))
        first = self.sequence.get(i)
        if first is None:
            return False
        u, v = first
        if w > 0.0:
            nxt = self.sequence.get(i + 1)
            if nxt is None:
                return False
            u = u + (nxt[0] - u) * np.float32(w)
            v = v + (nxt[1] - v) * np.float32(w)
        if self.style.vmin is None or self.style.vmax is None:
            self.style.autoscale(np.hypot(u, v))
        self.arrows.update(u, v, self.style)
        self._last_key = key
        return True

    def close(self, remove_prim: bool = True) -> None:
        self.sequence.close()  # reference counted: the speed shell may still be using it
        if remove_prim:
            self.arrows.remove()

    def __repr__(self) -> str:
        return (f"<ArrowLayer {self.name} {self.arrows.n_arrows:,} arrows "
                f"r={self.arrows.radius:g} {'visible' if self._visible else 'hidden'}>")


class WeatherLayers:
    """Manages several WeatherLayer shells on one shared clock.

    Args:
        root: parent prim for every layer; hiding it hides them all.
        base_radius / separation: first shell's radius and the gap between shells
            (stage units). Separate shells avoid coplanar surfaces fighting.
        hours_per_second: data hours per wall-clock second.
        clock: "wall" (advance by frame dt), "timeline" (follow the Kit timeline) or
            "simulation" (follow a host app's simulation clock - see sim_clock).
        sim_clock: the object that owns the simulation clock, for clock="simulation".
            Anything that offers ``get_simulation_event_stream()`` plus one of
            ``get_simulation_utc_datetime()`` / ``get_current_datetime()`` / ``utc_datetime``
            works, as does a plain callable returning a UTC datetime (then the layers
            fall back to ticking on the app update event).
        sim_event_type: carb event type to listen for; defaults to the type named
            ``gvt.SIMULATION_TIME_UPDATED`` so nothing has to be imported from the host.
        sim_offset_hours: shift data time against simulation time (handy when the run
            you have on disk does not cover "now").
        max_upload_hz: cap on colour uploads per second, across all layers.
    """

    RENDER_SETTINGS_WATCH_S = 30.0

    def __init__(self, stage: Any = None, root: str = "/World/Weather", *,
                 base_radius: float = 64.0, separation: float = 0.3,
                 hours_per_second: float = 6.0, interpolate: bool = True,
                 loop: bool | None = None, clock: str = "wall", sim_clock: Any = None,
                 sim_event_type: int | None = None, sim_offset_hours: float = 0.0,
                 max_upload_hz: float | None = 30.0,
                 max_points: int | None = 400_000, unlit: bool = True,
                 emissive_intensity: float = 1000.0, ambient: float = 50.0,
                 material: str = "mdl",
                 double_sided: bool = False, backend: str = "auto",
                 usd_layer: Sdf.Layer | None = None, fractional_cutout: bool = True):
        if stage is None:
            import omni.usd

            stage = omni.usd.get_context().get_stage()
            if stage is None:
                raise RuntimeError("No USD stage is open")
        self.stage = stage
        self.root = Sdf.Path(root)
        self.usd_layer = usd_layer or stage.GetSessionLayer()
        self.base_radius = float(base_radius)
        self.separation = float(separation)
        self.hours_per_second = float(hours_per_second)
        self.interpolate = interpolate
        self.clock = clock
        # a simulation clock is a real timeline, so holding the ends beats wrapping
        self.loop = (clock != "simulation") if loop is None else bool(loop)
        self.sim_clock = sim_clock
        self.sim_event_type = sim_event_type
        self.sim_offset_hours = float(sim_offset_hours)
        self.max_upload_hz = max_upload_hz
        self.defaults = dict(max_points=max_points, unlit=unlit, material=material,
                             emissive_intensity=emissive_intensity, ambient=ambient,
                             double_sided=double_sided, backend=backend)
        self.fractional_cutout = fractional_cutout
        self.layers: dict[str, WeatherLayer] = {}
        self.epoch: _dt.datetime | None = None
        self.hours = 0.0
        self.playing = False
        self.on_tick: list[Callable[["WeatherLayers"], None]] = []
        self._sub: Any = None
        self._timeline: Any = None
        self._last_upload = 0.0
        self._rs_started = time.perf_counter()
        self._rs_last = 0.0
        self._rs_logged: set[str] = set()
        with Usd.EditContext(self.stage, self.usd_layer):
            UsdGeom.Xform.Define(self.stage, self.root)
        if self.fractional_cutout:
            for line in enable_fractional_cutout_opacity(True, self.stage):
                _log.info(f"render settings: {line}")
        _MANAGERS.append(self)

    # ---------------------------------------------------------------- layers
    def add(self, name: str, grib: str | Iterable[str] | None = None,
            select: Mapping[str, Any] | None = None, *, style: Style | None = None,
            cmap: Any = "turbo", vmin: float | None = None, vmax: float | None = None,
            opacity: Any = 0.55, opacity_ramp: Iterable[float] | None = None,
            log_scale: bool = False, stride: int | None = None, radius: float | None = None,
            visible: bool = True, **sphere_kwargs: Any) -> WeatherLayer:
        """Add a variable. ``grib`` is a glob/paths (None = the synthetic demo field)."""
        if name in self.layers:
            self.remove(name)
        if grib is None:
            from .sequence import SyntheticSequence

            sequence: Any = SyntheticSequence()
        else:
            from .sequence import GribSequence

            sequence = GribSequence(grib, select, stride=stride,
                                    max_points=self.defaults["max_points"])
        if style is None:
            ramp = list(opacity_ramp or [])
            style = Style(cmap=cmap, vmin=vmin, vmax=vmax, log_scale=log_scale,
                          opacity=OpacityRamp(*map(float, ramp)) if len(ramp) in (2, 4, 5)
                          else float(opacity))
        options = {k: v for k, v in self.defaults.items() if k != "max_points"}
        options.update(sphere_kwargs)
        layer = WeatherLayer(name, self.stage, self.root.AppendChild(_prim_name(name)), sequence,
                             style, self._radius_for(radius), layer=self.usd_layer, **options)
        self.layers[name] = layer
        self._rebase()
        layer.set_visible(visible)
        _log.info(f"layer '{name}': {len(sequence)} frames, {sequence.grid.n_points:,} vertices, "
                  f"radius {layer.sphere.radius:g}, {layer.time_range[0]:%Y-%m-%d %HZ}"
                  f" .. {layer.time_range[1]:%Y-%m-%d %HZ}")
        if self._sub is not None:
            layer.render_at(self._wrapped_hours(), interpolate=self.interpolate, force=True)
        return layer

    def add_wind(self, name: str, paths: str | Iterable[str],
                 select_u: Mapping[str, Any] | None = None, select_v: Mapping[str, Any] | None = None, *,
                 paths_v: str | Iterable[str] | None = None, mode: str = "both",
                 cmap: Any = "turbo", vmin: float | None = 0.0, vmax: float | None = 40.0,
                 opacity: Any = 0.45, opacity_ramp: Iterable[float] | None = None,
                 stride: int | None = None, step_deg: float = 5.0, length: float = 1.2,
                 speed_ref: float | None = None, width: float = 0.18, visible: bool = True,
                 radius: float | None = None, **sphere_kwargs: Any) -> dict[str, Any]:
        """Add u/v wind as a speed shell, arrows, or both (one decode shared by both).

        mode: "speed" (colour shell of wind speed), "arrows" (direction + speed darts)
        or "both" (default; the arrows sit one separation above the shell).
        """
        if mode not in ("both", "speed", "arrows"):
            raise ValueError(f"mode must be 'both', 'speed' or 'arrows', not {mode!r}")
        vector = VectorSequence(paths, select_u, select_v, paths_v=paths_v, stride=stride,
                                max_points=self.defaults["max_points"])
        ramp = list(opacity_ramp or [])
        made: dict[str, Any] = {}
        options = {k: v for k, v in self.defaults.items() if k != "max_points"}
        options.update(sphere_kwargs)

        def _style() -> Style:
            return Style(cmap=cmap, vmin=vmin, vmax=vmax,
                         opacity=OpacityRamp(*map(float, ramp)) if len(ramp) in (2, 4, 5)
                         else float(opacity))

        if mode in ("both", "speed"):
            speed = vector.component("speed")
            vector.retain()
            layer = WeatherLayer(name, self.stage, self.root.AppendChild(_prim_name(name)), speed,
                                 _style(), self._radius_for(radius), layer=self.usd_layer, **options)
            self.layers[name] = layer
            made["speed"] = layer
        if mode in ("both", "arrows"):
            arrow_name = f"{name}_arrows" if mode == "both" else name
            vector.retain()
            arrows = ArrowLayer(arrow_name, self.stage, self.root.AppendChild(_prim_name(arrow_name)),
                                vector, _style(), self._radius_for(None if mode == "both" else radius),
                                step_deg=step_deg, length=length,
                                speed_ref=float(speed_ref if speed_ref is not None else (vmax or 40.0)),
                                width=width, layer=self.usd_layer,
                                **{k: v for k, v in options.items()
                                   if k in ("unlit", "emissive_intensity", "ambient",
                                            "material")})
            self.layers[arrow_name] = arrows
            made["arrows"] = arrows
        self._rebase()
        for layer in made.values():
            layer.set_visible(visible)
            if self._sub is not None:
                layer.render_at(self._wrapped_hours(), interpolate=self.interpolate, force=True)
        _log.info(f"wind '{name}': {len(vector)} frames, {vector.grid.n_points:,} grid points, "
                  f"{', '.join(made)} - {vector.times[0]:%Y-%m-%d %HZ} .. {vector.times[-1]:%Y-%m-%d %HZ}")
        return made

    def _radius_for(self, radius: float | None) -> float:
        if radius is not None:
            return float(radius)
        used = {round(l.sphere.radius, 6) for l in self.layers.values()}
        candidate = self.base_radius
        while round(candidate, 6) in used:
            candidate += self.separation
        return candidate

    def _rebase(self) -> None:
        """Put every layer on one absolute-time axis (hours since the earliest frame)."""
        if not self.layers:
            self.epoch = None
            return
        epoch = min(l.times[0] for l in self.layers.values())
        if epoch != self.epoch:
            self.epoch = epoch
        for l in self.layers.values():
            l.set_epoch(self.epoch)

    def remove(self, name: str) -> None:
        layer = self.layers.pop(name, None)
        if layer is not None:
            layer.close()
            self._rebase()

    def clear(self) -> None:
        for name in list(self.layers):
            self.remove(name)

    def __getitem__(self, name: str) -> WeatherLayer:
        return self.layers[name]

    def __contains__(self, name: str) -> bool:
        return name in self.layers

    def __iter__(self):
        return iter(self.layers.values())

    # ---------------------------------------------------------------- visibility
    def set_visible(self, name: str, visible: bool) -> None:
        self.layers[name].set_visible(visible)

    def show(self, *names: str) -> None:
        for name in names or tuple(self.layers):
            self.layers[name].set_visible(True)

    def hide(self, *names: str) -> None:
        for name in names or tuple(self.layers):
            self.layers[name].set_visible(False)

    def toggle(self, name: str) -> bool:
        layer = self.layers[name]
        layer.set_visible(not layer.visible)
        return layer.visible

    def solo(self, name: str) -> None:
        """Show only this layer."""
        for other, layer in self.layers.items():
            layer.set_visible(other == name)

    @property
    def visible_names(self) -> list[str]:
        return [n for n, l in self.layers.items() if l.visible]

    def set_all_visible(self, visible: bool) -> None:
        """Hide/show the whole overlay at the root prim (layer states are kept)."""
        with Usd.EditContext(self.stage, self.usd_layer):
            img = UsdGeom.Imageable(self.stage.GetPrimAtPath(self.root))
            img.MakeVisible() if visible else img.MakeInvisible()

    def set_ambient(self, value: float) -> None:
        """Night-side brightness for every layer, on the light-intensity scale.

        Lit shells (``unlit=False``) go black where the sun doesn't reach them; this
        keeps them faintly readable. Roughly 1-3% of the scene's sun intensity; 0 for
        a dark night side. New layers inherit it.
        """
        self.defaults["ambient"] = max(0.0, float(value))
        for layer in self.layers.values():
            layer.set_ambient(self.defaults["ambient"])

    # ---------------------------------------------------------------- clock
    @property
    def span_hours(self) -> float:
        if not self.layers:
            return 0.0
        return float(max(l.hours_abs[-1] for l in self.layers.values()))

    @property
    def current_time(self) -> _dt.datetime | None:
        if self.epoch is None:
            return None
        return self.epoch + _dt.timedelta(hours=self._wrapped_hours())

    @property
    def time_range(self) -> tuple[_dt.datetime, _dt.datetime] | None:
        if self.epoch is None:
            return None
        return self.epoch, self.epoch + _dt.timedelta(hours=self.span_hours)

    def _wrapped_hours(self) -> float:
        return wrap_hours(self.hours, 0.0, self.span_hours, self.loop)

    def sync_to_simulation(self, sim_clock: Any, *, event_type: int | None = None,
                           offset_hours: float = 0.0, loop: bool = False) -> "WeatherLayers":
        """Follow a host app's simulation clock instead of wall time.

        ``sim_clock`` is the object owning the clock (in GVT, the GvtManager). Call
        before or after :meth:`start`; an existing subscription is swapped over.
        """
        self.sim_clock = sim_clock
        self.sim_event_type = event_type if event_type is not None else self.sim_event_type
        self.sim_offset_hours = float(offset_hours)
        self.clock = "simulation"
        self.loop = bool(loop)
        if self._sub is not None:  # re-subscribe on the new clock
            _release(self._sub)
            self._sub = None
            self.start(self.playing)
        return self

    @property
    def clock_adapter(self) -> SimClock:
        """Read/write view of the host clock (also what a time panel drives)."""
        return SimClock(self.sim_clock)

    def _simulation_datetime(self) -> _dt.datetime | None:
        return SimClock(self.sim_clock).now()

    def _subscribe_simulation(self) -> Any:
        """Tick on the host's simulation event, or on app update if it has no stream."""
        stream = self.clock_adapter.event_stream()
        if stream is None:
            _log.warn("sim_clock has no get_simulation_event_stream(); following it on app update")
            return subscribe_update(lambda _dt_: self._on_sim_event(None), f"{__package__}.layers")
        event_type = self.sim_event_type
        if event_type is None:
            import carb.events

            event_type = carb.events.type_from_string("gvt.SIMULATION_TIME_UPDATED")
        return stream.create_subscription_to_pop_by_type(
            event_type, self._on_sim_event, name=f"{__package__}.layers simulation clock")

    def start(self, play: bool = True) -> "WeatherLayers":
        if self._sub is None:
            if self.clock == "simulation" and self._simulation_datetime() is None:
                _log.error("clock='simulation' needs a sim_clock exposing a UTC datetime; "
                           "falling back to the wall clock")
                self.clock = "wall"
            if self.clock == "simulation":
                self._sub = self._subscribe_simulation()
            else:
                if self.clock == "timeline":
                    import omni.timeline

                    self._timeline = omni.timeline.get_timeline_interface()
                self._sub = subscribe_update(self._on_update, f"{__package__}.layers")
        self.playing = play
        self._apply_clock(0.0)  # land on the host clock before the first paint
        self.render(force=True)
        return self

    def stop(self) -> None:
        self.playing = False
        if self._sub is not None:
            _release(self._sub)
            self._sub = None

    def play(self) -> None:
        self.playing = True

    def pause(self) -> None:
        self.playing = False

    def toggle_play(self) -> bool:
        self.playing = not self.playing
        return self.playing

    def seek(self, hours: float) -> None:
        self.hours = float(hours)
        self.render(force=True)

    def seek_time(self, when: _dt.datetime) -> None:
        if self.epoch is None:
            return
        if when.tzinfo is None:
            when = when.replace(tzinfo=_dt.timezone.utc)
        self.seek((when - self.epoch).total_seconds() / 3600.0)

    @property
    def follows_simulation(self) -> bool:
        return self.clock == "simulation" and self.sim_clock is not None

    # ---------------------------------------------------------------- per frame
    def _on_update(self, dt: float) -> None:
        try:
            self.step(dt)
        except Exception as exc:  # noqa: BLE001 - never spam the log every frame
            _log.error(f"WeatherLayers stopped: {exc!r}")
            self.stop()

    def _on_sim_event(self, event: Any) -> None:
        """The host advanced its simulation clock: match the data to it."""
        try:
            self.step(0.0)
        except Exception as exc:  # noqa: BLE001
            _log.error(f"WeatherLayers stopped: {exc!r}")
            self.stop()

    def _apply_clock(self, dt: float) -> None:
        """Move the play head for this tick, from whichever clock is driving."""
        if self.clock == "simulation":
            now = self._simulation_datetime()
            if now is not None and self.epoch is not None and self.playing:
                self.hours = (now - self.epoch).total_seconds() / 3600.0 + self.sim_offset_hours
        elif self.clock == "timeline" and self._timeline is not None:
            self.hours = self._timeline.get_current_time() * self.hours_per_second
        elif self.playing:
            self.hours += dt * self.hours_per_second

    def step(self, dt: float) -> bool:
        if self.fractional_cutout:
            self._watch_render_settings()
        self._apply_clock(dt)
        if self.max_upload_hz:
            now = time.perf_counter()
            if now - self._last_upload < 1.0 / self.max_upload_hz:
                return False
        return self.render()

    def render(self, force: bool = False) -> bool:
        hours = self._wrapped_hours()
        uploaded = False
        for layer in list(self.layers.values()):
            if not layer.is_valid():
                _log.warn(f"layer '{layer.name}' lost its prim; dropping it")
                self.layers.pop(layer.name, None)
                continue
            uploaded |= layer.render_at(hours, interpolate=self.interpolate, force=force)
        if uploaded:
            self._last_upload = time.perf_counter()
        for callback in list(self.on_tick):
            callback(self)
        return uploaded

    def _watch_render_settings(self) -> None:
        now = time.perf_counter()
        if now - self._rs_started > self.RENDER_SETTINGS_WATCH_S or now - self._rs_last < 1.0:
            return
        self._rs_last = now
        for line in enable_fractional_cutout_opacity(True, self.stage):
            if line not in self._rs_logged:
                self._rs_logged.add(line)
                _log.info(f"render settings: {line}")

    # ---------------------------------------------------------------- teardown
    def close(self, remove_prims: bool = True) -> None:
        self.stop()
        for name in list(self.layers):
            self.layers[name].close(remove_prims)
            self.layers.pop(name, None)
        if remove_prims:
            with Usd.EditContext(self.stage, self.usd_layer):
                if self.usd_layer.GetPrimAtPath(self.root):
                    self.stage.RemovePrim(self.root)
        self.on_tick.clear()
        if self in _MANAGERS:
            _MANAGERS.remove(self)

    def __repr__(self) -> str:
        return f"<WeatherLayers {self.root} {list(self.layers)} at {self.current_time}>"


def close_all(remove_prims: bool = True) -> None:
    for manager in list(_MANAGERS):
        manager.close(remove_prims)


def _prim_name(name: str) -> str:
    return Tf.MakeValidIdentifier(name) or "Layer"
