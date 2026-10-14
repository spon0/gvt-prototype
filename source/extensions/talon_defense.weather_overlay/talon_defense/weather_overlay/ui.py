"""omni.ui panel for WeatherLayers: the layers themselves - visibility, opacity, colormap.

    from talon_defense.weather_overlay import open_panel
    open_panel()          # uses the running manager (weather_layers())

Time is deliberately NOT controlled here. On a simulation clock the host app owns
the transport (play/pause, speed, date), so this panel only shows which instant the
data is on and offers a Follow/Hold switch for detaching one overlay from it. With
the wall clock the manager's own play()/pause()/seek() still work from script.
"""
from __future__ import annotations

from typing import Any

import omni.ui as ui

from . import _log
from .layers import WeatherLayers, weather_layers
from .style import COLORMAPS

WINDOW_TITLE = "Weather Layers"
_PANELS: list["WeatherPanel"] = []


class WeatherPanel:
    """A window with one row per layer plus the shared transport controls."""

    def __init__(self, manager: WeatherLayers | None = None, width: int = 420, height: int = 320):
        self.manager = manager or weather_layers()
        if self.manager is None:
            raise RuntimeError("No WeatherLayers manager: create one, or pass it in")
        self._syncing = False
        self._time_label: Any = None
        self._follow_model: Any = None
        self._rows: dict[str, dict[str, Any]] = {}
        self.window = ui.Window(WINDOW_TITLE, width=width, height=height)
        self.window.frame.set_build_fn(self._build)
        self.window.frame.rebuild()
        self.manager.on_tick.append(self._on_tick)
        _PANELS.append(self)

    # ---------------------------------------------------------------- build
    def _build(self) -> None:
        self._rows.clear()
        with ui.VStack(spacing=6, height=0):
            self._build_status()
            ui.Separator(height=6)
            if not self.manager.layers:
                ui.Label("No layers. Add one with WeatherLayers.add(...)", alignment=ui.Alignment.CENTER)
            for name in list(self.manager.layers):
                self._build_layer_row(name)
            ui.Separator(height=6)
            with ui.HStack(height=24, spacing=4):
                ui.Button("Show all", clicked_fn=lambda: self._all(True))
                ui.Button("Hide all", clicked_fn=lambda: self._all(False))
                ui.Button("Rebuild", clicked_fn=self.rebuild)

    def _build_status(self) -> None:
        """What the data is showing, and whether it tracks the host clock."""
        follow = self.manager.follows_simulation
        with ui.HStack(height=24, spacing=6):
            ui.Label("Showing", width=56)
            self._time_label = ui.Label(self._time_text(), width=230,
                                        tooltip="Valid time of the data on screen")
        with ui.HStack(height=24, spacing=6):
            if follow:
                checkbox = ui.CheckBox(width=20)
                checkbox.model.set_value(self.manager.playing)
                checkbox.model.add_value_changed_fn(
                    lambda m: self._set_follow(m.get_value_as_bool()))
                self._follow_model = checkbox.model
                ui.Label("Follow the simulation clock", width=0,
                         tooltip="Off holds the weather at the current instant while the "
                                 "simulation keeps running. Time, speed and date live in the "
                                 "simulation time controls.")
            else:
                ui.Label(f"Wall clock, {self.manager.hours_per_second:g} data h/s "
                         f"({'playing' if self.manager.playing else 'paused'})", width=0)

    def _build_layer_row(self, name: str) -> None:
        layer = self.manager.layers[name]
        row: dict[str, Any] = {}
        with ui.HStack(height=24, spacing=6):
            checkbox = ui.CheckBox(width=20)
            checkbox.model.set_value(layer.visible)
            checkbox.model.add_value_changed_fn(
                lambda m, n=name: self._on_visible(n, m.get_value_as_bool()))
            row["visible"] = checkbox.model
            units = f" [{layer.units}]" if layer.units else ""
            ui.Label(f"{name}{units}", width=110, tooltip=str(layer))
            opacity = ui.FloatSlider(min=0.0, max=1.0, step=0.01, width=110)
            opacity.model.set_value(layer.opacity_scale)
            opacity.model.add_value_changed_fn(
                lambda m, n=name: self._on_opacity(n, m.get_value_as_float()))
            row["opacity"] = opacity.model
            names = list(COLORMAPS)
            current = layer.style.cmap if isinstance(layer.style.cmap, str) else None
            combo = ui.ComboBox(names.index(current) if current in names else 0, *names, width=90)
            combo.model.add_item_changed_fn(
                lambda m, _i, n=name, opts=names: self._on_cmap(n, opts[m.get_item_value_model().as_int]))
            row["cmap"] = combo.model
            ui.Button("Solo", width=44, clicked_fn=lambda n=name: self._on_solo(n))
        self._rows[name] = row

    def rebuild(self) -> None:
        """Re-read the manager's layers (call after add/remove)."""
        self.window.frame.rebuild()

    # ---------------------------------------------------------------- events
    def _set_follow(self, follow: bool) -> None:
        if self._syncing:
            return
        self.manager.play() if follow else self.manager.pause()

    def _on_visible(self, name: str, visible: bool) -> None:
        if not self._syncing and name in self.manager:
            self.manager.set_visible(name, visible)

    def _on_opacity(self, name: str, value: float) -> None:
        if not self._syncing and name in self.manager:
            self.manager[name].set_opacity_scale(value)

    def _on_cmap(self, name: str, cmap: str) -> None:
        if self._syncing or name not in self.manager:
            return
        layer = self.manager[name]
        layer.style.cmap = cmap
        layer.restyle()

    def _on_solo(self, name: str) -> None:
        self.manager.solo(name)
        self._sync()

    def _all(self, visible: bool) -> None:
        self.manager.show() if visible else self.manager.hide()
        self._sync()

    # ---------------------------------------------------------------- refresh
    def _time_text(self) -> str:
        now = self.manager.current_time
        if now is None:
            return "no data"
        held = self.manager.follows_simulation and not self.manager.playing
        return f"{now:%a %d %b %H:%MZ}{'  (held)' if held else ''}"

    def _on_tick(self, _manager: WeatherLayers) -> None:
        try:
            self._sync()
        except Exception as exc:  # noqa: BLE001 - a dead widget must not kill the clock
            _log.warn(f"weather panel refresh failed: {exc}")
            self.destroy()

    def _sync(self) -> None:
        self._syncing = True
        try:
            if self._time_label:
                self._time_label.text = self._time_text()
            if self._follow_model is not None and \
                    self._follow_model.get_value_as_bool() != self.manager.playing:
                self._follow_model.set_value(self.manager.playing)
            for name, row in self._rows.items():
                layer = self.manager.layers.get(name)
                if layer is None:
                    continue
                if row["visible"].get_value_as_bool() != layer.visible:
                    row["visible"].set_value(layer.visible)
        finally:
            self._syncing = False

    # ---------------------------------------------------------------- teardown
    def destroy(self) -> None:
        if self._on_tick in self.manager.on_tick:
            self.manager.on_tick.remove(self._on_tick)
        if self.window is not None:
            self.window.destroy()
            self.window = None
        if self in _PANELS:
            _PANELS.remove(self)


def open_panel(manager: WeatherLayers | None = None) -> WeatherPanel:
    """Open (or re-open) the panel for a manager."""
    close_panels()
    return WeatherPanel(manager)


def close_panels() -> None:
    for panel in list(_PANELS):
        panel.destroy()
