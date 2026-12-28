"""omni.ui for StormPlayer: a control panel, and a legend drawn over the 3D view.

Play, pause and speed stay in the app's own time controls; see ui.py for why.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import omni.ui as ui

from .storm_mesh import dim_below

if TYPE_CHECKING:
    from .storm import StormPlayer

WINDOW_TITLE = "Storm"
LABEL_WIDTH = 100

# NOAA asks for credit, and that altered data not be presented as the original.
CREDIT = "Observed radar: NOAA MRMS, cropped and converted to feet"


class StormPanel:
    def __init__(self, player: "StormPlayer", width: int = 380, height: int = 220):
        self.player = player
        self._syncing = False
        self._resume = False  # the clock was running when the scrubber was grabbed
        self.window = ui.Window(WINDOW_TITLE, width=width, height=height,
                                position_x=20, position_y=50)  # clear of the storm
        with self.window.frame:
            self._build()
        player.on_change.append(self._sync)
        self._sync()

    def _build(self) -> None:
        player = self.player
        with ui.VStack(spacing=6, height=0):
            self._time_label = ui.Label("", height=22)
            with ui.HStack(height=24, spacing=6):
                ui.Label("Frame", width=LABEL_WIDTH)
                self.frame_model = ui.IntSlider(min=1, max=len(player.times),
                                                tooltip="Moves the simulation clock").model
            with ui.HStack(height=24, spacing=6):
                ui.Label("Vertical scale", width=LABEL_WIDTH)
                self.scale_model = ui.FloatSlider(min=1.0, max=10.0, step=0.5, format="%.1f x",
                                                  tooltip="1 = true proportions").model
            with ui.HStack(height=24, spacing=6):
                ui.Label("Flight level", width=LABEL_WIDTH)
                self.level_model = ui.IntSlider(
                    min=0, max=600, step=10,
                    tooltip="Grays out echo tops below this level; 0 = off. Compares feet above mean "
                            "sea level, not pressure altitude. Not for flight planning.").model
            self._level_label = ui.Label("", height=22)
            with ui.HStack(height=24, spacing=6):
                self.loop_model = ui.CheckBox(width=20).model
                ui.Label("Loop the storm", tooltip="Sends the simulation clock back to the first frame")

        self.scale_model.set_value(player.exaggeration)
        self.level_model.set_value(player.flight_level)
        self.loop_model.set_value(player.loop)
        self.frame_model.add_begin_edit_fn(self._on_grab)
        self.frame_model.add_end_edit_fn(self._on_release)
        self.frame_model.add_value_changed_fn(self._on_frame)
        self.scale_model.add_value_changed_fn(
            lambda m: player.set_exaggeration(max(1.0, m.get_value_as_float())))
        self.level_model.add_value_changed_fn(lambda m: player.set_flight_level(m.get_value_as_int()))
        self.loop_model.add_value_changed_fn(lambda m: setattr(player, "loop", m.get_value_as_bool()))

    # ---------------------------------------------------------------- scrubbing
    def _on_grab(self, _model: Any) -> None:
        # Hold the clock while dragging, or playback would pull the handle away.
        self._resume = not self.player.clock.paused
        self.player.clock.set_paused(True)

    def _on_release(self, _model: Any) -> None:
        if self._resume:
            self.player.clock.set_paused(False)
        self._resume = False

    def _on_frame(self, model: Any) -> None:
        if not self._syncing:
            self.player.seek(model.get_value_as_int() - 1)

    # ---------------------------------------------------------------- refresh
    def _sync(self) -> None:
        player = self.player
        if player.frame is None:
            self._time_label.text = (f"No data at this time. Storm runs {player.frame_time(0):%Y-%m-%d %H:%M} "
                                     f"to {player.frame_time(-1):%H:%MZ}")
        else:
            self._time_label.text = f"{player.frame_time(player.frame):%Y-%m-%d %H:%M:%SZ}   (observed radar)"
            self._syncing = True
            try:
                self.frame_model.set_value(player.frame + 1)
            finally:
                self._syncing = False
        if not player.flight_level:
            self._level_label.text = "All echo tops in color"
        elif player.frame is None:
            self._level_label.text = f"FL{player.flight_level:03d}"
        else:
            self._level_label.text = (f"FL{player.flight_level:03d}: {player.share_above():.1%} of the echo "
                                      "area reaches it")

    def destroy(self) -> None:
        if self._sync in self.player.on_change:
            self.player.on_change.remove(self._sync)
        if self.window is not None:
            self.window.destroy()
            self.window = None


class StormLegend:
    """Color scale, time, vertical scale and data credit, for anyone watching the view.

    Hidden with the storm, so it never labels a view that has no data in it.
    """

    BAR_WIDTH = 360
    FRAME_NAME = "talon_defense.gvt.storm_legend"

    def __init__(self, player: "StormPlayer", viewport_window: Any, title: str = ""):
        self.player = player
        self._title = title
        self._bar = ui.ByteImageProvider()
        self._level: int | None = None  # flight level the bar was last drawn for
        self._frame = viewport_window.get_frame(self.FRAME_NAME)
        with self._frame:
            self._build()
        player.on_change.append(self._sync)
        self._sync()

    def _build(self) -> None:
        low, high = (int(v / 1000) for v in self.player.color_range_ft)
        ticks = range(low, high + 1, 10)
        text, small = {"font_size": 16}, {"font_size": 14, "color": 0xFFCCCCCC}
        with ui.VStack():
            ui.Spacer()
            with ui.HStack(height=0):
                ui.Spacer(width=20)
                with ui.ZStack(width=self.BAR_WIDTH + 40, height=0):
                    ui.Rectangle(style={"background_color": 0xB0201C1A, "border_radius": 4})
                    with ui.HStack(height=0):
                        ui.Spacer(width=20)
                        with ui.VStack(width=self.BAR_WIDTH, height=0, spacing=4):
                            ui.Spacer(height=6)
                            self._time_label = ui.Label("", height=20, style={"font_size": 20})
                            self._units_label = ui.Label("", height=18, style=text)
                            ui.ImageWithProvider(self._bar, height=14,
                                                 fill_policy=ui.IwpFillPolicy.IWP_STRETCH)
                            with ui.HStack(height=16):
                                for value in ticks:
                                    first, last = value == low, value == high
                                    align = (ui.Alignment.LEFT if first else
                                             ui.Alignment.RIGHT if last else ui.Alignment.CENTER)
                                    # End labels get half a slot, so the rest center on their values.
                                    ui.Label(f"{value}+" if last else str(value), alignment=align, style=small,
                                             width=ui.Fraction(1 if first or last else 2))
                            self._scale_label = ui.Label("", height=18, style=text)
                            ui.Label(CREDIT, height=16, style=small)
                            ui.Spacer(height=6)
            ui.Spacer(height=20)

    def _sync(self) -> None:
        player = self.player
        self._frame.visible = player.frame is not None
        if player.frame is None:
            return
        self._time_label.text = f"{self._title}  {player.frame_time(player.frame):%Y-%m-%d %H:%MZ}".strip()
        self._scale_label.text = ("Heights at true scale" if player.exaggeration == 1 else
                                  f"Vertical scale exaggerated {player.exaggeration:g}x")
        if player.flight_level != self._level:
            self._level = player.flight_level
            self._units_label.text = "Echo top, thousand feet above sea level" + (
                f" (gray: under FL{self._level:03d})" if self._level else "")
            self._draw_bar()

    def _draw_bar(self) -> None:
        """The color scale, grayed below the flight level just as the storm is."""
        linear = self.player.color_scale
        feet = np.linspace(*self.player.color_range_ft, len(linear))
        linear = dim_below(linear, feet, self.player.flight_level * 100)
        srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
        rgba = np.concatenate([srgb, np.ones((len(srgb), 1))], axis=1)
        data = (rgba.clip(0, 1) * 255 + 0.5).astype(np.uint8)
        self._bar.set_bytes_data(data.reshape(-1).tolist(), [len(data), 1])

    def destroy(self) -> None:
        if self._sync in self.player.on_change:
            self.player.on_change.remove(self._sync)
        self._frame.clear()
