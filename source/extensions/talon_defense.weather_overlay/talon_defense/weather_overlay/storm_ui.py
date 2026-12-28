"""omni.ui panel for StormPlayer: frame scrubber, vertical scale and flight level.

Play, pause and speed stay in the app's own time controls; see ui.py for why.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import omni.ui as ui

if TYPE_CHECKING:
    from .storm import StormPlayer

WINDOW_TITLE = "Storm"
LABEL_WIDTH = 100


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
