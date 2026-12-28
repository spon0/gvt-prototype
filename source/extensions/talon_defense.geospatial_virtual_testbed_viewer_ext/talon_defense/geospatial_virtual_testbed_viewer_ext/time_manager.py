"""Master simulation time controls (the viewport clock overlay).

One transport for the whole app: it reads and writes GvtManager's simulation clock,
and everything that follows SIMULATION_TIME_UPDATED - the sun, the weather overlay -
moves with it. Overlay panels carry no transport of their own.
"""
from datetime import datetime
from typing import Optional

import carb
import omni.ui as ui
from omni.kit.viewport.utility import get_active_viewport_window
from pytz import UTC

from .constants import SIMULATION_TIME_UPDATED
from .style import _PAUSE, _PLAY, clock_box, clock_label, SIMULATION_CONTROLS


class TimeControlFrame(ui.Frame):
    """Master simulation time controls: play/pause, the date/time, and the speed.

    These are the only time controls in the app. They read and write GvtManager's
    clock (`utc_datetime` and `_time_scale`), which the sun, the weather overlay and
    anything else subscribed to SIMULATION_TIME_UPDATED follow, so one transport
    moves everything together. Per-overlay panels (e.g. Weather Layers) carry no
    transport of their own.
    """

    MIN_SPEED = 1.0
    MAX_SPEED = 3600.0  # one simulated hour per real second

    def __init__(self, manager):
        super().__init__(spacing=0, style=SIMULATION_CONTROLS)

        self._manager = manager
        self._syncing = False
        self._play_button = None
        self._speed_label = None
        self._datetime_fields: list[ui.IntField] = []

        now = manager.get_simulation_utc_datetime()
        self.year_model = ui.SimpleIntModel(now.year)
        self.month_model = ui.SimpleIntModel(now.month)
        self.day_model = ui.SimpleIntModel(now.day)
        self.hour_model = ui.SimpleIntModel(now.hour)
        self.minute_model = ui.SimpleIntModel(now.minute)
        self.second_model = ui.SimpleIntModel(now.second)
        self.time_scale_model = ui.SimpleFloatModel(manager.get_simulation_time_scale())

        self._window: Optional[ui.Window] = get_active_viewport_window()
        self._margin = 20

        # The readout follows the master clock itself, so it stays honest no matter
        # who moved time (this frame, a script, or a future scenario player).
        self._subscription = manager.get_simulation_event_stream().create_subscription_to_pop_by_type(
            event_type=SIMULATION_TIME_UPDATED,
            fn=self._on_sim_time,
        )

        self.set_build_fn(self._build_fn)

    def destroy(self):
        self._subscription = None
        super().destroy()

    def _build_fn(self):
        w, h = 320, 100
        paused = self._manager.is_simulation_paused()
        with ui.Placer(offset_x=self._window.width * 0.5 - w * 0.65, offset_y=self._window.height - self._margin - h - 25):
                with ui.ZStack(width=w, height=h, content_clipping=1, opaque_for_mouse_events=True):
                    ui.Rectangle(width=ui.Percent(100), height=ui.Percent(100))
                    with ui.VStack(spacing=0):

                        # --- SECTION FOR SIMULATION CONTROL ---
                        with ui.HStack(height=30, spacing=0):
                            # play/pause button
                            btn = ui.Button(
                                "",
                                tooltip='Play/Pause Simulation',
                                width=0,
                                height=0,
                                image_width=25,
                                image_height=25,
                                image_url=_PLAY if paused else _PAUSE,
                            )
                            btn.set_clicked_fn(self._on_play_pause_click)
                            self._play_button = btn

                            self._datetime_fields = []

                            def build_year_box(model):
                                o = ui.IntField(model, enabled=paused, width=50, style=clock_box)
                                self._datetime_fields.append(o)
                            def build_date_box(model):
                                o = ui.IntField(model, enabled=paused, width=30, style=clock_box)
                                self._datetime_fields.append(o)
                            def build_time_box(model):
                                o = ui.IntField(model, enabled=paused, width=30, style=clock_box)
                                self._datetime_fields.append(o)

                            ui.Label("Time:")
                            build_date_box(self.month_model)
                            ui.Label("/", style=clock_label, width=3)
                            build_date_box(self.day_model)
                            ui.Label("/", style=clock_label, width=3)
                            build_year_box(self.year_model)
                            ui.Spacer(width=10)
                            build_time_box(self.hour_model)
                            ui.Label(":", style=clock_label, width=3)
                            build_time_box(self.minute_model)
                            ui.Label(":", style=clock_label, width=3)
                            build_time_box(self.second_model)
                            ui.Label("Z", style=clock_label, width=10)

                        ui.Spacer()
                        with ui.HStack(height=30, spacing=3):

                            ui.Label("Speed:")
                            # A slider for more intuitive speed control
                            ui.FloatSlider(self.time_scale_model, min=self.MIN_SPEED,
                                           max=self.MAX_SPEED, step=1.0,
                                           format="%.0f x", width=ui.Percent(55))
                            self._speed_label = ui.Label(self._describe_scale(), width=72,
                                                         tooltip="Simulated time per real second")
                            self.time_scale_model.add_value_changed_fn(self._on_scale_changed)

    # ------------------------------------------------------------------ writing
    def _on_play_pause_click(self):
        """Pausing frees the date boxes; playing adopts whatever was typed in them."""
        if self._manager.is_simulation_paused():
            self._apply_datetime_fields()
            self._manager.set_simulation_paused(False)
        else:
            self._manager.set_simulation_paused(True)
        self._refresh_editable()

    def _apply_datetime_fields(self):
        try:
            when = datetime(
                self.year_model.get_value_as_int(),
                self.month_model.get_value_as_int(),
                self.day_model.get_value_as_int(),
                self.hour_model.get_value_as_int(),
                self.minute_model.get_value_as_int(),
                self.second_model.get_value_as_int(),
                tzinfo=UTC,
            )
        except ValueError as exc:
            carb.log_warn(f"[gvt] simulation time not set: {exc}")
            return
        self._manager.set_simulation_utc_datetime(when)

    def _on_scale_changed(self, model):
        if self._syncing:
            return
        self._manager.set_simulation_time_scale(model.get_value_as_float())
        if self._speed_label:
            self._speed_label.text = self._describe_scale()

    def _describe_scale(self) -> str:
        scale = self._manager.get_simulation_time_scale()
        if scale <= 0:
            return "stopped"
        if scale < 60:
            return f"{scale:g} s/s"
        if scale < 3600:
            return f"{scale / 60:.1f} min/s"
        if scale < 86400:
            return f"{scale / 3600:.1f} h/s"
        return f"{scale / 86400:.2f} day/s"

    def _refresh_editable(self):
        paused = self._manager.is_simulation_paused()
        if self._play_button:
            self._play_button.image_url = _PLAY if paused else _PAUSE
        for dt_field in self._datetime_fields:
            dt_field.enabled = paused

    # ------------------------------------------------------------------ reading
    def _on_sim_time(self, event):
        """The master clock moved: mirror it into the readout.

        While paused it only moves when something sets it (e.g. the storm scrubber).
        The boxes must follow, since playing adopts whatever they say.
        """
        current_dt = self._manager.get_simulation_utc_datetime()
        self._syncing = True
        try:
            self.year_model.set_value(current_dt.year)
            self.month_model.set_value(current_dt.month)
            self.day_model.set_value(current_dt.day)
            self.hour_model.set_value(current_dt.hour)
            self.minute_model.set_value(current_dt.minute)
            self.second_model.set_value(current_dt.second)
        finally:
            self._syncing = False
