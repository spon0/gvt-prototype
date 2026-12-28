# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import asyncio
import os
import time

import carb
import carb.settings
import omni.ext
import omni.kit.app
import omni.usd
from omni.kit.viewport.utility import (
    disable_selection,
    frame_viewport_prims,
    get_active_viewport,
    get_active_viewport_window,
    get_viewport_from_window_name,
)
from omni.usd import StageEventType, StageRenderingEventType
from pxr import UsdGeom, UsdLux, Gf, Sdf, Vt

from datetime import datetime, timedelta, UTC

from .constants import *

from .stage_loading import LoadingManager
from .stage_management import StageManager

from .camera_control import CameraControl
from .earth import Earth
from .globe_mesh import EARTH_RADIUS_M
from .markers import create_markers
from .sun import Sun

from talon_defense.weather_overlay import WeatherLayers, OpacityRamp, open_panel, fetch_gfs
from talon_defense.weather_overlay.storm import open_storm

# Any class derived from `omni.ext.IExt` in top level module (defined in
# `python.modules` of `extension.toml`) will be instantiated when extension
# gets enabled and `on_startup(ext_id)` will be called. Later when extension
# gets disabled on_shutdown() is called.
_SIM_MANAGER = None


def get_sim_manager() -> "GvtManager | None":
    """The running GvtManager, i.e. the app's master simulation clock."""
    return _SIM_MANAGER


class GvtManager(omni.ext.IExt):
    """This extension manages creating the loading and stage
    messaging managers"""
    def on_startup(self, ext_id):
        """This is called every time the extension is activated."""

        self._active = True

        global _SIM_MANAGER
        _SIM_MANAGER = self

        # Internal messaging state
        self._loading_manager: LoadingManager = LoadingManager()
        self._stage_manager: StageManager = StageManager()
        self._camera: CameraControl = CameraControl()
        self._earth: Earth = Earth()
        self._sun: Sun = Sun(self)
        self._weather = None
        self._storm = None

        usd_context = omni.usd.get_context()

        events_interface = carb.events.acquire_events_interface()
        self._simulation_event_stream = events_interface.create_event_stream()
        self._time_scale = 1000.0
        self._sim_paused = False
        self._time = time.time()
        self._prev_time = time.time()
        self.utc_datetime = datetime.now(UTC)
        self._clock_manager = None

        # Subscribe first so we don't miss an OPENED event that fires while
        # this extension is still loading.
        self._stage_event_sub = usd_context.get_stage_event_stream().create_subscription_to_pop(
            self._on_stage_event, name="talon_defense.geospatial_virtual_testbed_viewer_ext stage event"
        )

        # Drives the sun's rotation every rendered frame, independent of
        # whether the Kit timeline is playing -- appropriate for a viewer
        # app that a streaming client may open without ever pressing Play.
        self._app_update_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            self._on_app_update, name="sun update"
        )

        # In case a stage is already open by the time we get here (common
        # when this extension is enabled manually after the app has booted),
        # try immediately too.
        stage = usd_context.get_stage()
        if stage is not None:
            self._initialize_stage_and_environment(stage)

    def get_simulation_event_stream(self):
        return self._simulation_event_stream

    def get_simulation_utc_datetime(self) -> datetime:
        return self.utc_datetime

    # ---- master simulation clock -------------------------------------------------
    # Everything that shows a moment in time (the sun, the weather overlay, anything
    # else subscribed to SIMULATION_TIME_UPDATED) reads this clock, so these are the
    # only controls that need to exist for time.

    def set_simulation_utc_datetime(self, when: datetime) -> None:
        """Jump the master clock, and tell the followers even while paused."""
        self.utc_datetime = when if when.tzinfo is not None else when.replace(tzinfo=UTC)
        self._simulation_event_stream.push(SIMULATION_TIME_UPDATED)
        self._simulation_event_stream.pump()

    def get_simulation_time_scale(self) -> float:
        return self._time_scale

    def set_simulation_time_scale(self, scale: float) -> None:
        """Simulated seconds per real second (1000 = ~16.7 simulated minutes a second)."""
        self._time_scale = max(0.0, float(scale))

    def is_simulation_paused(self) -> bool:
        return self._sim_paused

    def set_simulation_paused(self, paused: bool) -> None:
        self._sim_paused = bool(paused)

    def toggle_simulation_paused(self) -> bool:
        self.set_simulation_paused(not self._sim_paused)
        return self._sim_paused

    # ---- night side ---------------------------------------------------------------
    # The sun is the only real light, so without these the unlit hemisphere is pure
    # black. Both knobs are a fraction/level you can dial live from the Script Editor.

    def set_night_fill(self, fraction: float) -> None:
        """Brightness of the anti-solar fill light, as a fraction of the sun (0 = off)."""
        self._sun.set_night_fill(fraction)

    def set_weather_ambient(self, intensity: float) -> None:
        """Night-side glow of the weather shells (light-intensity scale, 0 = dark)."""
        if self._weather is not None:
            self._weather.set_ambient(intensity)

    def _make_axes(self):
        stage = omni.usd.get_context().get_stage()
        L = 6371.0   # axis length — scale to your stage units

        axes = {
            "X": (Gf.Vec3f(L, 0, 0), Gf.Vec3f(1, 0, 0)),
            "Y": (Gf.Vec3f(0, L, 0), Gf.Vec3f(0, 1, 0)),
            "Z": (Gf.Vec3f(0, 0, L), Gf.Vec3f(0, 0, 1)),
        }

        UsdGeom.Xform.Define(stage, "/World/Axes")

        for name, (end, color) in axes.items():
            curve = UsdGeom.BasisCurves.Define(stage, f"/World/Axes/{name}")
            curve.CreateTypeAttr().Set(UsdGeom.Tokens.linear)
            curve.CreateCurveVertexCountsAttr().Set(Vt.IntArray([2]))
            curve.CreatePointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0, 0, 0), end]))
            curve.CreateWidthsAttr().Set(Vt.FloatArray([10.0, 10.0]))
            curve.SetWidthsInterpolation(UsdGeom.Tokens.vertex)

            cp = curve.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant)
            cp.Set(Vt.Vec3fArray([color]))

        print(UsdGeom.GetStageUpAxis(stage))

    def _on_app_update(self, event):
        self._time = time.time()
        delta_time = self._time - self._prev_time

        # The app update stream delivers app-update events (one per frame), not
        # omni.usd StageRenderingEventType values, so filtering on NEW_FRAME here
        # never matched and the clock never advanced. Advance once per update instead.
        if self._active and not self._sim_paused:

            self.utc_datetime += (delta_time * timedelta(seconds=self._time_scale))
            self._simulation_event_stream.push(SIMULATION_TIME_UPDATED)
            self._simulation_event_stream.pump()

        self._prev_time = self._time

    def _initialize_stage_and_environment(self, stage):
            if stage is not None:
                # Set up-axis to Z
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

                self._earth.create_earth(stage)
                if carb.settings.get_settings().get(GEO_MARKERS_SETTING):
                    create_markers(stage)
                self._sun.create_sun(stage)
                self._create_starfield(stage)
                #self._demo_weather(stage)

                self._camera.apply_selection_lock_and_pivot(get_active_viewport(), stage)
                self._show_storm(stage)

                if self._clock_manager is None:
                    from .time_manager import TimeControlFrame

                    # A ui.Frame has to be built inside a parent to appear at all;
                    # the viewport window's own named frame is what makes it an
                    # overlay on top of the 3D view.
                    viewport_window = get_active_viewport_window()
                    if viewport_window is not None:
                        with viewport_window.get_frame("talon_defense.gvt.time_controls"):
                            self._clock_manager = TimeControlFrame(self)
                    else:
                        carb.log_warn("[gvt] no viewport window yet: time controls not built")


    def _show_storm(self, stage):
        """Play the configured echo tops, with the simulation clock moved to the storm."""
        if self._storm is not None:  # a new stage was opened
            self._storm.destroy()
            self._storm = None
        settings = carb.settings.get_settings()
        path = settings.get(STORM_FILE_SETTING)
        if not path:
            return
        try:
            self._storm = open_storm(
                stage, path, self,
                viewport_window=get_active_viewport_window(),
                title=settings.get(STORM_TITLE_SETTING) or "",
                earth_radius=EARTH_RADIUS_M * EARTH_DISPLAY_SCALE,
                exaggeration=float(settings.get(STORM_EXAGGERATION_SETTING)))
        except (OSError, KeyError, ValueError) as exc:
            carb.log_error(f"[gvt] storm not shown, could not use {path}: {exc}")
            return
        self.set_simulation_time_scale(float(settings.get(STORM_SPEED_SETTING)))
        self._storm.seek(int(settings.get(STORM_FRAME_SETTING)))
        asyncio.ensure_future(self._camera.look_at(get_active_viewport(), *self._storm.center))

    def _on_stage_event(self, event):
        if event.type == int(StageEventType.OPENED):
            self._initialize_stage_and_environment(omni.usd.get_context().get_stage())

    def _create_starfield(self, stage):
        # Guard against re-creating it every time OPENED fires (new stage,
        # hot-reload during dev, etc.) -- same pattern as _create_earth.
        if stage.GetPrimAtPath(STARFIELD_PATH):
            return

        if not stage.GetPrimAtPath(BACKGROUND_SCOPE_PATH):
            UsdGeom.Scope.Define(stage, BACKGROUND_SCOPE_PATH)

        starfield = UsdLux.DomeLight.Define(stage, STARFIELD_PATH)
        # Explicit Sdf.AssetPath, not a raw string -- inputs:texture:file is
        # asset-typed, and leaving USD to guess the conversion is exactly the
        # kind of thing that can silently leave the attribute unset (dome
        # exists, texture never loads, so nothing renders -- indistinguishable
        # from "no stars"). This mirrors how the earth's diffuse texture is
        # wired up.
        starfield.CreateTextureFileAttr(Sdf.AssetPath(STARFIELD_TEXTURE_PATH))
        starfield.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        starfield.CreateIntensityAttr(STARFIELD_INTENSITY)

        # This DomeLight exists purely to be *seen* as a backdrop -- it
        # should never actually light the scene (that's the sun's and,
        # previously, the ambient light's job). Zeroing both diffuse and
        # specular makes it a visual-only skybox: the renderer still shows
        # its texture wherever the camera sees empty space, but it
        # contributes nothing to how the Earth (or anything else) is lit.
        starfield.CreateDiffuseAttr(0.0)
        starfield.CreateSpecularAttr(0.0)

        carb.log_warn(
            "created starfield "
            f"backdrop at {STARFIELD_PATH} from {STARFIELD_TEXTURE_PATH}"
        )

    def _demo_weather(self, stage):
        # Make a session directory in C:\data\gfs
        import uuid
        sessionDir = os.path.join('C:/', 'data', 'gfs', str(uuid.uuid4()))
        os.makedirs(sessionDir, exist_ok=True)

        # Download demo weather features

        data_collectors = [
            fetch_gfs.FetchGFS("pwat", out=sessionDir),
            fetch_gfs.FetchGFS("tcdc", out=sessionDir),
            fetch_gfs.FetchGFS("wind10m", out=sessionDir)
        ]
        for dc in data_collectors:
            dc.fetch()

        # clock="simulation" ties the weather to this extension's simulation clock
        # (the SIMULATION_TIME_UPDATED stream + get_simulation_utc_datetime), so the
        # weather, the sun and anything else on that clock show the same instant.
        w = WeatherLayers(base_radius=66.0, separation=0.1, unlit=False,
                          clock="simulation", sim_clock=self)
        self._weather = w
        w.add("pwat", f"{sessionDir}/*.pwat.*.grib2", {"shortName": "pwat"},
            cmap="turbo", opacity_ramp=[20, 60, 0.0, 0.15])
        w.add("tcdc", f"{sessionDir}/*.tcdc.*.grib2", {"shortName": "tcc"},
            cmap="white", opacity_ramp=[0, 100, 0.0, 0.15])
        w.add_wind("wind10m", f"{sessionDir}/*.wind10m.*.grib2",
           {"shortName": "10u"}, {"shortName": "10v"}, vmin=0, vmax=30, step_deg=0.75, length=1.1, speed_ref=2, mode="arrows")
        w.start(); open_panel(w)

    def on_shutdown(self):
        """This is called every time the extension is deactivated. It is used to
        clean up the extension state."""
        # Resetting the state.
        global _SIM_MANAGER
        _SIM_MANAGER = None
        self._stage_event_sub = None
        self._app_update_sub = None
        if self._storm is not None:
            self._storm.destroy()
            self._storm = None
        if self._clock_manager:
            self._clock_manager.destroy()
            self._clock_manager = None

        # Dropping the last reference restores normal selection behavior --
        # see disable_selection()'s docs on _setup_camera_and_selection.
        self._selection_disabler = None
        if self._loading_manager:
            self._loading_manager.on_shutdown()
            self._loading_manager = None
        if self._stage_manager:
            self._stage_manager.on_shutdown()
            self._stage_manager = None
