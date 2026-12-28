"""Echo top frames, from tools/convert_mrms_echotop.py, played as a 3D surface on the globe.

The player owns no transport: it shows whichever frame is current on the host's
simulation clock, like the weather layers do. Its controls are in storm_ui.py.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Callable

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

from . import _log
from .player import subscribe_update
from .sim_clock import SimClock
from .storm_mesh import StormMesh, build_storm_mesh, dim_below, end_time, frame_at
from .style import Style
from .usd_sphere import COLOR_PRIMVAR, OPACITY_PRIMVAR, define_data_material

STORM_PATH = Sdf.Path("/World/Storm")
COLOR_RANGE_FT = (0.0, 60000.0)  # fixed, so a color means the same height in every frame

# Mostly glowing, slightly lit: enough sun to shade the relief, little enough that the
# rendered colors still match the color scale. Tuned against the viewer's exposure.
LIT_SHARE = 0.1
GLOW = 2000.0


class StormPlayer:
    """Keeps the surface at STORM_PATH on the frame the simulation clock points to.

    ``earth_radius`` is in stage units and ``sim_clock`` is the host clock object (see
    SimClock). Outside the data's time range the surface is hidden, not held. Lives in
    the session layer, so it is never saved into the user's stage.
    """

    def __init__(self, stage: Usd.Stage, npz_path: str, sim_clock: Any, *,
                 earth_radius: float, exaggeration: float = 3.0):
        with np.load(npz_path) as data:
            self._lat, self._lon = data["lat"], data["lon"]
            self.times, self._top_ft = data["time"], data["top_ft"]
        self.clock = SimClock(sim_clock)
        self.loop = True
        self.frame: int | None = None  # frame on screen; None = clock is outside the data
        self.exaggeration = float(exaggeration)
        self.flight_level = 0  # hundreds of feet; 0 = no highlighting
        self.on_change: list[Callable[[], None]] = []
        self._stage = stage
        self._earth_radius = float(earth_radius)
        self._style = Style(cmap="viridis", vmin=COLOR_RANGE_FT[0], vmax=COLOR_RANGE_FT[1], opacity=1.0)
        self.panel: Any = None  # these two are set by open_storm
        self.legend: Any = None
        # At the current exaggeration, filled as frames play. About 4 MB each, but building
        # one takes longer than a rendered frame, so later loops play smoother.
        self._meshes: dict[int, StormMesh] = {}
        self._define_prim()
        self._subscription = subscribe_update(self._on_update, name="gvt.storm")

    # ---------------------------------------------------------------- reading
    @property
    def center(self) -> tuple[float, float]:
        """Latitude and longitude of the middle of the grid."""
        return float(self._lat.mean()), float(self._lon.mean())

    def frame_time(self, frame: int) -> dt.datetime:
        return dt.datetime.fromtimestamp(int(self.times[frame]), dt.timezone.utc)

    def share_above(self) -> float:
        """Fraction of this frame's echo area whose top reaches the flight level."""
        if self.frame is None:
            return 0.0
        top = self._top_ft[self.frame]
        return float((top >= self.flight_level * 100).sum() / max(1, np.isfinite(top).sum()))

    @property
    def color_range_ft(self) -> tuple[float, float]:
        return COLOR_RANGE_FT

    @property
    def color_scale(self) -> np.ndarray:
        """(N, 3) linear RGB, evenly spaced over color_range_ft."""
        return self._style.lut

    # ---------------------------------------------------------------- controls
    def seek(self, frame: int) -> None:
        """Move the simulation clock to a frame."""
        self.clock.set_now(self.frame_time(min(max(int(frame), 0), len(self.times) - 1)))
        self.refresh()

    def set_exaggeration(self, exaggeration: float) -> None:
        self.exaggeration = float(exaggeration)
        self._meshes.clear()
        self._draw()

    def set_flight_level(self, flight_level: int) -> None:
        self.flight_level = max(0, int(flight_level))
        self._draw()

    def destroy(self) -> None:
        self._subscription = None
        for widget in (self.panel, self.legend):
            if widget is not None:
                widget.destroy()
        self.panel = self.legend = None
        self.on_change.clear()
        layer = self._stage.GetSessionLayer() if self._stage else None
        if layer and layer.GetPrimAtPath(STORM_PATH):
            with Usd.EditContext(self._stage, layer):
                self._stage.RemovePrim(STORM_PATH)

    # ---------------------------------------------------------------- playback
    def _on_update(self, *_: Any) -> None:
        now = self.clock.now()
        if now is None:
            return
        if self.loop and not self.clock.paused and now.timestamp() >= end_time(self.times):
            self.clock.set_now(self.frame_time(0))
        self.refresh()

    def refresh(self) -> None:
        """Show the clock's current frame, if it is not already on screen."""
        now = self.clock.now()
        frame = None if now is None else frame_at(self.times, now.timestamp())
        if frame != self.frame:
            self.frame = frame
            self._draw()

    # ---------------------------------------------------------------- drawing
    def _define_prim(self) -> None:
        with Usd.EditContext(self._stage, self._stage.GetSessionLayer()):
            mesh = UsdGeom.Mesh.Define(self._stage, STORM_PATH.AppendChild("EchoTop"))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateDoubleSidedAttr(True)
            mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            primvars = UsdGeom.PrimvarsAPI(mesh.GetPrim())
            self._color = primvars.CreatePrimvar(COLOR_PRIMVAR, Sdf.ValueTypeNames.Color3fArray,
                                                 UsdGeom.Tokens.vertex)
            self._opacity = primvars.CreatePrimvar(OPACITY_PRIMVAR, Sdf.ValueTypeNames.FloatArray,
                                                   UsdGeom.Tokens.vertex)
            primvars.CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool,
                                   UsdGeom.Tokens.constant).Set(True)  # they would hide the storm itself
            material = define_data_material(self._stage, STORM_PATH.AppendPath("Looks/EchoTop"),
                                            unlit=False, ambient=GLOW / LIT_SHARE)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        self._mesh = mesh

    def _draw(self) -> None:
        """Write the current frame: a few ms, since the shape differs in every frame."""
        if not self._mesh.GetPrim().IsValid():
            return  # the stage was closed under us
        with Usd.EditContext(self._stage, self._stage.GetSessionLayer()):
            if self.frame is None:
                self._mesh.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            else:
                self._write(self._mesh_for(self.frame))
        for callback in list(self.on_change):
            callback()

    def _mesh_for(self, frame: int) -> StormMesh:
        if frame not in self._meshes:
            self._meshes[frame] = build_storm_mesh(self._lat, self._lon, self._top_ft[frame],
                                                   self._earth_radius, self.exaggeration)
        return self._meshes[frame]

    def _write(self, storm: StormMesh) -> None:
        rgb, alpha = self._style.colorize(storm.top_ft)
        if self.flight_level:
            rgb = dim_below(rgb, storm.top_ft, self.flight_level * 100)
        points = Vt.Vec3fArray.FromNumpy(storm.points)
        mesh = self._mesh
        with Sdf.ChangeBlock():  # one notice, so the renderer never sees mismatched arrays
            mesh.GetPointsAttr().Set(points)
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(storm.normals))
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(storm.face_counts))
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(storm.face_indices))
            mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points))
            self._color.Set(Vt.Vec3fArray.FromNumpy(rgb * np.float32(LIT_SHARE)))
            self._opacity.Set(Vt.FloatArray.FromNumpy(alpha))
            mesh.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)


def open_storm(stage: Usd.Stage, npz_path: str, sim_clock: Any, *, viewport_window: Any = None,
               title: str = "", **kwargs: Any) -> StormPlayer:
    """Start a player, open its panel and draw its legend over ``viewport_window``."""
    from .storm_ui import StormLegend, StormPanel

    player = StormPlayer(stage, npz_path, sim_clock, **kwargs)
    player.panel = StormPanel(player)
    if viewport_window is not None:
        player.legend = StormLegend(player, viewport_window, title)
    _log.info(f"storm: {len(player.times)} frames from {player.frame_time(0):%Y-%m-%d %H:%MZ}")
    return player
