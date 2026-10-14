"""Wind arrows as BasisCurves: direction from u/v, colour and length from speed.

One dart per sampled grid point: three points (tail, shoulder, tip) with widths
tapering to zero, laid flat in the local tangent plane just above the globe.
Colour rides on the same ``primvars:dataColor`` / ``dataOpacity`` the shells use,
so the arrows share the DataShell.mdl material (per-point interpolation - the
pattern NVIDIA's kit-cae sample uses for streamline colours).

Sampling thins towards the poles so the arrows stay roughly evenly spaced on the
sphere instead of bunching up at high latitudes.
"""
from __future__ import annotations

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from . import _log
from .grib_io import GribGrid
from .mesh import unit_vectors
from .style import Style
from .usd_sphere import COLOR_PRIMVAR, OPACITY_PRIMVAR, _vt_float, _vt_vec3f, define_data_material

POINTS_PER_ARROW = 3
SHOULDER = 0.45  # where the head starts, along the arrow (0 = tail, 1 = tip)


def sample_indices(grid: GribGrid, step_deg: float = 5.0) -> np.ndarray:
    """Indices of grid points on a roughly equal-area lat/lon sample."""
    rows, cols = grid.shape
    lats = grid.lats[:, 0]
    lons = grid.lons[0, :]
    if lats.size < 2 or lons.size < 2:
        return np.arange(rows * cols)
    row_step = max(1, int(round(step_deg / max(abs(float(lats[1] - lats[0])), 1e-6))))
    keep = []
    for r in range(0, rows, row_step):
        # thin longitudes by 1/cos(lat) so spacing on the ground stays even
        scale = 1.0 / max(np.cos(np.radians(float(grid.lats[r, 0]))), 0.08)
        col_step = max(1, int(round(step_deg * scale / max(abs(float(lons[1] - lons[0])), 1e-6))))
        cols_kept = np.arange(0, cols, col_step)
        keep.append(r * cols + cols_kept)
    return np.concatenate(keep) if keep else np.arange(rows * cols)


def tangent_frame(lats: np.ndarray, lons: np.ndarray, up_axis: str = "Z") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Radial, east and north unit vectors at each point, in stage axes."""
    radial = unit_vectors(lats, lons, up_axis)
    lat = np.radians(np.asarray(lats, dtype=np.float64)).reshape(-1)
    lon = np.radians(np.asarray(lons, dtype=np.float64)).reshape(-1)
    east_ecef = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=-1)
    north_ecef = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=-1)
    if up_axis.upper() == "Z":
        return radial, east_ecef, north_ecef
    swap = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # ECEF -> Y-up
    return radial, east_ecef @ swap.T, north_ecef @ swap.T


class WindArrows:
    """The BasisCurves prim and its per-frame update.

    Args:
        step_deg: spacing of the arrow sample (5 deg is ~2,000 arrows on a globe).
        length: arrow length in stage units at ``speed_ref``; shorter below it.
        speed_ref: speed (m/s) that draws a full-length arrow; faster is clamped.
        width: arrow width in stage units at the shoulder.
    """

    def __init__(self, stage: Usd.Stage, path: str | Sdf.Path, grid: GribGrid, *,
                 radius: float = 64.5, step_deg: float = 5.0, length: float = 1.2,
                 speed_ref: float = 40.0, min_length_fraction: float = 0.2, width: float = 0.18,
                 unlit: bool = True, emissive_intensity: float = 1000.0,
                 ambient: float = 50.0, material: str = "mdl",
                 layer: Sdf.Layer | None = None):
        self.stage = stage
        self.path = Sdf.Path(str(path))
        self.curves_path = self.path.AppendChild("Arrows")
        self.material_path = self.path.AppendChild("Looks").AppendChild("DataShell")
        self.layer = layer or stage.GetSessionLayer()
        self.grid = grid
        self.radius = float(radius)
        self.length = float(length)
        self.speed_ref = float(speed_ref)
        self.min_length_fraction = float(min_length_fraction)
        self.width = float(width)
        self.unlit = unlit
        self.emissive_intensity = float(emissive_intensity)
        self.ambient = float(ambient)
        self.material = material
        self.indices = sample_indices(grid, step_deg)
        self.n_arrows = len(self.indices)

        flat_lats = grid.lats.reshape(-1)[self.indices]
        flat_lons = grid.lons.reshape(-1)[self.indices]
        radial, east, north = tangent_frame(flat_lats, flat_lons, str(UsdGeom.GetStageUpAxis(stage)))
        self._centre = radial * self.radius
        self._east = east
        self._north = north
        self._build()

    # ---------------------------------------------------------------- authoring
    def _build(self) -> None:
        n = self.n_arrows
        with Usd.EditContext(self.stage, self.layer):
            if self.layer.GetPrimAtPath(self.path):
                self.stage.RemovePrim(self.path)
            UsdGeom.Xform.Define(self.stage, self.path)
            curves = UsdGeom.BasisCurves.Define(self.stage, self.curves_path)
            curves.CreateTypeAttr(UsdGeom.Tokens.linear)
            curves.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
            curves.CreateCurveVertexCountsAttr(
                Vt.IntArray.FromNumpy(np.full(n, POINTS_PER_ARROW, dtype=np.int32)))
            curves.CreatePointsAttr(_vt_vec3f(np.tile(self._centre, (1, POINTS_PER_ARROW)).reshape(-1, 3)))
            widths = np.tile(np.array([self.width * 0.35, self.width, 0.0], dtype=np.float32), n)
            curves.CreateWidthsAttr(_vt_float(widths))
            curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
            curves.CreateExtentAttr(_vt_vec3f(np.array(
                [[-self.radius - self.length] * 3, [self.radius + self.length] * 3], dtype=np.float32)))

            primvars = UsdGeom.PrimvarsAPI(curves.GetPrim())
            primvars.CreatePrimvar(COLOR_PRIMVAR, Sdf.ValueTypeNames.Color3fArray,
                                   UsdGeom.Tokens.vertex).Set(
                _vt_vec3f(np.full((n * POINTS_PER_ARROW, 3), 0.5, dtype=np.float32)))
            primvars.CreatePrimvar(OPACITY_PRIMVAR, Sdf.ValueTypeNames.FloatArray,
                                   UsdGeom.Tokens.vertex).Set(
                _vt_float(np.zeros(n * POINTS_PER_ARROW, dtype=np.float32)))
            primvars.CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool,
                                   UsdGeom.Tokens.constant).Set(True)

            material = define_data_material(self.stage, self.material_path, unlit=self.unlit,
                                            emissive_intensity=self.emissive_intensity,
                                            ambient=self.ambient, kind=self.material)
            UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(material)
        self._points_spec = self.curves_path.AppendProperty("points")
        self._color_spec = self.curves_path.AppendProperty(f"primvars:{COLOR_PRIMVAR}")
        self._alpha_spec = self.curves_path.AppendProperty(f"primvars:{OPACITY_PRIMVAR}")
        _log.info(f"{self.path}: {n:,} wind arrows at radius {self.radius:g}")

    def is_valid(self) -> bool:
        return self.layer.GetAttributeAtPath(self._points_spec) is not None

    # ---------------------------------------------------------------- per frame
    def geometry(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """-> (points (3N,3), speed (N,)) for the sampled arrows."""
        us = np.asarray(u).reshape(-1)[self.indices].astype(np.float64)
        vs = np.asarray(v).reshape(-1)[self.indices].astype(np.float64)
        speed = np.hypot(us, vs)
        safe = np.where(speed > 1e-6, speed, 1.0)
        direction = (self._east * (us / safe)[:, None] + self._north * (vs / safe)[:, None])
        scale = np.clip(speed / self.speed_ref, self.min_length_fraction, 1.0) * self.length
        scale = np.where(np.isfinite(scale), scale, 0.0)[:, None]
        tail = self._centre - direction * scale * 0.5
        tip = self._centre + direction * scale * 0.5
        shoulder = tail + (tip - tail) * SHOULDER
        points = np.empty((self.n_arrows * POINTS_PER_ARROW, 3), dtype=np.float32)
        points[0::3], points[1::3], points[2::3] = tail, shoulder, tip
        return points, speed

    def update(self, u: np.ndarray, v: np.ndarray, style: Style) -> None:
        """Point the arrows along (u, v) and colour them by speed."""
        points, speed = self.geometry(u, v)
        rgb, alpha = style.colorize(speed.astype(np.float32))
        points_spec = self.layer.GetAttributeAtPath(self._points_spec)
        color_spec = self.layer.GetAttributeAtPath(self._color_spec)
        alpha_spec = self.layer.GetAttributeAtPath(self._alpha_spec)
        if points_spec is None or color_spec is None or alpha_spec is None:
            raise RuntimeError(f"{self.curves_path} no longer exists in {self.layer.identifier}")
        with Sdf.ChangeBlock():
            points_spec.default = _vt_vec3f(points)
            color_spec.default = _vt_vec3f(np.repeat(rgb, POINTS_PER_ARROW, axis=0))
            alpha_spec.default = _vt_float(np.repeat(alpha, POINTS_PER_ARROW))

    # ---------------------------------------------------------------- misc
    def set_visible(self, visible: bool) -> None:
        with Usd.EditContext(self.stage, self.layer):
            img = UsdGeom.Imageable(self.stage.GetPrimAtPath(self.path))
            img.MakeVisible() if visible else img.MakeInvisible()

    def _shader_input(self, name: str) -> UsdShade.Input | None:
        shader = UsdShade.Shader(self.stage.GetPrimAtPath(self.material_path.AppendChild("Surface")))
        return shader.GetInput(name) if self.material == "mdl" and shader else None

    def set_opacity_scale(self, value: float) -> None:
        with Usd.EditContext(self.stage, self.layer):
            inp = self._shader_input("opacity_scale")
            if inp:
                inp.Set(float(value))

    def set_ambient(self, value: float) -> None:
        """Night-side brightness (light-intensity scale, material="mdl")."""
        self.ambient = max(0.0, float(value))
        with Usd.EditContext(self.stage, self.layer):
            inp = self._shader_input("ambient")
            if inp:
                inp.Set(self.ambient)

    def set_emissive_intensity(self, value: float) -> None:
        self.emissive_intensity = float(value)
        with Usd.EditContext(self.stage, self.layer):
            inp = self._shader_input("emissive_intensity")
            if inp:
                inp.Set(self.emissive_intensity)

    def remove(self) -> None:
        with Usd.EditContext(self.stage, self.layer):
            if self.layer.GetPrimAtPath(self.path):
                self.stage.RemovePrim(self.path)
