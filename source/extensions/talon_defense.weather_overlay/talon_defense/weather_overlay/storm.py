"""One frame of echo tops, from tools/convert_mrms_echotop.py, as a 3D surface on the globe."""
from __future__ import annotations

import datetime as dt

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

from . import _log
from .storm_mesh import build_storm_mesh
from .style import Style
from .usd_sphere import COLOR_PRIMVAR, OPACITY_PRIMVAR, define_data_material

STORM_PATH = Sdf.Path("/World/Storm")
COLOR_RANGE_FT = (0.0, 60000.0)  # fixed, so a color means the same height in every frame

# Mostly glowing, slightly lit: enough sun to shade the relief, little enough that the
# rendered colors still match the color scale. Tuned against the viewer's exposure.
LIT_SHARE = 0.1
GLOW = 2000.0


def show_storm_frame(stage: Usd.Stage, npz_path: str, frame: int, *, earth_radius: float,
                     exaggeration: float = 3.0) -> tuple[dt.datetime, float, float]:
    """Draw one frame at STORM_PATH, colored by true height in feet.

    ``earth_radius`` is in stage units. Returns the frame's UTC time and the latitude
    and longitude of the middle of the grid. Lives in the session layer, like the
    weather shells, so it is never saved into the user's stage.
    """
    with np.load(npz_path) as data:
        lat, lon, times = data["lat"], data["lon"], data["time"]
        if not 0 <= frame < len(times):
            raise ValueError(f"frame {frame} is outside 0-{len(times) - 1}")
        top_ft = data["top_ft"][frame]
    storm = build_storm_mesh(lat, lon, top_ft, earth_radius, exaggeration)
    rgb, alpha = Style(cmap="viridis", vmin=COLOR_RANGE_FT[0], vmax=COLOR_RANGE_FT[1],
                       opacity=1.0).colorize(storm.top_ft)

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        mesh = UsdGeom.Mesh.Define(stage, STORM_PATH.AppendChild("EchoTop"))
        with Sdf.ChangeBlock():
            points = Vt.Vec3fArray.FromNumpy(storm.points)
            mesh.CreatePointsAttr(points)
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(storm.normals))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(storm.face_counts))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(storm.face_indices))
            mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateDoubleSidedAttr(True)
        primvars = UsdGeom.PrimvarsAPI(mesh.GetPrim())
        primvars.CreatePrimvar(COLOR_PRIMVAR, Sdf.ValueTypeNames.Color3fArray,
                               UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(rgb * np.float32(LIT_SHARE)))
        primvars.CreatePrimvar(OPACITY_PRIMVAR, Sdf.ValueTypeNames.FloatArray,
                               UsdGeom.Tokens.vertex).Set(Vt.FloatArray.FromNumpy(alpha))
        primvars.CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool,
                               UsdGeom.Tokens.constant).Set(True)  # they would hide the storm itself
        material = define_data_material(stage, STORM_PATH.AppendPath("Looks/EchoTop"),
                                        unlit=False, ambient=GLOW / LIT_SHARE)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    when = dt.datetime.fromtimestamp(int(times[frame]), dt.timezone.utc)
    _log.info(f"storm frame {frame} ({when:%Y-%m-%d %H:%M:%SZ}): {len(storm.points)} points, "
              f"{storm.dropped} isolated echo cells not drawn, {exaggeration:g}x vertical scale")
    return when, float(lat.mean()), float(lon.mean())
