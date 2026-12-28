"""Reference markers at known cities, for checking that the globe is georeferenced."""
from pxr import Gf, Sdf, UsdGeom, Vt

from .constants import EARTH_DISPLAY_SCALE
from .globe_mesh import latlon_to_xyz

MARKERS_PATH = Sdf.Path("/World/GeoMarkers")
MARKER_RADIUS_M = 5000.0
MARKER_COLOR = Gf.Vec3f(1.0, 0.05, 0.6)

CITIES = {  # degrees north, degrees east
    "Miami": (25.7617, -80.1918),
    "Tampa": (27.9506, -82.4572),
    "KeyWest": (24.5551, -81.7800),
}


def create_markers(stage):
    UsdGeom.Scope.Define(stage, MARKERS_PATH)
    for name, (lat, lon) in CITIES.items():
        marker = UsdGeom.Sphere.Define(stage, MARKERS_PATH.AppendChild(name))
        radius = MARKER_RADIUS_M * EARTH_DISPLAY_SCALE
        marker.CreateRadiusAttr(radius)
        marker.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-radius), Gf.Vec3f(radius)]))
        marker.CreateDisplayColorAttr(Vt.Vec3fArray([MARKER_COLOR]))
        marker.ClearXformOpOrder()
        marker.AddTranslateOp().Set(Gf.Vec3d(*latlon_to_xyz(lat, lon)) * EARTH_DISPLAY_SCALE)
