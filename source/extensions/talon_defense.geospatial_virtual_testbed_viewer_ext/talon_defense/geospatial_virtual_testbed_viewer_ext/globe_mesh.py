"""Globe geometry and lat/lon placement, free of Kit imports so it can be tested alone.

Frame: Z-up ECEF axes on a sphere -- (0N, 0E) at +X, 90E at +Y, north pole at +Z.
Matches gen_earth_usda.py and the weather overlay's shells. Latitude is used directly
as the sphere's latitude, which is also how the equirectangular texture is laid out.
"""
import math

import numpy as np

EARTH_RADIUS_M = 6371000.0


def latlon_to_xyz(lat_deg, lon_deg, alt_m=0.0, radius=EARTH_RADIUS_M):
    """Earth-fixed position in meters of a latitude, longitude and altitude."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    r = radius + alt_m
    return (
        r * math.cos(lat) * math.cos(lon),
        r * math.cos(lat) * math.sin(lon),
        r * math.sin(lat),
    )


def build_globe(lon_segments, lat_segments, radius=EARTH_RADIUS_M):
    """Triangulated lat/lon sphere: (points, normals, uvs, face_counts, face_indices).

    The antimeridian column is duplicated (u=0 and u=1) so UVs can be per-vertex.
    """
    lat = np.radians(np.linspace(90.0, -90.0, lat_segments + 1))
    lon = np.radians(np.linspace(-180.0, 180.0, lon_segments + 1))
    lat, lon = np.meshgrid(lat, lon, indexing="ij")

    normals = np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    ).reshape(-1, 3)
    uvs = np.stack([lon / (2 * np.pi) + 0.5, lat / np.pi + 0.5], axis=-1).reshape(-1, 2)

    columns = lon_segments + 1
    row, col = np.meshgrid(np.arange(lat_segments), np.arange(lon_segments), indexing="ij")
    nw = row * columns + col
    ne, sw, se = nw + 1, nw + columns, nw + columns + 1
    upper = np.stack([nw, sw, ne], axis=-1)[1:]    # zero-area in the north pole row
    lower = np.stack([ne, sw, se], axis=-1)[:-1]   # zero-area in the south pole row
    indices = np.concatenate([upper.reshape(-1, 3), lower.reshape(-1, 3)])

    return (
        (normals * radius).astype(np.float32),
        normals.astype(np.float32),
        uvs.astype(np.float32),
        np.full(len(indices), 3, dtype=np.int32),
        indices.reshape(-1).astype(np.int32),
    )
