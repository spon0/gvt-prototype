"""Echo top grid -> height surface over the globe. numpy only, no Kit or USD imports."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mesh import unit_vectors

EARTH_RADIUS_M = 6371000.0
METERS_PER_FOOT = 0.3048


@dataclass
class StormMesh:
    points: np.ndarray  # (N, 3) float32, stage units
    normals: np.ndarray  # (N, 3) float32, outward
    face_counts: np.ndarray  # (F,) int32, all 4
    face_indices: np.ndarray  # (4F,) int32
    top_ft: np.ndarray  # (N,) float32, true (not exaggerated) echo top of each point
    cells: np.ndarray  # (N,) int64, index of each point in the flattened grid
    dropped: int  # echo cells left out because they touch no complete 2 x 2 block


def build_storm_mesh(lat: np.ndarray, lon: np.ndarray, top_ft: np.ndarray,
                     earth_radius: float, exaggeration: float = 1.0) -> StormMesh:
    """Surface through the echo tops of one frame, on Z-up ECEF axes.

    ``lat`` runs north to south and ``lon`` west to east; ``top_ft`` is (lat, lon)
    with NaN where there is no echo. ``earth_radius`` is in stage units.

    Each echo cell is one vertex. A face is drawn only where all four corners have an
    echo, so gaps stay open and nothing is drawn beneath the tops, where an echo top
    says nothing. That also leaves out specks thinner than two cells (see ``dropped``).
    """
    if not (np.all(np.diff(lat) < 0) and np.all(np.diff(lon) > 0)):
        raise ValueError("lat must run north to south and lon west to east")
    rows, cols = top_ft.shape
    echo = np.isfinite(top_ft)
    idx = np.arange(rows * cols).reshape(rows, cols)
    full = echo[:-1, :-1] & echo[1:, :-1] & echo[1:, 1:] & echo[:-1, 1:]
    # nw, sw, se, ne: counter-clockwise seen from above
    quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], axis=-1)[full]
    if not len(quads):
        raise ValueError("this frame has no echo area to draw")

    cells, faces = np.unique(quads, return_inverse=True)
    faces = faces.reshape(-1, 4)
    ft = top_ft.reshape(-1)[cells]
    up = unit_vectors(np.asarray(lat)[cells // cols], np.asarray(lon)[cells % cols], "Z")
    height = ft.astype(np.float64) * METERS_PER_FOOT * exaggeration
    points = up * (earth_radius * (1.0 + height / EARTH_RADIUS_M))[:, None]

    # Area-weighted vertex normals, from the two diagonals of each face.
    p = points[faces]
    face_normals = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    normals = np.stack([np.bincount(faces.reshape(-1), np.repeat(face_normals[:, k], 4), len(cells))
                        for k in range(3)], axis=-1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    return StormMesh(points=points.astype(np.float32), normals=normals.astype(np.float32),
                     face_counts=np.full(len(faces), 4, np.int32),
                     face_indices=faces.astype(np.int32).reshape(-1),
                     top_ft=ft, cells=cells, dropped=int(echo.sum()) - len(cells))
