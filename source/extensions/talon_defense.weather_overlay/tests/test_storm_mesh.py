"""Offline tests for the echo top surface.

    pip install numpy pytest
    pytest -q tests/test_storm_mesh.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from talon_defense.weather_overlay.storm_mesh import build_storm_mesh, dim_below, end_time, frame_at  # noqa: E402

R = 63.71  # stage units, as in the viewer
LAT = np.array([28.0, 27.99, 27.98, 27.97])
LON = np.array([-82.0, -81.99, -81.98, -81.97, -81.96])


def grid(value=30000.0):
    return np.full((4, 5), value, np.float32)


def geographic(points):
    """Stage points -> (lat, lon, altitude in feet), written out independently of the builder."""
    p = points.astype(np.float64)
    r = np.linalg.norm(p, axis=1)
    return (np.degrees(np.arcsin(p[:, 2] / r)), np.degrees(np.arctan2(p[:, 1], p[:, 0])),
            (r / R - 1.0) * 6371000.0 / 0.3048)


@pytest.mark.parametrize("exaggeration", [1.0, 10.0])
def test_points_land_on_their_cells(exaggeration):
    top = grid() + np.arange(20, dtype=np.float32).reshape(4, 5) * 1000
    m = build_storm_mesh(LAT, LON, top, R, exaggeration)
    lat, lon, alt = geographic(m.points)
    assert np.allclose(lat, LAT[m.cells // 5], atol=1e-5)
    assert np.allclose(lon, LON[m.cells % 5], atol=1e-5)
    assert np.allclose(alt, top.reshape(-1)[m.cells] * exaggeration, atol=5)
    assert np.array_equal(m.top_ft, top.reshape(-1)[m.cells])  # color keeps the true height


def test_gaps_stay_open():
    top = grid()
    top[1, 2] = np.nan
    m = build_storm_mesh(LAT, LON, top, R)
    assert len(m.face_counts) == 12 - 4  # the four faces around the gap are gone
    assert 1 * 5 + 2 not in m.cells and np.isfinite(m.points).all()


def test_isolated_cells_are_counted():
    top = np.full((4, 5), np.nan, np.float32)
    top[:2, :2] = 20000
    top[3, 4] = 50000
    m = build_storm_mesh(LAT, LON, top, R)
    assert len(m.points) == 4 and len(m.face_counts) == 1 and m.dropped == 1


def test_faces_and_normals_point_up():
    rng = np.random.default_rng(0)
    m = build_storm_mesh(LAT, LON, rng.uniform(1e4, 5e4, (4, 5)).astype(np.float32), R, 10)
    p = m.points.astype(np.float64)[m.face_indices.reshape(-1, 4)]
    n = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    assert (np.einsum("ij,ij->i", n, p[:, 0]) > 0).all()
    assert (np.einsum("ij,ij->i", m.normals, m.points) > 0).all()


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="north to south"):
        build_storm_mesh(LAT[::-1], LON, grid(), R)
    with pytest.raises(ValueError, match="no echo"):
        build_storm_mesh(LAT, LON, grid(np.nan), R)


def test_frame_follows_uneven_times():
    times = np.array([1000, 1113, 1240, 1360])  # like MRMS, not exactly 2 minutes apart
    assert frame_at(times, 999) is None
    assert [frame_at(times, t) for t in (1000, 1112.9, 1113, 1300, 1360, 1479)] == [0, 0, 1, 2, 3, 3]
    assert frame_at(times, end_time(times)) is None


def test_dim_below_grays_only_lower_tops():
    rgb = np.array([[0.1, 0.5, 0.3], [0.9, 0.8, 0.1], [0.2, 0.2, 0.6]], np.float32)
    out = dim_below(rgb, np.array([34999, 35000, 50000], np.float32), 35000)
    assert np.array_equal(out[1:], rgb[1:])
    assert out[0, 0] == out[0, 1] == out[0, 2] < rgb[0].max()
