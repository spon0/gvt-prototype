"""Offline checks of the globe geometry. No Kit needed: python tests/test_globe_mesh.py"""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "globe_mesh", Path(__file__).resolve().parent.parent / "globe_mesh.py")
globe_mesh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(globe_mesh)


class TestGlobeMesh(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points, cls.normals, cls.uvs, cls.counts, indices = globe_mesh.build_globe(720, 360)
        cls.triangles = indices.reshape(-1, 3)

    def test_axes(self):
        r = globe_mesh.EARTH_RADIUS_M
        for latlon, expected in (((0, 0), (r, 0, 0)), ((0, 90), (0, r, 0)), ((90, 0), (0, 0, r))):
            np.testing.assert_allclose(globe_mesh.latlon_to_xyz(*latlon), expected, atol=1e-3)

    def test_texture_matches_position(self):
        """Every vertex sits at the lat/lon its texture coordinate shows."""
        for i in range(0, len(self.points), 997):
            u, v = self.uvs[i].astype(float)
            expected = globe_mesh.latlon_to_xyz((v - 0.5) * 180, (u - 0.5) * 360)
            np.testing.assert_allclose(self.points[i], expected, atol=5.0)

    def test_surface_error_is_small(self):
        """Facets stay within 150 m of the sphere (the 64x32 placeholder is off by 15 km)."""
        corners = self.points.astype(float)[self.triangles]
        lowest = [np.linalg.norm(corners.mean(axis=1), axis=1).min()]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            lowest.append(np.linalg.norm((corners[:, a] + corners[:, b]) / 2, axis=1).min())
        self.assertLess(globe_mesh.EARTH_RADIUS_M - min(lowest), 150.0)

    def test_closed_and_outward(self):
        corners = self.points.astype(float)[self.triangles]
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        self.assertGreater(np.einsum("ij,ij->i", cross, corners.mean(axis=1)).min(), 0.0)
        area = np.linalg.norm(cross, axis=1).sum() / 2
        self.assertAlmostEqual(area / (4 * np.pi * globe_mesh.EARTH_RADIUS_M ** 2), 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
