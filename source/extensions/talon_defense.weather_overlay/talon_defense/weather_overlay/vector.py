"""Wind (u/v) as a paired sequence, plus the scalars derived from it.

    uv = VectorSequence("C:/data/gfs/*.wind10m.*.grib2",
                        {"shortName": "10u"}, {"shortName": "10v"})
    speed = uv.component("speed")        # a normal sequence -> feed it to a shell layer
    u, v = uv.get(0)                     # earth-relative components, mesh vertex order

GRIB keeps u and v in separate messages, so they are matched by valid time here.
Components can be *grid relative* (HRRR, NAM and other projected grids say so
through ``uvRelativeToGrid``); those are rotated to earth relative (u east,
v north) on decode, otherwise every arrow is skewed by the grid convergence.
"""
from __future__ import annotations

import datetime as _dt
import math
from typing import Any, Iterable, Mapping

import numpy as np

from . import _log
from .grib_io import ECCODES_LOCK, GribGrid, _get, eccodes
from .sequence import GribSequence

COMPONENTS = ("speed", "u", "v", "direction")


def cone_constant(gid: Any, grid_type: str) -> float:
    """Rotation factor between grid north and true north for a projected grid."""
    if grid_type.startswith("lambert"):
        lat1 = float(_get(gid, "Latin1InDegrees", 0.0) or 0.0)
        lat2 = float(_get(gid, "Latin2InDegrees", lat1) or lat1)
        if abs(lat1 - lat2) < 1e-6:
            return math.sin(math.radians(lat1))
        a, b = math.radians(lat1), math.radians(lat2)
        return (math.log(math.cos(a) / math.cos(b))
                / math.log(math.tan(math.pi / 4 + b / 2) / math.tan(math.pi / 4 + a / 2)))
    if grid_type.startswith("polar_stereographic"):
        return -1.0 if int(_get(gid, "projectionCentreFlag", 0) or 0) & 128 else 1.0
    return 0.0  # regular_ll, mercator, gaussian: grid north is true north


class _Rotation:
    """u/v rotation from grid-relative to earth-relative."""

    def __init__(self, cone: float, lov: float):
        self.cone = float(cone)
        self.lov = float(lov)
        self._cos: np.ndarray | None = None
        self._sin: np.ndarray | None = None

    def prepare(self, lons: np.ndarray) -> None:
        delta = np.radians((np.asarray(lons, dtype=np.float64) - self.lov + 180.0) % 360.0 - 180.0)
        angle = self.cone * delta
        self._cos, self._sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)

    def apply(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._cos is None:
            return u, v
        return self._cos * u + self._sin * v, -self._sin * u + self._cos * v


class VectorSequence:
    """Two GRIB sequences (u and v) matched frame by frame on valid time."""

    def __init__(self, paths: str | Iterable[str], select_u: Mapping[str, Any] | None = None,
                 select_v: Mapping[str, Any] | None = None, *, paths_v: str | Iterable[str] | None = None,
                 stride: int | None = None, max_points: int | None = 400_000,
                 cache_frames: int = 16, rotate_to_earth: bool = True):
        select_u = dict(select_u or {"shortName": "10u"})
        select_v = dict(select_v or {"shortName": "10v"})
        self.u = GribSequence(paths, select_u, stride=stride, max_points=max_points,
                              cache_frames=cache_frames)
        self.v = GribSequence(paths_v if paths_v is not None else paths, select_v,
                              stride=self.u.grid.stride, max_points=None, cache_frames=cache_frames)
        if self.v.grid.key != self.u.grid.key:
            raise ValueError(f"u and v are on different grids ({self.u.grid.key} vs {self.v.grid.key})")

        common = [t for t in self.u.times if t in set(self.v.times)]
        if not common:
            raise LookupError("u and v have no valid times in common")
        if len(common) < max(len(self.u.times), len(self.v.times)):
            _log.warn(f"wind: using the {len(common)} time(s) present in both u and v "
                      f"(u has {len(self.u.times)}, v has {len(self.v.times)})")
        self._iu = [self.u.times.index(t) for t in common]
        self._iv = [self.v.times.index(t) for t in common]
        self.times: list[_dt.datetime] = common
        self.hours = np.array([(t - common[0]).total_seconds() / 3600.0 for t in common])
        self.grid: GribGrid = self.u.grid
        self.meta = dict(self.u.meta)
        self.meta["units"] = self.meta.get("units", "m s**-1")

        self._users = 0  # layers sharing this decode; close() really closes at zero
        self._rotation = self._read_rotation() if rotate_to_earth else None
        if self._rotation is not None:
            self._rotation.prepare(self.grid.lons.reshape(-1))
            _log.info(f"wind: components are grid-relative on a {self.grid.grid_type} grid; "
                      f"rotating to earth-relative (cone {self._rotation.cone:.4f}, "
                      f"LoV {self._rotation.lov:g})")

    def _read_rotation(self) -> _Rotation | None:
        message = self.u.messages[0]
        with ECCODES_LOCK:
            gid = eccodes.codes_new_from_message(message.read_bytes())
            try:
                if not int(_get(gid, "uvRelativeToGrid", 0) or 0):
                    return None
                cone = cone_constant(gid, self.grid.grid_type)
                lov = float(_get(gid, "LoVInDegrees", 0.0) or 0.0)
            finally:
                eccodes.codes_release(gid)
        return _Rotation(cone, lov) if abs(cone) > 1e-9 else None

    def __len__(self) -> int:
        return len(self.times)

    # ---------------------------------------------------------------- frames
    def get(self, i: int) -> tuple[np.ndarray, np.ndarray] | None:
        """(u, v) for frame i, earth-relative; None while either half is decoding."""
        u = self.u.get(self._iu[i])
        v = self.v.get(self._iv[i])
        if u is None or v is None:
            return None
        return self._rotation.apply(u, v) if self._rotation else (u, v)

    def load(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        u, v = self.u.load(self._iu[i]), self.v.load(self._iv[i])
        return self._rotation.apply(u, v) if self._rotation else (u, v)

    def prefetch(self, indices: Iterable[int]) -> None:
        for i in indices:
            if 0 <= i < len(self):
                self.u.get(self._iu[i])
                self.v.get(self._iv[i])

    def retain(self) -> "VectorSequence":
        """Register another user (speed shell and arrows share one decode)."""
        self._users += 1
        return self

    def close(self) -> None:
        self._users -= 1
        if self._users <= 0:
            self.u.close()
            self.v.close()

    def component(self, name: str = "speed") -> "VectorComponent":
        """A plain scalar sequence: "speed", "u", "v" or "direction" (degrees from north)."""
        if name not in COMPONENTS:
            raise ValueError(f"component must be one of {COMPONENTS}, not {name!r}")
        return VectorComponent(self, name)


class VectorComponent:
    """Scalar view of a VectorSequence - quacks like GribSequence for layers/players.

    Note: a layer built on this blends the *scalar* between GRIB steps, while wind
    arrows blend u and v and take the magnitude after. Mid-step the two differ a
    little (speed of the mean vector <= mean of the speeds); at GFS step lengths
    the gap is small, and both land exactly on the data at each step.
    """

    def __init__(self, vector: VectorSequence, name: str = "speed"):
        self.vector = vector
        self.name = name
        self.grid = vector.grid
        self.times = vector.times
        self.hours = vector.hours
        self.meta = dict(vector.meta)
        if name == "direction":
            self.meta["units"] = "deg"
        self.meta["shortName"] = f"{vector.meta.get('shortName', 'wind')}:{name}"

    def __len__(self) -> int:
        return len(self.vector)

    @staticmethod
    def _combine(name: str, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        if name == "u":
            return u
        if name == "v":
            return v
        if name == "speed":
            return np.hypot(u, v)
        return (np.degrees(np.arctan2(-u, -v)) % 360.0).astype(np.float32)  # meteorological

    def get(self, i: int) -> np.ndarray | None:
        uv = self.vector.get(i)
        return None if uv is None else self._combine(self.name, *uv)

    def load(self, i: int) -> np.ndarray:
        return self._combine(self.name, *self.vector.load(i))

    def prefetch(self, indices: Iterable[int]) -> None:
        self.vector.prefetch(indices)

    def close(self) -> None:
        self.vector.close()
