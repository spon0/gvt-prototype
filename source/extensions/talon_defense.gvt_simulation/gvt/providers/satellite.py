"""Satellite entities: a TLE, propagated onto the globe and moving with the master clock.

    entities:
      - name: ISS
        kind: satellite
        tle:
          - "1 25544U 98067A   26289.54791667  .00016717  00000+0  10270-3 0  9000"
          - "2 25544  51.6400 208.9163 0007000  69.9862 290.1441 15.49309239 10000"
        trail_minutes: 90
        color: [0.3, 1.0, 0.5]

      - { name: GPS-III, kind: satellite, tle_file: "C:/data/tle/gps.txt", tle_name: "GPS BIIIA-1" }

Positions are earth-fixed (ITRS), the same frame the sun uses, so the orbit draws as a
ground-relative track over a globe that doesn't itself rotate. The marker is a prim
under ``/World/Satellites/<name>``; the trail is a BasisCurve of the orbit either side
of now, rebuilt as simulation time moves.

Propagation is skyfield's SGP4 (already a dependency of the viewer extension). It is
isolated behind :class:`TLEPropagator`, so a different source of positions - a flight
dynamics product, a recorded ephemeris - plugs in without touching the drawing code.
"""
from __future__ import annotations

import datetime as _dt
import os
import zlib
from typing import Any, Callable, Iterable, Sequence

from .._log import info, warn
from ..model import Entity, EntityError
from ..registry import entity

UTC = _dt.timezone.utc

#: Where satellite prims go, unless ``settings.satellite.root`` says otherwise.
DEFAULT_ROOT = "/World/Satellites"

PARAMS = ("tle", "tle_file", "tle_name", "marker_radius", "color", "trail_minutes",
          "trail_samples", "trail_width", "visible", "unlit")


#: Shared resource key: one skyfield timescale, and one Time per instant for the fleet.
FLEET_KEY = "satellite.fleet"


class _Fleet:
    """What every satellite in a scenario shares: the timescale, and the current instant.

    Most of the cost of a skyfield propagation is not SGP4 - it is the astronomical
    setup carried on the ``Time`` object (sidereal angles, nutation and the rest), which
    is identical for every satellite at the same instant. Building one ``Time`` per tick
    and handing it to all of them measures 3.6x faster than one each at 21 satellites,
    and the gap widens with the fleet, so this is the difference between a handful of
    satellites and a constellation.
    """

    def __init__(self) -> None:
        from skyfield.api import load
        from skyfield.framelib import itrs

        # Built-in leap seconds, so no network access and no data files to ship.
        self.timescale = load.timescale(builtin=True)
        self.itrs = itrs
        self._key: _dt.datetime | None = None
        self._time: Any = None
        self.members = 0

    def time(self, when: _dt.datetime) -> Any:
        """The Time for this instant, built once however many satellites ask for it."""
        if when != self._key:
            self._key, self._time = when, self.timescale.from_datetime(when)
        return self._time

    def times(self, whens: Sequence[_dt.datetime]) -> Any:
        """One Time array for a whole track - vectorised, not a loop."""
        return self.timescale.from_datetimes(list(whens))

    def close(self) -> None:
        self._key = self._time = None


@entity("satellite", "sat", doc="A TLE propagated onto the globe, following the master clock.")
def build_satellite(entity_: Entity, ctx: Any) -> Any:
    """Propagate one satellite and draw it."""
    unknown = entity_.unknown_params(*PARAMS)
    if unknown:
        warn(f"{entity_}: ignoring unknown param(s) {unknown}; this provider reads {sorted(PARAMS)}")

    lines = _read_tle(entity_)
    fleet = ctx.resource(FLEET_KEY, _Fleet)
    fleet.members += 1
    propagator = TLEPropagator(lines, name=entity_.name, fleet=fleet)
    marker = SatelliteMarker(
        ctx.stage,
        f"{ctx.setting('satellite.root', DEFAULT_ROOT)}/{_prim_name(entity_.name)}",
        units_per_km=ctx.units_per_km,
        marker_radius=entity_.get("marker_radius", ctx.setting("satellite.marker_radius", 0.35), cast=float),
        color=_color(entity_.get("color", ctx.setting("satellite.color", (0.25, 0.95, 0.55)))),
        trail_width=entity_.get("trail_width", ctx.setting("satellite.trail_width", 0.06), cast=float),
        unlit=bool(entity_.get("unlit", ctx.setting("satellite.unlit", True))),
    )
    follower = _SatelliteFollower(
        propagator, marker, ctx.clock,
        trail_minutes=entity_.get("trail_minutes", ctx.setting("satellite.trail_minutes", None)),
        trail_samples=entity_.get("trail_samples", ctx.setting("satellite.trail_samples", 64), cast=int),
    )
    marker.set_visible(bool(entity_.get("visible", True)))
    follower.start()
    info(f"satellite '{entity_.name}': {propagator.describe()}")
    return follower


GROUP_PARAMS = ("tle_file", "match", "exclude", "limit", "color", "color_by",
                "marker_radius", "trail_minutes", "trail_samples", "visible", "unlit")

#: Orbit class -> colour, when a group is coloured by orbit rather than one flat colour.
ORBIT_COLORS = {
    "leo": (0.35, 0.95, 0.70),     # under ~150 min: imagers, sounders, the ISS
    "meo": (1.00, 0.78, 0.25),     # navigation and the rest of the middle
    "geo": (0.45, 0.70, 1.00),     # ~1436 min and round: the geostationary belt
    "heo": (0.95, 0.45, 0.85),     # eccentric, whatever its period
}


def classify_orbit(period_minutes: float, eccentricity: float) -> str:
    """Which band an orbit belongs to, for colouring a mixed group readably."""
    if eccentricity > 0.1:
        return "heo"
    if period_minutes <= 0:
        return "meo"
    if period_minutes < 150.0:
        return "leo"
    return "geo" if period_minutes >= 1200.0 else "meo"


@entity("satellite_group", "constellation", "tle_group",
        doc="Every object in a TLE file (optionally filtered), as one entity.")
def build_satellite_group(entity_: Entity, ctx: Any) -> Any:
    """Load a whole TLE file: one entity, many satellites.

    A real catalogue file holds tens or hundreds of objects, and writing one entity per
    object is not a scenario anyone wants to maintain. Filters (`match`, `exclude`,
    `limit`) cut the file down, and the group gets one clock subscription and one USD
    change block for all of its members rather than one each.
    """
    unknown = entity_.unknown_params(*GROUP_PARAMS)
    if unknown:
        warn(f"{entity_}: ignoring unknown param(s) {unknown}; this provider reads {sorted(GROUP_PARAMS)}")

    path = entity_.get("tle_file", required=True)
    objects = read_tle_file(path, entity_=entity_)
    objects = _filter(objects, entity_)
    if not objects:
        raise EntityError(f"{entity_}: nothing left in {path} after match/exclude/limit")

    fleet = ctx.resource(FLEET_KEY, _Fleet)
    root = f"{ctx.setting('satellite.root', DEFAULT_ROOT)}/{_prim_name(entity_.name)}"
    flat_color = entity_.get("color")
    color_by = str(entity_.get("color_by", "none" if flat_color else "orbit")).lower()
    # Groups default to no trails: a hundred of them is a lot of propagation for a
    # picture that is mostly overlapping lines. Ask for one and every member gets it.
    trail_minutes = entity_.get("trail_minutes", ctx.setting("satellite.group_trail_minutes", 0.0))
    trail_samples = entity_.get("trail_samples", ctx.setting("satellite.trail_samples", 64), cast=int)
    marker_radius = entity_.get("marker_radius", ctx.setting("satellite.marker_radius", 0.35), cast=float)
    unlit = bool(entity_.get("unlit", ctx.setting("satellite.unlit", True)))

    followers: list[_SatelliteFollower] = []
    skipped: list[str] = []
    used: set[str] = set()
    for name, line1, line2 in objects:
        try:
            propagator = TLEPropagator([line1, line2], name=name, fleet=fleet)
            propagator.position_km(ctx.clock.now() or _dt.datetime.now(UTC))   # validates
        except EntityError as exc:
            skipped.append(f"{name} ({exc})")
            continue
        colour = (_color(flat_color) if flat_color else
                  ORBIT_COLORS[classify_orbit(propagator.period_minutes, _eccentricity(line2))]
                  if color_by == "orbit" else ORBIT_COLORS["leo"])
        marker = SatelliteMarker(ctx.stage, f"{root}/{_unique(_prim_name(name), used)}",
                                 units_per_km=ctx.units_per_km, marker_radius=marker_radius,
                                 color=colour, unlit=unlit,
                                 trail_width=entity_.get("trail_width", 0.06, cast=float))
        followers.append(_SatelliteFollower(propagator, marker, ctx.clock,
                                            trail_minutes=trail_minutes,
                                            trail_samples=trail_samples))
    if not followers:
        raise EntityError(f"{entity_}: none of the {len(objects)} element sets in {path} "
                          f"could be propagated; first: {skipped[0] if skipped else '?'}")
    for line in skipped:
        warn(f"{entity_}: skipped {line}")

    group = _SatelliteGroup(entity_.name, ctx.stage, root, followers, ctx.clock)
    group.set_visible(bool(entity_.get("visible", True)))
    group.start()
    bands = {}
    for follower in followers:
        band = classify_orbit(follower.propagator.period_minutes,
                              _eccentricity(follower.propagator.lines[1]))
        bands[band] = bands.get(band, 0) + 1
    info(f"satellite group '{entity_.name}': {len(followers)} from {os.path.basename(str(path))}"
         f" ({', '.join(f'{n} {b}' for b, n in sorted(bands.items()))})"
         + (f", {len(skipped)} skipped" if skipped else ""))
    return group


class _SatelliteGroup:
    """Many satellites, one subscription, one change block per tick. The entity handle."""

    def __init__(self, name: str, stage: Any, root: str, followers: list, clock: Any):
        from pxr import Sdf, Usd

        self._usd = (Sdf, Usd)
        self.name = name
        self.stage = stage
        self.root = Sdf.Path(str(root))
        self.followers = followers
        self.clock = clock
        self.layer = stage.GetSessionLayer()
        self._subscription: Any = None

    def start(self) -> None:
        self.update()
        if self.clock is None or not self.clock:
            warn(f"satellite group '{self.name}': no host clock, so it will not move")
            return
        self._subscription = self.clock.subscribe(self.update, name=f"gvt.satellites.{self.name}")
        if self._subscription is None:
            warn(f"satellite group '{self.name}': could not follow the clock; "
                 "its satellites are placed at the current time and will stay there")

    def update(self) -> None:
        """One instant, one change block, every member moved inside it."""
        Sdf, _Usd = self._usd
        when = self.clock.now() if self.clock else _dt.datetime.now(UTC)
        if when is None:
            return
        # Without this each marker's write notifies the stage separately, which at 70
        # satellites is 70 rounds of change processing per frame instead of one.
        with Sdf.ChangeBlock():
            for follower in self.followers:
                follower.update_at(when)

    def set_visible(self, visible: bool) -> None:
        _Sdf, Usd = self._usd
        from pxr import UsdGeom

        with Usd.EditContext(self.stage, self.layer):
            UsdGeom.Scope.Define(self.stage, self.root)
            image = UsdGeom.Imageable(self.stage.GetPrimAtPath(self.root))
            image.MakeVisible() if visible else image.MakeInvisible()

    @property
    def names(self) -> list[str]:
        return [f.propagator.name for f in self.followers]

    @property
    def summary(self) -> str:
        return f"{len(self.followers)} satellites"

    def __len__(self) -> int:
        return len(self.followers)

    def close(self) -> None:
        _Sdf, Usd = self._usd
        if self.clock is not None:
            self.clock.release(self._subscription)
        self._subscription = None
        with Usd.EditContext(self.stage, self.layer):
            if self.layer.GetPrimAtPath(self.root):
                self.stage.RemovePrim(self.root)
        self.followers = []

    def __str__(self) -> str:
        return f"satellite group '{self.name}' ({len(self.followers)} satellites)"


def read_tle_file(path: Any, *, entity_: Entity | None = None) -> list[tuple[str, str, str]]:
    """Every (name, line1, line2) in a TLE file, in file order.

    Handles the usual three-line-per-object layout and files with no name lines.
    """
    try:
        with open(str(path), "r", encoding="utf-8") as fh:
            lines = [line.rstrip() for line in fh if line.strip()]
    except OSError as exc:
        where = f"{entity_}: " if entity_ is not None else ""
        raise EntityError(f"{where}cannot read tle_file {path} ({exc})") from None
    objects: list[tuple[str, str, str]] = []
    for i, line in enumerate(lines):
        if line.startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            named = i > 0 and lines[i - 1][:2] not in ("1 ", "2 ")
            name = lines[i - 1].strip() if named else f"NORAD {line[2:7].strip()}"
            objects.append((name, line, lines[i + 1]))
    if not objects:
        where = f"{entity_}: " if entity_ is not None else ""
        raise EntityError(f"{where}no element sets found in {path}")
    return objects


def _filter(objects: list[tuple[str, str, str]], entity_: Entity) -> list[tuple[str, str, str]]:
    """Apply match / exclude / limit, in that order."""
    match = _as_list(entity_.get("match"))
    exclude = _as_list(entity_.get("exclude"))
    if match:
        wanted = [m.lower() for m in match]
        objects = [o for o in objects if any(w in o[0].lower() for w in wanted)]
    if exclude:
        unwanted = [x.lower() for x in exclude]
        objects = [o for o in objects if not any(x in o[0].lower() for x in unwanted)]
    limit = entity_.get("limit")
    if limit is not None:
        objects = objects[:max(0, int(limit))]
    return objects


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    return [str(value)] if isinstance(value, str) else [str(v) for v in value]


def _eccentricity(line2: str) -> float:
    """Eccentricity from line 2, columns 27-33, with the decimal point implied."""
    try:
        return float(f"0.{line2[26:33].strip()}")
    except ValueError:
        return 0.0


def _unique(name: str, used: set[str]) -> str:
    """Prim names have to be unique; catalogue files do repeat names."""
    candidate, n = name, 1
    while candidate in used:
        n += 1
        candidate = f"{name}_{n}"
    used.add(candidate)
    return candidate


# ---------------------------------------------------------------------- propagation
class TLEPropagator:
    """SGP4 propagation of one TLE into earth-fixed kilometres.

    The seam between "where is it" and "draw it": anything with ``.position_km(when)``
    can take its place (see :class:`_SatelliteFollower`).
    """

    def __init__(self, lines: Sequence[str], *, name: str = "satellite", fleet: Any = None):
        if len(lines) != 2:
            raise EntityError(f"{name}: a TLE is two lines, got {len(lines)}")
        self.lines = [str(line).rstrip() for line in lines]
        self.name = name
        self.fleet = fleet
        self._satellite: Any = None

    def _load(self) -> None:
        if self._satellite is not None:
            return
        if self.fleet is None:
            try:
                self.fleet = _Fleet()
            except ImportError as exc:  # noqa: BLE001
                raise EntityError(
                    f"{self.name}: skyfield is needed to propagate a TLE ({exc}). It ships with "
                    "the viewer extension; add it to this extension's [python.pipapi] "
                    "requirements if you run the scenario loader on its own.") from None
        try:
            from skyfield.api import EarthSatellite

            self._satellite = EarthSatellite(self.lines[0], self.lines[1], self.name,
                                             self.fleet.timescale)
        except Exception as exc:  # noqa: BLE001
            raise EntityError(f"{self.name}: TLE rejected by SGP4 ({type(exc).__name__}: {exc})") from None
        self._check(self._satellite)

    @staticmethod
    def _check(satellite: Any) -> None:
        """Catch a TLE that parsed but means nothing.

        SGP4 is permissive: lines with the columns shifted by a space parse happily and
        then propagate to NaN, which would put a satellite at the centre of the earth
        (or nowhere) with no error anywhere. One propagation at the element set's own
        epoch is enough to tell.
        """
        at = satellite.at(satellite.epoch)
        message = getattr(at, "message", None)
        if message:
            raise EntityError(f"{satellite.name}: SGP4 rejected the element set ({message}); "
                              "check the TLE's columns - a shifted space is enough to break it")
        radius = sum(float(v) ** 2 for v in at.position.km) ** 0.5
        if not 6400.0 < radius < 1.0e6:
            raise EntityError(
                f"{satellite.name}: the TLE propagates to a radius of {radius:,.0f} km at its own "
                "epoch, which is not an orbit; check the TLE's columns")

    def position_km(self, when: _dt.datetime) -> tuple[float, float, float]:
        """Earth-fixed (ITRS) position in km at ``when`` (UTC)."""
        self._load()
        when = when if when.tzinfo else when.replace(tzinfo=UTC)
        at = self._satellite.at(self.fleet.time(when))
        x, y, z = at.frame_xyz(self.fleet.itrs).km
        return float(x), float(y), float(z)

    def track_km(self, start: _dt.datetime, end: _dt.datetime,
                 samples: int) -> list[tuple[float, float, float]]:
        """``samples`` positions between two times - the orbit trail.

        One vectorised propagation for the whole track rather than a call per point;
        measured 2.7x faster at 120 points, and it is the same code path skyfield
        optimises for.
        """
        self._load()
        samples = max(2, int(samples))
        start = start if start.tzinfo else start.replace(tzinfo=UTC)
        step = (end - start).total_seconds() / (samples - 1)
        times = self.fleet.times([start + _dt.timedelta(seconds=step * i) for i in range(samples)])
        xyz = self._satellite.at(times).frame_xyz(self.fleet.itrs).km
        return [(float(xyz[0][i]), float(xyz[1][i]), float(xyz[2][i])) for i in range(samples)]

    @property
    def period_minutes(self) -> float:
        """Orbital period from the TLE's mean motion (revolutions per day, columns 53-63)."""
        try:
            revs_per_day = float(self.lines[1][52:63])
            return 1440.0 / revs_per_day if revs_per_day > 0 else 0.0
        except (ValueError, IndexError):
            return 0.0

    def describe(self) -> str:
        period = self.period_minutes
        norad = self.lines[1][2:7].strip() if len(self.lines[1]) > 7 else "?"
        return f"NORAD {norad}" + (f", period {period:.1f} min" if period else "")


# ---------------------------------------------------------------------- drawing
class SatelliteMarker:
    """The prims: a marker that moves, and a trail that doesn't.

    The trail has to live outside the moving transform, so the body and the trail are
    siblings under the satellite's scope:

        /World/Satellites/ISS            Scope
        /World/Satellites/ISS/Body       Xform (translated to the current position)
        /World/Satellites/ISS/Body/Marker  Sphere
        /World/Satellites/ISS/Trail      BasisCurves (earth-fixed points)

    Everything is authored into the session layer, like the weather shells: a live
    scenario never lands in the user's saved stage or in undo.
    """

    def __init__(self, stage: Any, path: str, *, units_per_km: float, marker_radius: float = 0.35,
                 color: tuple[float, float, float] = (0.25, 0.95, 0.55),
                 trail_width: float = 0.06, unlit: bool = True, layer: Any = None):
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        self._usd = (Sdf, Usd, UsdGeom, UsdShade)
        self.stage = stage
        self.path = Sdf.Path(str(path))
        self.body_path = self.path.AppendChild("Body")
        self.marker_path = self.body_path.AppendChild("Marker")
        self.trail_path = self.path.AppendChild("Trail")
        self.material_path = self.path.AppendChild("Looks").AppendChild("SatelliteMat")
        self.layer = layer or stage.GetSessionLayer()
        self.units_per_km = float(units_per_km)
        self.color = color
        self.trail_width = float(trail_width)
        self.unlit = bool(unlit)
        self._translate: Any = None
        self._build(marker_radius)

    def _build(self, marker_radius: float) -> None:
        Sdf, Usd, UsdGeom, UsdShade = self._usd
        with Usd.EditContext(self.stage, self.layer):
            if self.layer.GetPrimAtPath(self.path):
                self.stage.RemovePrim(self.path)
            UsdGeom.Scope.Define(self.stage, self.path)

            body = UsdGeom.Xform.Define(self.stage, self.body_path)
            self._translate = body.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
            self._translate.Set(_vec3d(0.0, 0.0, 0.0))

            marker = UsdGeom.Sphere.Define(self.stage, self.marker_path)
            marker.CreateRadiusAttr(float(marker_radius))
            # A sphere's default extent is unit-sized; without this the renderer culls
            # or frames it wrongly at any other radius.
            marker.CreateExtentAttr(_extent(marker_radius))
            marker.CreateDisplayColorAttr([_vec3f(*self.color)])

            trail = UsdGeom.BasisCurves.Define(self.stage, self.trail_path)
            trail.CreateTypeAttr(UsdGeom.Tokens.linear)
            trail.CreateCurveVertexCountsAttr([0])
            trail.CreatePointsAttr([])
            trail.CreateWidthsAttr([])
            trail.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
            trail.CreateDisplayColorAttr([_vec3f(*self.color)])
            UsdGeom.PrimvarsAPI(trail.GetPrim()).CreatePrimvar(
                "doNotCastShadows", Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(True)

            material = self._define_material()
            for prim in (self.stage.GetPrimAtPath(self.marker_path),
                         self.stage.GetPrimAtPath(self.trail_path)):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    def _define_material(self) -> Any:
        """A plain UsdPreviewSurface. Emissive when unlit, so it reads on the night side.

        Note for anyone extending this: emissiveColor translates fine in RTX Real-Time,
        unlike `opacity`, which is why the transparent weather shells need their own MDL
        and these opaque prims don't.
        """
        Sdf, _Usd, UsdGeom, UsdShade = self._usd
        UsdGeom.Scope.Define(self.stage, self.material_path.GetParentPath())
        material = UsdShade.Material.Define(self.stage, self.material_path)
        shader = UsdShade.Shader.Define(self.stage, self.material_path.AppendChild("Surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        colour = _vec3f(*self.color)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(colour)
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            colour if self.unlit else _vec3f(0.0, 0.0, 0.0))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    # ------------------------------------------------------------------ per tick
    def set_position_km(self, position: tuple[float, float, float]) -> None:
        _Sdf, Usd, _UsdGeom, _UsdShade = self._usd
        scale = self.units_per_km
        with Usd.EditContext(self.stage, self.layer):
            self._translate.Set(_vec3d(position[0] * scale, position[1] * scale, position[2] * scale))

    def set_trail_km(self, positions: Iterable[tuple[float, float, float]]) -> None:
        """Replace the trail with these earth-fixed points (km)."""
        _Sdf, Usd, UsdGeom, _UsdShade = self._usd
        points = [_vec3f(x * self.units_per_km, y * self.units_per_km, z * self.units_per_km)
                  for x, y, z in positions]
        with Usd.EditContext(self.stage, self.layer):
            trail = UsdGeom.BasisCurves(self.stage.GetPrimAtPath(self.trail_path))
            trail.GetCurveVertexCountsAttr().Set([len(points)] if len(points) > 1 else [0])
            trail.GetPointsAttr().Set(points if len(points) > 1 else [])
            # Taper to nothing at the oldest end, so the trail reads as a direction.
            n = len(points)
            trail.GetWidthsAttr().Set([self.trail_width * (i + 1) / n for i in range(n)]
                                      if n > 1 else [])

    def set_visible(self, visible: bool) -> None:
        _Sdf, Usd, UsdGeom, _UsdShade = self._usd
        with Usd.EditContext(self.stage, self.layer):
            image = UsdGeom.Imageable(self.stage.GetPrimAtPath(self.path))
            image.MakeVisible() if visible else image.MakeInvisible()

    def remove(self) -> None:
        _Sdf, Usd, _UsdGeom, _UsdShade = self._usd
        with Usd.EditContext(self.stage, self.layer):
            if self.layer.GetPrimAtPath(self.path):
                self.stage.RemovePrim(self.path)


class _SatelliteFollower:
    """Ties a propagator to a marker and to the master clock. This is the entity handle."""

    def __init__(self, propagator: Any, marker: SatelliteMarker, clock: Any, *,
                 trail_minutes: Any = None, trail_samples: int = 64):
        self.propagator = propagator
        self.marker = marker
        self.clock = clock
        # Unset means one orbit, which needs the TLE to know; an explicit 0 means none
        # (what you want for a geostationary satellite, which barely moves in this frame).
        self.trail_minutes = (float(getattr(propagator, "period_minutes", 0.0))
                              if trail_minutes is None else float(trail_minutes))
        self.trail_samples = max(2, int(trail_samples))
        self._subscription: Any = None
        self._trail_built_at: _dt.datetime | None = None
        # Satellites in one plane share a period, so they would all come due on the same
        # frame; this spreads the rebuilds out instead of bunching them. crc32, not
        # hash(): str hashing is salted per process, so the same scenario would behave
        # differently on every run.
        self._phase = (zlib.crc32(propagator.name.encode("utf-8")) % 1000) / 1000.0

    def start(self, *, subscribe: bool = True) -> None:
        """Place the satellite, and follow the clock unless the caller does that itself.

        A group of satellites subscribes once for all of them (see :class:`_SatelliteGroup`),
        so it passes ``subscribe=False`` and drives ``update_at`` on its own tick.
        """
        self.update()
        if not subscribe:
            return
        if self.clock is None or not self.clock:
            warn(f"satellite '{self.propagator.name}': no host clock, so it will not move")
            return
        self._subscription = self.clock.subscribe(self.update,
                                                  name=f"gvt.satellite.{self.propagator.name}")
        if self._subscription is None:
            warn(f"satellite '{self.propagator.name}': could not follow the clock; "
                 "it is placed at the current time and will stay there")

    def update(self) -> None:
        """Move the marker to the clock's current time (and refresh the trail if due)."""
        when = self.clock.now() if self.clock else _dt.datetime.now(UTC)
        self.update_at(when)

    def update_at(self, when: _dt.datetime | None) -> None:
        """Move the marker to ``when``. The group calls this; it reads no clock itself."""
        if when is None:
            return
        try:
            self.marker.set_position_km(self.propagator.position_km(when))
        except Exception as exc:  # noqa: BLE001 - a bad epoch must not spam every frame
            warn(f"satellite '{self.propagator.name}': propagation failed at "
                 f"{when:%Y-%m-%d %H:%M}Z ({type(exc).__name__}: {exc}); stopping updates")
            if self.clock is not None:
                self.clock.release(self._subscription)
            self._subscription = None
            return
        if self._needs_trail(when):
            self._rebuild_trail(when)

    def _needs_trail(self, when: _dt.datetime) -> bool:
        if self.trail_minutes <= 0:
            return False
        if self._trail_built_at is None:
            return True
        # Rebuilding every frame would re-propagate the whole track every frame; a
        # twentieth of the trail's own span looks continuous for a fraction of the cost.
        moved = abs((when - self._trail_built_at).total_seconds())
        due = self.trail_minutes * 60.0 / 20.0 * (0.75 + 0.5 * self._phase)
        return moved > max(1.0, due)

    def _rebuild_trail(self, when: _dt.datetime) -> None:
        half = _dt.timedelta(minutes=self.trail_minutes / 2.0)
        try:
            track = self.propagator.track_km(when - half, when + half, self.trail_samples)
        except Exception as exc:  # noqa: BLE001
            warn(f"satellite '{self.propagator.name}': trail not drawn ({type(exc).__name__}: {exc})")
            self.trail_minutes = 0.0
            return
        self.marker.set_trail_km(track)
        self._trail_built_at = when

    def set_visible(self, visible: bool) -> None:
        self.marker.set_visible(visible)

    def close(self) -> None:
        if self.clock is not None:
            self.clock.release(self._subscription)
        self._subscription = None
        self.marker.remove()

    def __str__(self) -> str:
        return f"satellite '{self.propagator.name}'"


# ---------------------------------------------------------------------- helpers
def _read_tle(entity_: Entity) -> list[str]:
    """The two TLE lines, inline or from a file of them.

    A TLE file is the usual three-line-per-object format (name, line 1, line 2), as
    published by CelesTrak or Space-Track; ``tle_name`` picks one out of a file with
    many, and is matched case-insensitively.
    """
    inline = entity_.get("tle")
    if inline:
        if isinstance(inline, str):   # a YAML block scalar holding both lines
            inline = inline.splitlines()
        lines = [str(line).strip() for line in inline if str(line).strip()]
        if len(lines) == 3:    # name line included
            lines = lines[1:]
        return lines

    path = entity_.get("tle_file")
    if not path:
        raise EntityError(f"{entity_}: needs 'tle' (two lines) or 'tle_file'")
    wanted = str(entity_.get("tle_name") or entity_.name).strip().lower()
    objects = read_tle_file(path, entity_=entity_)
    for name, line1, line2 in objects:
        if name.lower() == wanted or wanted in name.lower():
            return [line1, line2]
    names = [o[0] for o in objects]
    raise EntityError(
        f"{entity_}: no TLE named '{wanted}' in {path} "
        f"(it has: {', '.join(names[:8])}{'...' if len(names) > 8 else ''}). "
        "For every object in the file, use kind: satellite_group instead.")


def _color(value: Any) -> tuple[float, float, float]:
    if isinstance(value, str):  # "#33ff88"
        text = value.lstrip("#")
        if len(text) == 6:
            return tuple(int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]
        raise EntityError(f"colour {value!r} is not #rrggbb")
    values = [float(v) for v in value]
    if len(values) != 3:
        raise EntityError(f"colour {value!r} needs three components")
    return values[0], values[1], values[2]


def _prim_name(name: str) -> str:
    from pxr import Tf

    return Tf.MakeValidIdentifier(name)


def _vec3f(x: float, y: float, z: float) -> Any:
    from pxr import Gf

    return Gf.Vec3f(float(x), float(y), float(z))


def _vec3d(x: float, y: float, z: float) -> Any:
    from pxr import Gf

    return Gf.Vec3d(float(x), float(y), float(z))


def _extent(radius: float) -> Any:
    from pxr import Vt

    r = float(radius)
    return Vt.Vec3fArray([_vec3f(-r, -r, -r), _vec3f(r, r, r)])
