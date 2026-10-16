"""The same scenario as example.yaml, written in Python.

This is where scenarios are headed: once a scenario needs a loop, a date computed from
today, a glob resolved off disk, or a catalogue read at load time to decide which of its
objects belong in the scene, a document can't express it and a program can. Both
files produce the same `gvt.Simulation`, so the loader, the runner and the providers
can't tell them apart.

    import gvt
    gvt.run(r"C:/.../example.py")                      # takes `simulation`, below
    gvt.run(r"C:/.../example.py", scale=60, leo_trails=False)   # -> build_simulation()

The loader looks for a module-level `simulation` first, then `build_simulation()`. Both
are defined here: the function does the work, and the module-level name is the plain
default case.
"""
from __future__ import annotations

import datetime as dt
import glob
import os

import gvt

DATA = os.environ.get("GVT_GFS_DIR", "C:/data/gfs")

#: name -> (ecCodes select keys, colormap, opacity ramp)
FIELDS = {
    "pwat": ({"shortName": "pwat"}, "turbo", [20, 60, 0.0, 0.15]),
    "tcdc": ({"shortName": "tcc"}, "white", [0, 100, 0.0, 0.15]),
}

#: A real ISS element set (python-sgp4's sample, re-epoched to the scenario's start).
ISS_TLE = [
    "1 25544U 98067A   26289.69339541  .00001764  00000+0  38792-4 0  9997",
    "2 25544  51.6439 211.2001 0007417  17.6667  85.6398 15.50103472202482",
]

#: Where tools/fetch_tle.py writes its files.
TLE_DIR = os.environ.get("GVT_TLE_DIR", "C:/data/tle")


def leo_only(tle_file: str, max_period_minutes: float = 150.0) -> list[str]:
    """The names in a TLE file whose orbit is shorter than this - the polar imagers.

    The kind of thing only a Python scenario can do: read the catalogue at load time
    and decide what goes in the scene from the elements themselves, rather than listing
    names by hand. Passed to the group as `match`.
    """
    from gvt.providers.satellite import read_tle_file

    names = []
    for name, _line1, line2 in read_tle_file(tle_file):
        try:
            revs_per_day = float(line2[52:63])
        except ValueError:
            continue
        if revs_per_day > 0 and 1440.0 / revs_per_day < max_period_minutes:
            names.append(name)
    return names


def build_simulation(data_dir: str = DATA, *, start: str | dt.datetime = "2026-10-16T12:00:00Z",
                     scale: float = 1000.0, leo_trails: bool = False) -> gvt.Simulation:
    """Build the scenario, skipping anything whose files aren't on disk."""
    simulation = gvt.Simulation(
        name="Pacific weather and overflight",
        description="GFS fields, wind arrows and the weather satellites, all on one clock.",
        time=gvt.TimeContext(start=start, scale=scale),
        settings={
            "earth_radius": 63.71,
            "weather": {"base_radius": 66.0, "separation": 0.1, "unlit": False,
                        "ambient": 50, "fractional_cutout": False},
            "satellite": {"marker_radius": 0.35, "trail_samples": 64},
        },
    )

    # Only add what is actually there - the whole reason to write this in Python.
    for name, (select, cmap, ramp) in FIELDS.items():
        pattern = os.path.join(data_dir, f"*.{name}.*.grib2")
        if glob.glob(pattern):
            simulation.add("weather", name, glob=pattern, select=select,
                           cmap=cmap, opacity_ramp=ramp)

    wind = os.path.join(data_dir, "*.wind10m.*.grib2")
    if glob.glob(wind):
        simulation.add("wind", "wind10m", glob=wind,
                       select_u={"shortName": "10u"}, select_v={"shortName": "10v"},
                       mode="arrows", step_deg=0.75, length=1.1, speed_ref=2,
                       vmin=0, vmax=30)

    # One named object out of a catalogue file, if it is there; the inline element set
    # otherwise, so this scenario still runs on a machine with no TLE data at all.
    stations = os.path.join(TLE_DIR, "stations.txt")
    if os.path.isfile(stations):
        simulation.add("satellite", "ISS", tle_file=stations, tle_name="ISS (ZARYA)",
                       color=[0.3, 1.0, 0.5], trail_minutes=90)
    else:
        simulation.add("satellite", "ISS", tle=ISS_TLE, color=[0.3, 1.0, 0.5],
                       trail_minutes=90)

    # And every weather satellite in the group file, coloured by orbit band.
    weather_tle = os.path.join(TLE_DIR, "weather.txt")
    if os.path.isfile(weather_tle):
        if leo_trails:
            # Trails only for the ones that are actually going somewhere on screen: a
            # geostationary satellite is nearly still in this (earth-fixed) frame.
            # Off by default because it is not cheap - measured ~9 ms a frame at
            # scale 1000 for 50 trails, against 3 ms for the markers alone, since each
            # trail re-propagates its whole track as simulation time moves.
            simulation.add("satellite_group", "weather-leo", tle_file=weather_tle,
                           match=leo_only(weather_tle), exclude=["DEB", "R/B"],
                           marker_radius=0.3, trail_minutes=101)
            simulation.add("satellite_group", "weather-geo", tle_file=weather_tle,
                           exclude=["DEB", "R/B"] + leo_only(weather_tle),
                           marker_radius=0.3)
        else:
            simulation.add("satellite_group", "weather-sats", tle_file=weather_tle,
                           exclude=["DEB", "R/B"], marker_radius=0.3)
    return simulation


#: What `gvt.run("example.py")` picks up when called with no arguments.
simulation = build_simulation()
