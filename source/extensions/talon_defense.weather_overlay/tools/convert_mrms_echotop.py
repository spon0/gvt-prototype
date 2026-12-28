"""Convert NOAA MRMS 18 dBZ echo tops (GRIB2) into one cropped .npz for GVT.

Downloads the 2-minute CONUS files from NOAA's public archive (Oct 2020 onward,
about 0.75 MB each), crops them and converts km to feet. Downloads are cached.

    pip install eccodes numpy
    python convert_mrms_echotop.py            # Hurricane Ian, 2022-09-28 18-21Z
    python convert_mrms_echotop.py --start 2022-09-28T18:00 --minutes 60 --out ian.npz

Arrays in the output (rows run north to south, columns west to east):

    top_ft   float32 (time, lat, lon)  echo top, feet above mean sea level; NaN = no value
    status   uint8   (time, lat, lon)  0 = echo, 1 = no echo reported, 2 = no radar coverage
    lat, lon float64                   cell centers, degrees north / degrees east (-180..180)
    time     int64                     valid time, Unix seconds UTC (spacing is not exactly 2 min)
    source   str                       archive file name of each frame

An echo top is only the highest point with an 18 dBZ return. It says nothing
about what lies beneath it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import os
import re
import sys
import time
import urllib.error
import urllib.request

import eccodes
import numpy as np

BUCKET = "https://noaa-mrms-pds.s3.amazonaws.com"
PRODUCT = "EchoTop_18_00.50"
PARAMETER = (209, 3, 44)  # discipline, category, number of EchoTop_18 in NOAA's MRMS table

# Special values from the same table, in the file's own units (km).
MISSING_KM = -1.0  # inside radar coverage, no 18 dBZ echo
NO_COVERAGE_KM = -3.0

ECHO, NO_ECHO, NO_COVERAGE = 0, 1, 2
FEET_PER_KM = 1000.0 / 0.3048

DEFAULT_BBOX = (-84.1, -80.1, 24.5, 28.5)  # west, east, south, north


def _get(url: str) -> bytes:
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "gvt-mrms/0.1"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def list_keys(start: dt.datetime, end: dt.datetime) -> list[str]:
    """Archive keys with start <= valid time < end, oldest first."""
    keys = []
    day = start.date()
    while day <= end.date():
        prefix = f"CONUS/{PRODUCT}/{day:%Y%m%d}/"
        # At most 720 files a day, so one listing page (1000 keys) always holds them.
        xml = _get(f"{BUCKET}/?list-type=2&prefix={prefix}").decode()
        for key in re.findall(r"<Key>([^<]+\.grib2\.gz)</Key>", xml):
            stamp = re.search(r"_(\d{8}-\d{6})\.grib2\.gz$", key)
            if stamp:
                t = dt.datetime.strptime(stamp[1], "%Y%m%d-%H%M%S").replace(tzinfo=dt.timezone.utc)
                if start <= t < end:
                    keys.append(key)
        day += dt.timedelta(days=1)
    return sorted(keys)


def fetch(key: str, cache: str) -> bytes:
    """The decompressed GRIB message, from the cache or the archive. gzip checks its CRC."""
    path = os.path.join(cache, os.path.basename(key))
    if os.path.exists(path):
        with open(path, "rb") as f:
            return gzip.decompress(f.read())
    raw = _get(f"{BUCKET}/{key}")
    grib = gzip.decompress(raw)
    with open(path + ".part", "wb") as f:
        f.write(raw)
    os.replace(path + ".part", path)
    return grib


def _axis(first: float, step: float, count: int) -> np.ndarray:
    # The header stores rounded coordinates (e.g. 299.994998); the true ones have 3 decimals.
    return np.round(first + step * np.arange(count), 3)


def decode(grib: bytes, bbox: tuple[float, float, float, float]):
    """One message -> (unix time, lat, lon, km), cropped to cell centers inside bbox."""
    gid = eccodes.codes_new_from_message(grib)
    try:
        get = lambda k: eccodes.codes_get(gid, k)  # noqa: E731
        parameter = tuple(get(k) for k in ("discipline", "parameterCategory", "parameterNumber"))
        if parameter != PARAMETER:
            raise ValueError(f"not an EchoTop_18 message: parameter {parameter}")
        if (get("gridType") != "regular_ll" or get("iScansNegatively") or get("jScansPositively")
                or get("jPointsAreConsecutive") or get("alternativeRowScanning")):
            raise ValueError("unexpected grid layout; expected regular lat/lon rows from north to south")
        ni, nj = get("Ni"), get("Nj")
        lat = _axis(get("latitudeOfFirstGridPointInDegrees"), -get("jDirectionIncrementInDegrees"), nj)
        lon = _axis(get("longitudeOfFirstGridPointInDegrees"), get("iDirectionIncrementInDegrees"), ni)
        lon = np.round(np.where(lon > 180.0, lon - 360.0, lon), 3)
        valid = dt.datetime(*(get(k) for k in ("year", "month", "day", "hour", "minute", "second")),
                            tzinfo=dt.timezone.utc)
        km = eccodes.codes_get_values(gid).reshape(nj, ni)
    finally:
        eccodes.codes_release(gid)

    west, east, south, north = bbox
    rows = np.flatnonzero((lat >= south) & (lat <= north))
    cols = np.flatnonzero((lon >= west) & (lon <= east))
    if not rows.size or not cols.size:
        raise ValueError(f"bbox {bbox} does not overlap the MRMS grid")
    crop = km[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    return int(valid.timestamp()), lat[rows], lon[cols], crop


def to_feet(km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kilometers with special values -> (feet with NaN, status codes)."""
    status = np.full(km.shape, ECHO, np.uint8)
    status[np.isclose(km, MISSING_KM)] = NO_ECHO
    status[np.isclose(km, NO_COVERAGE_KM)] = NO_COVERAGE
    bad = (status == ECHO) & ~(km >= 0)
    if bad.any():
        raise ValueError(f"unknown special values: {np.unique(km[bad])[:5]}")
    feet = np.where(status == ECHO, km * FEET_PER_KM, np.nan).astype(np.float32)
    return feet, status


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2022-09-28T18:00", help="first valid time, UTC")
    p.add_argument("--minutes", type=int, default=180)
    p.add_argument("--bbox", type=float, nargs=4, metavar=("WEST", "EAST", "SOUTH", "NORTH"),
                   default=DEFAULT_BBOX)
    p.add_argument("--cache", default="_data/mrms/raw", help="folder for downloaded files")
    p.add_argument("--out", default="_data/mrms/ian_echotop18.npz")
    args = p.parse_args(argv)

    start = dt.datetime.fromisoformat(args.start).replace(tzinfo=dt.timezone.utc)
    keys = list_keys(start, start + dt.timedelta(minutes=args.minutes))
    if not keys:
        print(f"no {PRODUCT} files in the archive for that time range")
        return 1
    os.makedirs(args.cache, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    times, tops, statuses = [], [], []
    lat = lon = None
    for i, key in enumerate(keys, 1):
        t, la, lo, km = decode(fetch(key, args.cache), tuple(args.bbox))
        if lat is None:
            lat, lon = la, lo
        elif not (np.array_equal(la, lat) and np.array_equal(lo, lon)):
            raise ValueError(f"{key}: grid differs from the first frame")
        feet, status = to_feet(km)
        times.append(t)
        tops.append(feet)
        statuses.append(status)
        peak = f"{np.nanmax(feet):,.0f} ft" if (status == ECHO).any() else "no echo"
        print(f"  {i}/{len(keys)}  {dt.datetime.fromtimestamp(t, dt.timezone.utc):%H:%M:%SZ}  max {peak}")

    np.savez_compressed(args.out, top_ft=np.stack(tops), status=np.stack(statuses), lat=lat, lon=lon,
                        time=np.array(times, np.int64), source=np.array([os.path.basename(k) for k in keys]))
    gap = max(np.diff(times), default=0)
    print(f"{len(keys)} frames of {len(lat)} x {len(lon)} cells, longest gap {gap} s "
          f"-> {os.path.abspath(args.out)} ({os.path.getsize(args.out) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
