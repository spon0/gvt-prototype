"""Download current two-line element sets from CelesTrak into a file a scenario can read.

The example scenarios ship with fabricated element sets so they run with nothing on
disk. For real traffic, pull a real group and address objects out of it by name:

    python fetch_tle.py --group stations --out C:/data/tle
    python fetch_tle.py --group gps-ops --out C:/data/tle
    python fetch_tle.py --catnr 25544 --out C:/data/tle          # one object
    python fetch_tle.py --group starlink --name "STARLINK-1007" --name "STARLINK-1008"

then in the scenario:

    - { name: ISS, kind: satellite, tle_file: "C:/data/tle/stations.txt",
        tle_name: "ISS (ZARYA)", trail_minutes: 90 }

CelesTrak asks that you not re-download the same group more than a few times a day:
elements are only updated a handful of times daily, and `--max-age-hours` (default 6)
skips a file that is still fresh.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

GP_URL = "https://celestrak.org/NORAD/elements/gp.php"

#: A few of CelesTrak's groups, by what you would want them for.
GROUPS = {
    "stations": "crewed stations and modules (ISS, CSS)",
    "visual": "the ~100 brightest objects",
    "gps-ops": "GPS operational",
    "galileo": "Galileo",
    "glonass-ops": "GLONASS operational",
    "beidou": "BeiDou",
    "iridium-NEXT": "Iridium NEXT",
    "starlink": "Starlink (large: thousands of objects)",
    "oneweb": "OneWeb",
    "geo": "geostationary",
    "weather": "weather satellites",
    "noaa": "NOAA",
    "goes": "GOES",
    "resource": "earth resources",
    "sarsat": "search and rescue",
    "science": "space and earth science",
    "military": "miscellaneous military",
    "active": "every active object (very large)",
    "last-30-days": "launched in the last 30 days",
}


def fetch(url: str, *, timeout: float = 60.0, tries: int = 3) -> bytes:
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "gvt-scenario/0.1"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == tries - 1:
                print(f"  failed: {exc}")
                return b""
            time.sleep(5 * (attempt + 1))
    return b""


def parse_tle(text: str) -> list[tuple[str, str, str]]:
    """Split a TLE file into (name, line1, line2). Tolerates files with no name lines."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    out: list[tuple[str, str, str]] = []
    for i, line in enumerate(lines):
        if line.startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            name = lines[i - 1].strip() if i > 0 and not lines[i - 1][:2] in ("1 ", "2 ") else ""
            out.append((name or f"NORAD {line[2:7].strip()}", line, lines[i + 1]))
    return out


def valid(line1: str, line2: str) -> bool:
    """Checksum both lines, which is the cheap way to catch a truncated download."""
    def checksum(line: str) -> bool:
        if len(line) < 69:
            return False
        total = sum(int(c) if c.isdigit() else 1 if c == "-" else 0 for c in line[:68])
        return str(total % 10) == line[68]
    return checksum(line1) and checksum(line2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--group", choices=sorted(GROUPS), default="stations",
                        help="CelesTrak group to download")
    source.add_argument("--catnr", help="a single object by NORAD catalog number")
    parser.add_argument("--name", action="append", default=[],
                        help="keep only objects whose name contains this (repeatable)")
    parser.add_argument("--out", default="tle_data", help="directory to write into")
    parser.add_argument("--max-age-hours", type=float, default=6.0,
                        help="skip the download if the file is younger than this (0 = always)")
    args = parser.parse_args(argv)

    tag = f"catnr{args.catnr}" if args.catnr else args.group
    os.makedirs(args.out, exist_ok=True)
    destination = os.path.join(args.out, f"{tag}.txt")

    if args.max_age_hours > 0 and os.path.isfile(destination):
        age_hours = (time.time() - os.path.getmtime(destination)) / 3600.0
        if age_hours < args.max_age_hours:
            print(f"{destination} is {age_hours:.1f} h old; keeping it "
                  f"(--max-age-hours 0 to force)")
            return 0

    query = {"FORMAT": "tle"}
    query["CATNR" if args.catnr else "GROUP"] = args.catnr or args.group
    url = f"{GP_URL}?{urllib.parse.urlencode(query)}"
    print(f"CelesTrak {tag}: {url}")
    data = fetch(url)
    if not data:
        return 1

    text = data.decode("utf-8", "replace")
    objects = parse_tle(text)
    if not objects:
        head = text[:200].strip().replace("\n", " ")
        print(f"  no element sets in the response ({head or 'empty'}) - wrong group name?")
        return 1

    if args.name:
        wanted = [n.lower() for n in args.name]
        objects = [o for o in objects if any(w in o[0].lower() for w in wanted)]
        if not objects:
            print(f"  nothing matched {args.name}")
            return 1

    bad = [name for name, l1, l2 in objects if not valid(l1, l2)]
    with open(destination, "w", encoding="utf-8", newline="\n") as fh:
        for name, line1, line2 in objects:
            fh.write(f"{name}\n{line1}\n{line2}\n")

    print(f"  {len(objects)} object(s) -> {os.path.abspath(destination)}")
    if bad:
        print(f"  warning: {len(bad)} failed their checksum (kept anyway): "
              f"{', '.join(bad[:5])}{'...' if len(bad) > 5 else ''}")
    shown = objects[:3]
    print("\nIn a scenario:")
    for name, _l1, _l2 in shown:
        print(f'  - {{ name: {name.split()[0]}, kind: satellite, '
              f'tle_file: "{os.path.abspath(destination)}", tle_name: "{name}" }}')
    if len(objects) > len(shown):
        print(f"  # ... and {len(objects) - len(shown)} more in the file")
    return 0


if __name__ == "__main__":
    sys.exit(main())
