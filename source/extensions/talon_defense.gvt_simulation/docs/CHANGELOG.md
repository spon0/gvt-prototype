# Changelog

## [0.1.0] - 2026-10-16

### Added
- `gvt.Simulation` / `TimeContext` / `Entity`: the scenario model, independent of file format.
- Loaders for `.yaml`, `.toml`, `.json` and `.py` scenarios, all producing the same model.
- `@gvt.entity(kind)` registry, so a new entity type is a new extension and nothing here changes.
- `SimulationRunner`: applies the time context to the host clock, builds entities, shares
  resources between them, tears everything down in reverse.
- Built-in providers: `weather` / `wind` (via `talon_defense.weather_overlay`) and
  `satellite` (TLE propagated with skyfield, marker plus orbit trail).
- Settings-driven autoload of a scenario, with the host clock resolved by name.

### Changed (same day)
- The satellites in a scenario share one `_Fleet` resource: one skyfield `Time` per tick
  for the whole constellation instead of one each (3.6x at 21 satellites), and trails
  propagate their track in a single vectorised call (2.7x).
- `trail_minutes` unset means one orbit; `0` now means no trail at all (it used to fall
  back to one orbit, so there was no way to turn a trail off).
- Trail rebuilds are jittered by a stable digest of the satellite's name, so satellites
  sharing an orbital plane don't all rebuild on the same frame. Was `hash()`, which is
  salted per process and made a scenario replay differently each run.
- Default `trail_samples` 120 -> 64.
- `gvt/__init__.py` imports the extension class under an `omni.ext` guard: Kit looks for
  IExt subclasses in the module `[[python.module]]` names, so without this `on_startup`
  never ran.
- The example scenarios carry a 21-satellite constellation (fabricated element sets,
  checksummed and verified to propagate) and `tools/fetch_tle.py` pulls real ones.

### Added (same day)
- `satellite_group` entity kind: every object in a TLE file as one entity, with
  `match` / `exclude` / `limit` filters, colouring by orbit band, one clock subscription
  and one `Sdf.ChangeBlock` per tick for the whole group.
- `tools/fetch_tle.py` pulls CelesTrak groups (`--group weather|stations|gps-ops|geo|...`,
  `--catnr`) into a file the group entity reads.
- The runner shows a handle's `summary` in its report, so a group reports its size.

### Changed (same day)
- The examples carry the real weather group from `C:/data/tle/weather.txt` instead of a
  fabricated constellation; the inline ISS element set stays so they run with no data.
- Group trails are off by default (72 trails measured 13.3 ms/frame at scale 1000
  against 4.3 for the markers alone).
- Single-satellite `tle_file` reading reuses the group's file parser, and its error now
  points at `satellite_group` when you wanted the whole file.
