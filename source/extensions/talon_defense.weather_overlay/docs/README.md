# talon_defense.weather_overlay

Transparent data shells around the globe: one vertex per GRIB grid point, colour and
opacity per vertex, animated from NOAA GRIB files. Several variables can run at once
as separate shells on one shared clock.

## How it works

- **Mesh**: built on the GRIB grid itself, one vertex per grid point (GFS 0.25° is
  1440 × 721). Global lat/lon grids get the seam stitched and both pole rows kept;
  Lambert grids (HRRR, NAM) become a curved patch on the same sphere. Large grids are
  thinned by `stride` (auto: keep under `max_points`).
- **Data**: `primvars:dataColor` (color3f[], vertex) and `primvars:dataOpacity`
  (float[], vertex).
- **Material**: `mdl/DataShell.mdl` reads both primvars with `scene::data_lookup_*` and
  drives MDL `cutout_opacity`. RTX renders that as smooth alpha when fractional cutout
  opacity is on (default in Real-Time 2.0). **UsdPreviewSurface opacity does not work
  for this in Kit 110 / RTX Real-Time 2.0** - even a constant 0.3 renders solid - so
  `material = "preview"` exists only for other renderers.
- **Decode**: ecCodes on a background thread, LRU frame cache, linear interpolation
  between GRIB steps. The main thread only blends two cached frames, applies the
  colormap and uploads.

## Quick start (Script Editor)

```python
from talon_defense.weather_overlay import WeatherLayers, OpacityRamp, open_panel

w = WeatherLayers(base_radius=64.0, separation=0.3, hours_per_second=6)
w.add("pwat", "C:/data/gfs/*.pwat.*.grib2", {"shortName": "pwat"},
      cmap="viridis", opacity=OpacityRamp(20, 60, 0.0, 0.85))
w.add("t2m", "C:/data/gfs/*.t2m.*.grib2", {"shortName": "2t"},
      cmap="coolwarm", vmin=240, vmax=310, opacity=0.35)
w.start()
open_panel(w)          # window with per-layer toggles (no transport: see below)
```

`tools/fetch_gfs.py --preset pwat --hours 0-120:3 --out C:/data/gfs` downloads GFS
files from NOMADS (1-2 MB each; presets `t2m`, `t850`, `rh700`, `prmsl`).
`inventory(path)` lists a file's messages if you need to find the right `select` keys.

## Multiple variables

Each layer is its own shell prim under one parent, at its own radius:

```
/World/Weather            <- hide this to hide every layer
  /World/Weather/pwat     <- base_radius
  /World/Weather/t2m      <- base_radius + separation
```

Not USD instancing: instances share their primvars, so every variable would show the
same field. Separate shells also let each layer keep its own colormap, opacity ramp,
grid and update rate.

| Call | Effect |
|---|---|
| `w.show("pwat")` / `w.hide("t2m")` / `w.toggle("t2m")` | USD visibility: instant, geometry stays loaded |
| `w.solo("pwat")` | show one, hide the rest |
| `w.set_all_visible(False)` | hide the whole overlay at the parent prim |
| `w["t2m"].set_active(False)` | drop the prim entirely: frees renderer memory, slow to come back |
| `w["t2m"].set_opacity_scale(0.4)` | fade a layer without re-uploading (MDL material) |
| `w.set_ambient(50)` | night-side brightness of every layer (see Night side) |
| `w.play()` / `w.pause()` / `w.seek(24)` / `w.seek_time(dt)` | shared clock (from script; the panel has no transport) |

**One clock, absolute time.** Layers are aligned on valid time, not on frame index, so
variables from different runs or with different step lengths always show the same
forecast hour. A layer whose data starts later (or ends earlier) holds its nearest
frame instead of disappearing.

**Cost.** The per-frame CPU cost (blend + colormap + upload) is paid per *visible*
layer; hidden layers upload nothing. The GPU cost is overdraw: every visible
transparent shell adds an any-hit intersection per ray, so a handful is fine, a dozen
is not. Measured outside Kit, per layer per upload: ~35-40 ms at full GFS 0.25°
(1.04M vertices), ~8-12 ms at stride 2 (260k, the auto default).

## Wind (u/v)

```python
w.add_wind("wind10m", "C:/data/gfs/*.wind10m.*.grib2",
           {"shortName": "10u"}, {"shortName": "10v"},
           vmin=0, vmax=40, step_deg=5.0)      # -> speed shell + arrows, one decode
```

`mode` picks what gets built: `"speed"` (a colour shell of wind speed), `"arrows"`
(direction and speed as darts) or `"both"` (default, arrows one separation above the
shell). Both layers behave like any other layer - toggles, solo, panel, shared clock -
and they share a single decode, so u and v are read once.

- **Arrows** are BasisCurves: three points per dart (tail, shoulder, tip) with widths
  tapering to zero, coloured per point by speed through the same DataShell.mdl material.
  `step_deg` sets the spacing (5° is ~2,000 arrows), thinned towards the poles so they
  stay evenly spaced on the ground. Length scales with speed up to `speed_ref`, with a
  floor at 20% so slow wind still reads; calm points collapse to nothing, since zero
  wind has no direction.
- **Components are rotated to earth-relative on decode** when the file says they are
  grid-relative (`uvRelativeToGrid`, true for HRRR/NAM Lambert grids). The rotation uses
  the grid's cone constant and `LoV`. Without it every arrow is skewed by the grid
  convergence, worst at the edges of the domain. `rotate_to_earth=False` opts out.
- **Other scalars** from the same pair: `uv.component("u" | "v" | "direction")`;
  direction is meteorological degrees (the direction the wind blows *from*).
- Between GRIB steps the shell blends the scalar speed while the arrows blend u/v and
  take the magnitude after, so they differ slightly mid-step and agree exactly on each
  step.

Get the data with `python tools/fetch_gfs.py --preset wind10m --hours 0-48:3 --out
C:/data/gfs` (also `wind250` for the jet stream, `wind850`); each file holds both
components for one forecast hour.

## Following a host simulation clock

The layers can take their time from the app's own simulation clock instead of wall
time, so the weather, the sun and anything else on that clock always show the same
instant:

```python
w = WeatherLayers(base_radius=66.0, separation=0.1, unlit=False,
                  clock="simulation", sim_clock=gvt_manager)   # or w.sync_to_simulation(gvt_manager)
```

`sim_clock` is the object that owns the clock. It needs `get_simulation_event_stream()`
and one of `get_simulation_utc_datetime()`, `get_current_datetime()` or a `utc_datetime`
attribute - the same shape `sun.py` already consumes. A plain callable returning a UTC
datetime works too (then the layers tick on the app update event instead of the stream).
Subscription is by event type, defaulting to the type named `gvt.SIMULATION_TIME_UPDATED`,
so nothing is imported from the host app (which imports this one).

- Data time is matched to simulation time **absolutely**, by valid time - not as an
  offset from when playback started. `sim_offset_hours` shifts it if the run on disk
  doesn't cover the simulated instant.
- Outside the data's time range the layers hold the nearest frame, and `loop` defaults
  to `False` on a simulation clock, since a real timeline shouldn't wrap.
- `pause()` detaches from the host clock and holds the weather where it is; `play()`
  re-attaches. In the panel that is the **Follow the simulation clock** checkbox.
- Naive datetimes from a host are read as UTC rather than raising.

**Where the transport lives.** Time belongs to the host, so the Weather Layers panel
has no play/pause, speed or date controls: it shows which instant is on screen and
whether this overlay is following. One transport (in the GVT app, the viewport clock
overlay) moves the weather, the sun and anything else on that clock together, instead
of each overlay carrying a timeline that can drift out of step.

`sim_clock.SimClock` is the adapter that makes that two-way, for a panel of your own:

```python
from talon_defense.weather_overlay.sim_clock import SimClock

clock = SimClock(gvt_manager)
clock.now(); clock.scale; clock.paused            # read
clock.set_now(dt); clock.set_scale(1000); clock.toggle_paused()
clock.shift(hours=1); clock.describe_scale()      # -> "16.7 min/s"
clock.can_set_now / can_set_scale / can_pause     # grey out what a host can't do
```

It speaks the named setters (`set_simulation_utc_datetime`, `set_simulation_time_scale`,
`set_simulation_paused`), a bare `utc_datetime` / `_time_scale` / `_sim_paused` attribute,
or a `time_controller` sub-object - whichever the host has - and writing a bare attribute
pushes `SIMULATION_TIME_UPDATED` so the other followers hear about it.

From the settings, name the provider instead of passing an object:

```toml
exts."talon_defense.weather_overlay".clock = "simulation"
exts."talon_defense.weather_overlay".sim_clock_module = "talon_defense.geospatial_virtual_testbed_viewer_ext.extension"
exts."talon_defense.weather_overlay".sim_clock_getter = "get_sim_manager"
```

It is resolved lazily by name; if it can't be found the extension logs and falls back to
the wall clock rather than failing to start.

## Settings (config/extension.toml)

Single variable: set `grib_glob` (+ `select`). Several: add `layers.<name>` entries and
the extension builds one shell per entry, starts them on one clock and opens the panel
(`ui = true`).

```toml
exts."talon_defense.weather_overlay".layers.pwat = { glob = "C:/data/gfs/*.pwat.*.grib2", select = { shortName = "pwat" }, cmap = "viridis", opacity_ramp = [20.0, 60.0, 0.0, 0.85], order = 1 }
exts."talon_defense.weather_overlay".layers.t2m  = { glob = "C:/data/gfs/*.t2m.*.grib2", select = { shortName = "2t" }, cmap = "coolwarm", vmin = 240.0, vmax = 310.0, opacity = 0.35, order = 2 }
```

A wind entry adds `kind = "wind"` with `select_u`/`select_v` (and optionally `mode`,
`step_deg`, `length`, `speed_ref`, `width`):

```toml
exts."talon_defense.weather_overlay".layers.wind10m = { kind = "wind", glob = "C:/data/gfs/*.wind10m.*.grib2", select_u = { shortName = "10u" }, select_v = { shortName = "10v" }, vmax = 40.0, step_deg = 5.0, order = 3 }
```

Per-layer keys: `glob`, `select`, `cmap`, `vmin`, `vmax`, `opacity`, `opacity_ramp`,
`log_scale`, `stride`, `radius`, `visible`, `order`. Shared keys: `radius` (the base
radius), `layer_separation`, `layers_root`, `hours_per_second`, `clock`, `max_points`,
`unlit`, `emissive_intensity`, `ambient`, `material`, `backend`, `fractional_cutout`,
`ui`.

## Rendering notes

| Topic | What to know |
|---|---|
| Transparency | Fractional cutout opacity must be on. The extension sets both carb keys and the matching attributes on the viewport's render product, and the app's `.kit` sets them at startup. |
| Brightness | `unlit = true` emits the colours (readable on the night side). MDL emission uses the same scale as light intensities, not 0-1: tune `emissive_intensity` (`w["pwat"].sphere.set_emissive_intensity(2500)`). |
| Night side | With `unlit = false` a shell is lit by the scene, so it would go black where no light reaches it. `ambient` (default 50, light-intensity scale) is a small self-illumination that keeps it faintly visible: `w.set_ambient(50)`, or per layer `w["pwat"].set_ambient(80)`. Roughly 1-3% of your sun's intensity; `0` restores a fully dark night side. The sunlit side is unchanged - the sun swamps it. |
| Colours | Built-in colormaps are sRGB and linearised before upload. `cmap` also takes an (N,3) array or a matplotlib colormap. |
| Missing data | GRIB bitmap points become NaN and render at `Style.missing_opacity` (0 = a hole). |
| Shadows | `primvars:doNotCastShadows` is on, so a shell doesn't darken the globe. |
| Session layer | Everything is authored into the session layer: never saved into a .usd, never in undo. |
| Up axis | Follows the stage. Z-up uses ECEF axes (north +Z, 0°/0° at +X), matching `gen_earth_usda.py`. |
| Backends | `backend="auto"`: Fabric (usdrt) when FSD is on, else USD writes inside one `Sdf.ChangeBlock`. |

## Diagnostics

```python
from talon_defense.weather_overlay.diagnostics import opacity_probe, remove_opacity_probe
print(opacity_probe())   # four reference spheres + render settings + shell values, logged too
```

## Tests

Offline, no Kit needed (`pip install usd-core eccodes numpy pytest`):

```
python tests/make_test_grib.py tests/_data
pytest -q tests/test_offline.py
```

They cover GRIB decoding (including Lambert grids, missing values and scan order), mesh
winding, the MDL and preview material networks, the player, the layer manager's shared
clock and visibility rules, and settings-driven autostart with Kit stubbed out.
`talon_defense/weather_overlay/tests/` holds the in-Kit smoke test for `repo test`.

## Limits

- Structured grids only; reduced Gaussian grids must be regridded first.
- One variable per layer, one grid per layer.
- The shell is a sphere of `radius` stage units - not the WGS84 ellipsoid, and with no
  Cesium georeference transform, so it won't line up exactly with a Cesium globe yet.
