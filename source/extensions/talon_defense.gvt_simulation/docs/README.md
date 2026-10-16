# talon_defense.gvt_simulation

Loads a **scenario** - a time context plus the entities present in the simulation - into
the running app. Entities can be weather fields, satellites, and whatever else registers
itself; the loader doesn't know what any of them are.

```yaml
# pacific.yaml
name: Pacific weather and overflight
time:
  start: 2026-10-16T12:00:00Z
  scale: 1000                    # simulated seconds per real second
settings:
  earth_radius: 63.71            # stage units; the scale every geospatial entity shares
entities:
  - { name: pwat, kind: weather, glob: "C:/data/gfs/*.pwat.*.grib2", select: { shortName: pwat }, cmap: turbo }
  - { name: wind10m, kind: wind, glob: "C:/data/gfs/*.wind10m.*.grib2",
      select_u: { shortName: 10u }, select_v: { shortName: 10v }, mode: arrows }
  - { name: ISS, kind: satellite, tle_file: "C:/data/tle/stations.txt", tle_name: "ISS (ZARYA)" }
```

```python
import gvt
gvt.run(r"C:/scenarios/pacific.yaml")
print(gvt.running().report())
gvt.reload()        # re-read the file after editing it
gvt.stop()
```

Or from the app's `.kit` (or this extension's `extension.toml`):

```toml
[settings]
exts."talon_defense.gvt_simulation".scenario = "C:/scenarios/pacific.yaml"
```

## The model is the API

A scenario file is only one way to end up with a `gvt.Simulation`. Everything
downstream - the runner, the providers, any UI - sees that object and nothing else, so
the eventual hand-written Python scenario is not a second-class citizen; it's the same
object the YAML loader builds. That path already works:

```python
# pacific.py
import datetime as dt, glob, os
import gvt

def build_simulation(data_dir="C:/data/gfs", scale=1000.0):
    sim = gvt.Simulation(name="pacific",
                         time=gvt.TimeContext(start="now", scale=scale),
                         settings={"earth_radius": 63.71})
    for name, select in {"pwat": {"shortName": "pwat"}, "tcdc": {"shortName": "tcc"}}.items():
        pattern = os.path.join(data_dir, f"*.{name}.*.grib2")
        if glob.glob(pattern):                      # only add what's on disk
            sim.add("weather", name, glob=pattern, select=select)
    sim.add("satellite", "ISS", tle_file="C:/data/tle/stations.txt", tle_name="ISS (ZARYA)")
    return sim
```

`gvt.run("pacific.py")` takes a module-level `simulation`, or calls
`build_simulation()`; keyword arguments are passed through
(`gvt.run("pacific.py", scale=60)`), so one file can serve several runs. A `.py`
scenario is code and runs with the app's privileges - the same trust as any script you
point Kit at.

| Format | Read with | Notes |
|---|---|---|
| `.yaml` / `.yml` | PyYAML | installed on demand; the only loader with a dependency |
| `.toml` | `tomllib` | stdlib, so it works in an air-gapped build |
| `.json` | `json` | stdlib; what `Simulation.to_mapping()` round-trips through |
| `.py` | imported as its own module | the long-term path |

## What a scenario contains

**`time`** - every field optional, and a field left out leaves the host clock alone, so
a scenario can pin the date and inherit whatever speed the operator chose.

| Key | Meaning |
|---|---|
| `start` | UTC instant: ISO 8601 (`2026-10-16T12:00:00Z`), a real datetime, or `now` |
| `scale` | simulated seconds per real second (1000 ≈ 16.7 simulated minutes a second) |
| `paused` | whether to hold the clock at `start` |
| `end` | advisory; reported, nothing stops at it yet |

This is applied to the app's **master clock** (`GvtManager`), which the sun, the weather
shells and the viewport time controls all follow - so a scenario moves everything
together. The clock is resolved lazily *by name*
(`sim_clock_module` / `sim_clock_getter`), so this extension imports nothing from the
viewer extension and the two can be enabled in either order. Against a clock that
can't be written to, the scenario still runs and the report says what it couldn't set.

**`settings`** - shared, free-form, read by dotted path. `earth_radius` (stage units) is
the one setting everything geospatial shares: `ctx.units_per_km` comes from it, so a
satellite at 420 km lands 4.2 units above a 63.71-unit globe. Each provider namespaces
its own (`weather.base_radius`, `satellite.trail_minutes`).

**`entities`** - a list (or a mapping of name → entity). `kind` picks the provider,
`name` addresses it at runtime and must be unique, `enabled: false` keeps it in the file
without building it, and everything else is the provider's own parameters.

## Entity kinds

### `weather` (aliases: `grib`) and `wind`

Drawn by `talon_defense.weather_overlay`. Params match that extension's `add()` /
`add_wind()`: `glob`, `select` (or `select_u`/`select_v`), `cmap`, `vmin`, `vmax`,
`opacity`, `opacity_ramp`, `log_scale`, `stride`, `radius`, `visible`, and for wind
`mode`, `step_deg`, `length`, `speed_ref`, `width`.

Every weather entity in a scenario shares **one** `WeatherLayers` manager - one decode
pool, one clock subscription, one panel - created on the first weather entity and closed
when the scenario stops. Scenario-wide settings live under `settings.weather`
(`base_radius`, `separation`, `unlit`, `ambient`, `material`, `hours_per_second`,
`fractional_cutout`, `panel`, ...).

### `satellite` (alias: `sat`)

A TLE propagated with SGP4 (skyfield) into earth-fixed ITRS - the same frame the sun
uses - so the orbit draws correctly over a globe that doesn't itself rotate.

| Param | Default | Meaning |
|---|---|---|
| `tle` | - | the two element-set lines (a three-line block with the name works too) |
| `tle_file` + `tle_name` | - | pick one object out of a CelesTrak/Space-Track file; the name is matched loosely, and defaults to the entity's name |
| `trail_minutes` | one orbit | span of the orbit trail, centred on now. Omit it for one full revolution (read from the TLE's mean motion); `0` draws no trail, which is what a geostationary satellite wants |
| `trail_samples` | 64 | points in the trail |
| `marker_radius` | 0.35 | stage units |
| `color` | `[0.25, 0.95, 0.55]` | or `"#33ff88"` |
| `unlit` | true | emit the colour, so it reads on the night side |

Get real element sets with `python tools/fetch_tle.py --group weather --out C:/data/tle`
(also `stations`, `gps-ops`, `geo`, `starlink`, `visual`, or `--catnr 25544` for one
object), then address objects out of the file by name. The one element set still inlined
in the examples is a real ISS TLE, so they run with nothing on disk.

### `satellite_group` (aliases: `constellation`, `tle_group`)

A catalogue file holds tens or hundreds of objects, and one entity per object is not a
scenario anyone wants to maintain. This loads a whole file as a single entity:

```yaml
  - name: weather-sats
    kind: satellite_group
    tle_file: C:/data/tle/weather.txt
    exclude: [DEB, "R/B"]        # drop debris and rocket bodies
    marker_radius: 0.3
```

| Param | Default | Meaning |
|---|---|---|
| `tle_file` | required | a TLE file; every object in it, in file order |
| `match` | - | keep only names containing any of these (a string or a list, case-insensitive) |
| `exclude` | - | drop names containing any of these; applied after `match` |
| `limit` | - | keep at most this many, after the filters |
| `color` | by orbit | one colour for every member; without it they are coloured by orbit band |
| `color_by` | `orbit` | `orbit` or `none` |
| `trail_minutes` | `0` | **no trails by default** for a group - see the cost note below |
| `trail_samples`, `marker_radius`, `unlit`, `visible` | | as for a single satellite |

Colouring by orbit band is what makes a mixed group readable: green low-earth (under 150
min), amber middle, blue geostationary (1436 min and round), magenta eccentric. Prims go
under `/World/Satellites/<group name>/`, so hiding or removing the group is one prim, and
repeated names in a catalogue get a `_2` suffix rather than colliding.

The group takes **one** clock subscription and wraps each tick's writes in **one**
`Sdf.ChangeBlock` for all its members: at 70 satellites that is one round of change
processing a frame instead of seventy.

Prims land in the session layer, never in the saved stage:

```
/World/Satellites/ISS            Scope
/World/Satellites/ISS/Body       Xform  <- translated to the current position
/World/Satellites/ISS/Body/Marker  Sphere
/World/Satellites/ISS/Trail      BasisCurves (earth-fixed, tapering to its oldest end)
```

The marker moves on every `SIMULATION_TIME_UPDATED`; the trail is rebuilt only when
simulation time has moved a twentieth of its own span (jittered per satellite by a
stable digest of its name, so satellites sharing a plane - and therefore a period -
don't all come due on the same frame). A TLE whose columns are shifted parses happily in
SGP4 and then propagates to NaN, so the element set is sanity-checked at load (one
propagation at its own epoch) rather than drawing a satellite at the centre of the earth.

**Cost, and what it scales with.** Most of a skyfield propagation is not SGP4 - it is
the astronomical setup carried on the `Time` object, which is identical for every
satellite at the same instant. So the satellites in a scenario share one `_Fleet`
resource that builds one `Time` per tick and hands it to all of them: measured 3.6x
faster than one `Time` each at 21 satellites, and the gap widens with the fleet. Trails
propagate their whole track in one vectorised call (2.7x over a loop).

Measured on a 72-object CelesTrak weather group, per frame, at `scale: 1000`:

| | ms/frame |
|---|---|
| 72 markers, no trails | 4.3 |
| 72 markers + 72 trails at 32 samples | 9.9 |
| 72 markers + 72 trails at 64 samples | 13.3 |

Markers are nearly free; **trails are the cost**, because each one re-propagates its
whole track as simulation time moves, and at `scale: 1000` a 100-minute trail comes due
several times a second. That is why a group draws none by default. Levers, in order of
effect: `trail_minutes: 0` on anything whose trail doesn't earn its keep (a
geostationary satellite's is a dot), fewer `trail_samples`, fewer satellites. Hidden
satellites still propagate, so for a big fleet remove rather than hide.

A cheaper trail is the obvious next step: keep a rolling buffer of the positions already
computed for the marker each frame instead of re-propagating a fresh track. It costs
nothing extra per frame, at the price of a trail that draws itself in rather than
appearing whole, and needs resetting whenever the clock jumps.

## Adding a kind

Registering a provider is the whole contract. Put this in any extension:

```python
import gvt

@gvt.entity("road_network", "roads")
def build_roads(entity, ctx):
    """One line of help, shown by gvt.describe()."""
    path = entity.get("path", required=True)          # errors name the entity and key
    width = entity.get("width", 0.05, cast=float)
    network = RoadNetwork(ctx.stage, path, units_per_km=ctx.units_per_km, width=width)
    return network        # torn down via close/stop/remove/destroy, or a bare callable
```

What the context gives you: `ctx.stage`, `ctx.clock` (a `SimClock`: `now()`,
`subscribe(fn)`, `scale`, `paused`), `ctx.setting("roads.simplify", 0.5)`,
`ctx.units_per_km` / `ctx.km_to_units(...)`, and `ctx.resource(key, factory)` for
anything several entities should share - that last one is how four weather entities end
up sharing a single manager.

A kind with no provider loaded is **reported and skipped**, not an error, so a scenario
can be written ahead of the extensions that implement all of it. Run with `strict=true`
(or `exts."...".strict = true`) to turn that, and any provider failure, into an error -
useful in CI.

## Settings

| Setting | Default | |
|---|---|---|
| `scenario` | `""` | path to a `.yaml`/`.toml`/`.json`/`.py` scenario; empty = Python API only |
| `autostart` | `true` | load it when the extension starts |
| `strict` | `false` | an unknown kind or a failing provider is an error |
| `clock_timeout` | `5.0` | seconds to wait for the host clock before running anyway |
| `sim_clock_module` | the viewer extension's `extension` module | resolved by name |
| `sim_clock_getter` | `get_sim_manager` | |

## Enabling it

```toml
# source/apps/talon_defense.geospatial_virtual_testbed_viewer.kit
[dependencies]
"talon_defense.gvt_simulation" = { order = 1002 }   # after the weather overlay
```

## Tests

```
pip install usd-core pyyaml skyfield pytest
pytest -q tests/test_scenario.py
```

29 tests, no Kit: the model and its error messages, all four loaders producing the same
`Simulation`, the registry (including that Kit can find the extension class where
`[[python.module]]` points it), the runner (teardown order, shared resources, a missing
provider, a failing provider, strict mode), and the satellite provider end to end - real
SGP4 propagation onto a USD stage, checking the altitude lands where it should above the
globe, that the marker follows the clock, that the trail isn't rebuilt every tick, that
the fleet computes each instant once, and that every element set shipped in the examples
has valid checksums and propagates to a real orbit. The group is covered against a
catalogue-shaped fixture: filters, duplicate names, colouring by band, one subscription
for the whole group, and a geostationary member that stays put while a LEO one crosses
the frame.

## Limits and what's next

- `time.end` is advisory: nothing stops or loops at it.
- No UI yet - no file picker, no entity list. The scenario is a setting or a call.
- `gvt.reload()` rebuilds everything; it doesn't diff the scenario against what's
  already in the scene.
- The clock adapter is duplicated in `talon_defense.weather_overlay.sim_clock`, which
  keeps that extension standalone. `gvt.clock` is the canonical copy; the overlay should
  import it once gvt is a dependency.
- `gvt` being a top-level package is deliberate (a scenario file says `import gvt`), so
  the name is reserved app-wide.
