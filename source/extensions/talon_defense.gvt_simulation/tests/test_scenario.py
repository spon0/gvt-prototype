"""Offline tests for the scenario model, loaders, registry, runner and satellite provider.

No Kit needed:  pip install usd-core pyyaml skyfield pytest  &&  pytest -q tests/

The weather provider is covered only as far as its parameter translation, since
building a shell needs the weather overlay, a stage and Kit's event machinery (that
extension's own test_offline.py covers the rest).
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import sys
import types
import zlib

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # the extension root, so `import gvt` works

import gvt  # noqa: E402
from gvt import registry  # noqa: E402

UTC = dt.timezone.utc
HAS_SKYFIELD = importlib.util.find_spec("skyfield") is not None


# ---------------------------------------------------------------------- fixtures
FAKE_EVENT_TYPE = 4242


@pytest.fixture(autouse=True)
def _fake_carb():
    """Just enough carb for SimClock.subscribe() to use a host event stream."""
    saved = sys.modules.get("carb"), sys.modules.get("carb.events")
    carb = types.ModuleType("carb")
    carb.events = types.ModuleType("carb.events")
    carb.events.type_from_string = lambda name: FAKE_EVENT_TYPE
    carb.log_info = carb.log_warn = carb.log_error = lambda msg: None
    sys.modules["carb"], sys.modules["carb.events"] = carb, carb.events
    yield
    for name, module in zip(("carb", "carb.events"), saved):
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module


@pytest.fixture(autouse=True)
def _clean_registry():
    """Each test gets the registry it asks for and nothing else."""
    saved = dict(registry._PROVIDERS)
    saved_flag = registry._BUILTINS_LOADED
    registry._PROVIDERS.clear()
    registry._BUILTINS_LOADED = True          # don't import the built-ins by accident
    yield
    registry._PROVIDERS.clear()
    registry._PROVIDERS.update(saved)
    registry._BUILTINS_LOADED = saved_flag


class FakeClock:
    """A host clock with everything, so TimeContext.apply has somewhere to land."""

    def __init__(self, now=dt.datetime(2026, 1, 1, tzinfo=UTC), scale=1.0, paused=False):
        self.utc, self._scale, self._paused = now, scale, paused
        self.subscribers = []

    def get_simulation_utc_datetime(self):
        return self.utc

    def set_simulation_utc_datetime(self, when):
        self.utc = when

    def get_simulation_time_scale(self):
        return self._scale

    def set_simulation_time_scale(self, scale):
        self._scale = float(scale)

    def is_simulation_paused(self):
        return self._paused

    def set_simulation_paused(self, paused):
        self._paused = bool(paused)

    def get_simulation_event_stream(self):
        outer = self

        class Stream:
            def create_subscription_to_pop_by_type(self, event_type, fn, name=None, **_):
                assert event_type == FAKE_EVENT_TYPE
                outer.subscribers.append(fn)
                return types.SimpleNamespace(
                    unsubscribe=lambda: outer.subscribers.remove(fn))

        return Stream()

    def advance(self, **delta):
        self.utc += dt.timedelta(**delta)
        for fn in list(self.subscribers):
            fn(types.SimpleNamespace(type=FAKE_EVENT_TYPE, payload={}))


class ReadOnlyClock:
    """A host that only tells the time - the case a scenario has to survive."""

    def __init__(self, now=dt.datetime(2026, 5, 5, tzinfo=UTC)):
        self.utc = now

    def get_current_datetime(self):
        return self.utc


def _stage(up_axis: str = "Z"):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z if up_axis == "Z" else UsdGeom.Tokens.y)
    UsdGeom.Xform.Define(stage, "/World")
    return stage


# ---------------------------------------------------------------------- the model
def test_time_context_parses_what_the_formats_hand_it():
    assert gvt.TimeContext().start is None  # nothing set == leave the clock alone

    iso = gvt.TimeContext(start="2026-10-16T12:00:00Z", scale=1000)
    assert iso.start == dt.datetime(2026, 10, 16, 12, tzinfo=UTC) and iso.scale == 1000.0

    # YAML hands over a naive datetime, TOML an aware one; both mean UTC here
    assert gvt.TimeContext(start=dt.datetime(2026, 10, 16, 12)).start == iso.start
    assert gvt.TimeContext(start=dt.datetime(2026, 10, 16, 12, tzinfo=UTC)).start == iso.start
    assert gvt.TimeContext(start="2026-10-16T08:00:00-04:00").start == iso.start  # offsets respected
    assert gvt.TimeContext(start=dt.date(2026, 10, 16)).start == dt.datetime(2026, 10, 16, tzinfo=UTC)

    now = gvt.TimeContext(start="now").start
    assert now.tzinfo is UTC and abs((now - dt.datetime.now(UTC)).total_seconds()) < 5

    span = gvt.TimeContext(start="2026-10-16T00:00:00Z", end="2026-10-17T00:00:00Z")
    assert span.span == dt.timedelta(days=1)

    with pytest.raises(gvt.ScenarioError, match="ISO 8601"):
        gvt.TimeContext(start="tomorrow afternoon")
    with pytest.raises(gvt.ScenarioError, match="before"):
        gvt.TimeContext(start="2026-10-17T00:00:00Z", end="2026-10-16T00:00:00Z")
    with pytest.raises(gvt.ScenarioError, match="negative"):
        gvt.TimeContext(scale=-5)
    with pytest.raises(gvt.ScenarioError, match="unknown key"):
        gvt.TimeContext.from_mapping({"start": "2026-01-01T00:00:00Z", "speed": 10})


def test_time_context_applies_to_a_clock_and_says_what_it_could_not_do():
    clock = FakeClock()
    notes = gvt.TimeContext(start="2026-10-16T12:00:00Z", scale=1000, paused=True).apply(
        gvt.SimClock(clock))
    assert clock.utc == dt.datetime(2026, 10, 16, 12, tzinfo=UTC)
    assert clock._scale == 1000.0 and clock._paused is True
    assert [n.split()[0] for n in notes] == ["start", "scale", "paused"]

    # only what the scenario set is touched
    clock = FakeClock(scale=42.0)
    gvt.TimeContext(start="2026-02-02T00:00:00Z").apply(gvt.SimClock(clock))
    assert clock._scale == 42.0 and clock._paused is False

    # a read-only host is reported, not an exception
    notes = gvt.TimeContext(start="2026-02-02T00:00:00Z", scale=10).apply(gvt.SimClock(ReadOnlyClock()))
    assert all("NOT set" in n for n in notes)
    assert "no host clock" in gvt.TimeContext(start="now").apply(None)[0]


def test_entity_params_and_errors():
    e = gvt.Entity("weather", "pwat", glob="*.grib2", cmap="turbo", vmax=65)
    assert (e.kind, e.name, e.enabled) == ("weather", "pwat", True)
    assert e.get("cmap") == "turbo" and e.get("vmin", 0.0) == 0.0
    assert e.get("vmax", cast=float) == 65.0
    assert e.pick("cmap", "vmax", "missing") == {"cmap": "turbo", "vmax": 65}
    assert e.unknown_params("glob", "cmap") == ["vmax"]
    assert gvt.Entity("satellite").name == "satellite"  # name defaults to the kind

    with pytest.raises(gvt.EntityError, match="'glob' is required"):
        gvt.Entity("weather", "x").get("glob", required=True)
    with pytest.raises(gvt.EntityError, match="not a valid float"):
        gvt.Entity("weather", "x", vmax="warm").get("vmax", cast=float)
    with pytest.raises(gvt.EntityError, match="'kind' is required"):
        gvt.Entity("", "nameless")

    # from_mapping: anything that isn't kind/name/enabled is a param
    e = gvt.Entity.from_mapping({"kind": "wind", "name": "w", "enabled": False, "mode": "arrows"},
                                source="s.yaml#entities[3]")
    assert e.enabled is False and e.params == {"mode": "arrows"}
    assert "s.yaml#entities[3]" in str(e)
    assert e.to_mapping() == {"kind": "wind", "name": "w", "enabled": False, "mode": "arrows"}


def test_simulation_settings_scale_and_validation():
    sim = gvt.Simulation(name="s", settings={"earth_radius": 63.71,
                                             "weather": {"base_radius": 66.0}})
    assert sim.setting("weather.base_radius") == 66.0
    assert sim.setting("weather.missing", 7) == 7 and sim.setting("nope.deep.deeper") is None
    assert sim.earth_radius == 63.71
    assert sim.units_per_km == pytest.approx(63.71 / 6371.0)
    assert gvt.Simulation().earth_radius == 63.71  # the app's default globe

    sim.add("weather", "pwat", glob="a")
    sim.add(gvt.Entity("satellite", "ISS"))
    assert len(sim) == 2 and sim["ISS"].kind == "satellite"
    assert [e.name for e in sim.of_kind("weather")] == ["pwat"]
    assert sim.validate() == []

    sim.add("wind", "pwat")  # same name as the first
    with pytest.raises(gvt.ScenarioError, match="both named 'pwat'"):
        sim.validate()

    assert "the scenario defines no entities" in gvt.Simulation().validate()
    one_off = gvt.Simulation(entities=[gvt.Entity("weather", "a", enabled=False)])
    assert one_off.active == [] and "every entity is disabled" in one_off.validate()


# ---------------------------------------------------------------------- loaders
SCENARIO_YAML = """
name: Pacific
description: a test scenario
time:
  start: 2026-10-16T12:00:00Z
  scale: 1000
settings:
  earth_radius: 63.71
  weather:
    base_radius: 66.0
entities:
  - name: pwat
    kind: weather
    glob: /data/*.pwat.*.grib2
    select: { shortName: pwat }
    opacity_ramp: [20, 60, 0.0, 0.15]
  - { name: ISS, kind: satellite, tle: ["1 x", "2 y"], trail_minutes: 90 }
  - { name: later, kind: road_network, enabled: false, path: /data/roads.shp }
"""


def _assert_pacific(sim):
    assert sim.name == "Pacific" and sim.description == "a test scenario"
    assert sim.time.start == dt.datetime(2026, 10, 16, 12, tzinfo=UTC) and sim.time.scale == 1000.0
    assert sim.setting("weather.base_radius") == 66.0
    assert [(e.kind, e.name) for e in sim] == [
        ("weather", "pwat"), ("satellite", "ISS"), ("road_network", "later")]
    assert sim["pwat"].get("select") == {"shortName": "pwat"}
    assert sim["pwat"].get("opacity_ramp") == [20, 60, 0.0, 0.15]
    assert sim["later"].enabled is False and len(sim.active) == 2


def test_every_format_produces_the_same_model(tmp_path):
    yaml_sim = gvt.loads(SCENARIO_YAML, fmt="yaml")
    _assert_pacific(yaml_sim)

    # the same thing as JSON, via a file, through load()'s dispatch
    as_json = tmp_path / "pacific.json"
    as_json.write_text(json.dumps(yaml_sim.to_mapping()))
    _assert_pacific(gvt.load(as_json))

    as_toml = tmp_path / "pacific.toml"
    as_toml.write_text("""
name = "Pacific"
description = "a test scenario"
[time]
start = 2026-10-16T12:00:00Z
scale = 1000
[settings]
earth_radius = 63.71
[settings.weather]
base_radius = 66.0
[[entities]]
name = "pwat"
kind = "weather"
glob = "/data/*.pwat.*.grib2"
select = { shortName = "pwat" }
opacity_ramp = [20, 60, 0.0, 0.15]
[[entities]]
name = "ISS"
kind = "satellite"
tle = ["1 x", "2 y"]
trail_minutes = 90
[[entities]]
name = "later"
kind = "road_network"
enabled = false
path = "/data/roads.shp"
""")
    _assert_pacific(gvt.load(as_toml))

    as_yaml = tmp_path / "pacific.yaml"
    as_yaml.write_text(SCENARIO_YAML)
    loaded = gvt.load(as_yaml)
    _assert_pacific(loaded)
    assert loaded.source == str(as_yaml)
    # a suffix-less path finds it
    assert gvt.load(tmp_path / "pacific").name == "Pacific"
    assert gvt.find(tmp_path / "nothing") is None


def test_entities_may_be_a_mapping_of_name_to_body():
    sim = gvt.loads("""
name: keyed
entities:
  pwat: { kind: weather, glob: a }
  ISS: { kind: satellite, tle: ["1", "2"] }
""")
    assert [(e.name, e.kind) for e in sim] == [("pwat", "weather"), ("ISS", "satellite")]


def test_loader_errors_name_the_file_and_the_key(tmp_path):
    with pytest.raises(gvt.ScenarioError, match="no scenario file at"):
        gvt.load(tmp_path / "absent.yaml")

    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nentities: 3\n")
    with pytest.raises(gvt.ScenarioError, match="'entities' must be a list"):
        gvt.load(bad)

    bad.write_text("name: x\nentties: []\n")  # typo in a top-level key
    with pytest.raises(gvt.ScenarioError, match=r"unknown top-level key\(s\) \['entties'\]"):
        gvt.load(bad)

    bad.write_text("- just\n- a list\n")
    with pytest.raises(gvt.ScenarioError, match="expected a mapping at the top level"):
        gvt.load(bad)

    bad.write_text("")
    with pytest.raises(gvt.ScenarioError, match="is empty"):
        gvt.load(bad)

    bad.write_text("entities:\n  - { name: x }\n")  # no kind
    with pytest.raises(gvt.EntityError, match=r"entities\[0\].*'kind' is required"):
        gvt.load(bad)

    (tmp_path / "s.ini").write_text("x=1")
    with pytest.raises(gvt.ScenarioError, match="don't know how to read"):
        gvt.load(tmp_path / "s.ini")


def test_python_scenarios_are_first_class(tmp_path):
    module = tmp_path / "scenario.py"
    module.write_text(
        "import gvt\n"
        "FIELDS = ['pwat', 'tcdc']\n"
        "def build_simulation(scale=1000.0, region='pacific'):\n"
        "    sim = gvt.Simulation(name=region, time=gvt.TimeContext(start='2026-10-16T12:00:00Z',\n"
        "                                                           scale=scale))\n"
        "    for name in FIELDS:\n"
        "        sim.add('weather', name, glob=f'/data/*.{name}.*.grib2')\n"
        "    return sim\n")
    sim = gvt.load(module)
    assert sim.name == "pacific" and sim.time.scale == 1000.0
    assert [e.name for e in sim] == ["pwat", "tcdc"] and sim.source == str(module)

    # kwargs reach the entry point, so one file can serve several runs
    assert gvt.load(module, scale=60, region="atlantic").name == "atlantic"
    assert gvt.load(module, scale=60).time.scale == 60.0

    # a module-level `simulation` wins over the builder
    module.write_text("import gvt\nsimulation = gvt.Simulation(name='direct')\n"
                      "def build_simulation():\n    return gvt.Simulation(name='builder')\n")
    assert gvt.load(module).name == "direct"

    module.write_text("import gvt\nx = 1\n")
    with pytest.raises(gvt.ScenarioError, match="no scenario found"):
        gvt.load(module)

    module.write_text("def build_simulation():\n    return {'name': 'a dict'}\n")
    with pytest.raises(gvt.ScenarioError, match="expected a gvt.Simulation"):
        gvt.load(module)

    module.write_text("raise ValueError('bad glob')\n")
    with pytest.raises(gvt.ScenarioError, match="raised ValueError: bad glob"):
        gvt.load(module)


def test_the_shipped_example_scenarios_load(tmp_path):
    """example.yaml and example.py are documentation; keep them loadable."""
    folder = os.path.join(os.path.dirname(HERE), "gvt", "scenarios")
    from_yaml = gvt.load(os.path.join(folder, "example.yaml"))
    assert from_yaml.time.start == dt.datetime(2026, 10, 16, 12, tzinfo=UTC)
    assert {e.kind for e in from_yaml} == {"weather", "wind", "satellite",
                                           "satellite_group", "road_network"}
    assert from_yaml.earth_radius == 63.71
    # one inline satellite plus a whole TLE file as a single entity
    assert [e.name for e in from_yaml.of_kind("satellite")] == ["ISS"]
    group = from_yaml.of_kind("satellite_group")[0]
    assert group.get("tle_file", required=True).endswith("weather.txt")
    assert group.get("exclude") == ["DEB", "R/B"]

    from_python = gvt.load(os.path.join(folder, "example.py"))
    assert from_python.settings["weather"]["base_radius"] == 66.0
    # Nothing is on disk on the machine running these tests, so every entity that needs
    # a file drops out and the inline ISS is what is left. That *is* the behaviour under
    # test: a scenario written in Python only adds what it can actually find.
    assert {e.kind for e in from_python} == {"satellite"}
    assert [e.name for e in from_python] == ["ISS"]

    # and with a TLE directory, the same file picks up the catalogue
    import importlib.util

    spec = importlib.util.spec_from_file_location("example_scenario",
                                                  os.path.join(folder, "example.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    catalogue_dir = tmp_path / "tle"        # not in the repo: a fixture, not a file
    catalogue_dir.mkdir()
    (catalogue_dir / "weather.txt").write_text(CATALOGUE)
    module.TLE_DIR = str(catalogue_dir)
    with_catalogue = module.build_simulation()
    assert [e.kind for e in with_catalogue] == ["satellite", "satellite_group"]
    assert with_catalogue["weather-sats"].get("exclude") == ["DEB", "R/B"]

    # leo_only() reads the elements to decide what belongs in the scene
    leo = module.leo_only(os.path.join(catalogue_dir, "weather.txt"))
    assert "NOAA 19" in leo and "METEOSAT-11" not in leo

    split = module.build_simulation(leo_trails=True)
    assert [e.name for e in split.of_kind("satellite_group")] == ["weather-leo", "weather-geo"]
    assert split["weather-leo"].get("trail_minutes") == 101


# ---------------------------------------------------------------------- registry
def test_registry_dispatches_on_kind_with_aliases():
    @gvt.entity("weather", "grib", doc="a doc line")
    def build(entity, ctx):
        return f"built {entity.name}"

    assert gvt.provider_for("weather").build is build
    assert gvt.provider_for("GRIB").build is build       # case-insensitive
    assert gvt.provider_for("satellite") is None
    assert gvt.kinds() == ["grib", "weather"]
    assert "a doc line" in gvt.describe()

    gvt.unregister("weather")                            # takes its aliases with it
    assert gvt.kinds() == []

    # re-registering is normal (hot reload), and the last one wins
    gvt.register("weather", build)
    gvt.register("weather", lambda e, c: "second")
    assert gvt.provider_for("weather").build(gvt.Entity("weather"), None) == "second"
    with pytest.raises(ValueError, match="already provided"):
        gvt.register("weather", build, replace=False)
    with pytest.raises(TypeError, match="must be callable"):
        gvt.register("roads", "not a function")


def test_builtin_providers_register_on_a_fresh_import():
    """A plain `import gvt` must end up knowing its own built-in kinds.

    Regression: `gvt/__init__.py` exported a function named `providers`, which shadowed
    the `gvt.providers` subpackage, so `from . import providers` inside the registry
    bound the function and the built-ins were never imported - silently, since nothing
    raised and the warning path was never hit.
    """
    # A genuinely fresh import, in this process: the whole package out of sys.modules
    # and back in, so nothing another test already imported can prop it up.
    saved = {name: module for name, module in sys.modules.items()
             if name == "gvt" or name.startswith("gvt.")}
    for name in saved:
        del sys.modules[name]
    try:
        fresh = importlib.import_module("gvt")
        found = fresh.kinds()
        assert {"weather", "wind", "satellite"} <= set(found), found
        assert [p.kind for p in fresh.registered()] == ["satellite", "satellite_group",
                                                        "weather", "wind"]
        assert fresh.provider_for("sat").kind == "satellite"          # aliases resolve
        assert isinstance(fresh.providers, types.ModuleType), "gvt.providers is the subpackage"
        assert not fresh.providers.missing, fresh.providers.missing
    finally:
        for name in [n for n in sys.modules if n == "gvt" or n.startswith("gvt.")]:
            del sys.modules[name]
        sys.modules.update(saved)


def test_kit_can_find_the_extension_class_where_the_manifest_points_it():
    """Kit instantiates the IExt subclasses in the module that [[python.module]] names.

    Regression: the class lived only in gvt/extension.py while the manifest names the
    `gvt` package, so Kit imported `gvt`, found no IExt, and never called on_startup -
    the extension loaded and silently did nothing. Nothing else in this suite notices,
    because every other test drives the API directly.
    """
    manifest = os.path.join(os.path.dirname(HERE), "config", "extension.toml")
    with open(manifest, "rb") as fh:
        declared = [m["name"] for m in _toml().load(fh)["python"]["module"]]
    assert declared, "extension.toml declares no [[python.module]]"

    # omni.ext is all extension.py needs at import time; stub it like Kit provides it.
    omni = types.ModuleType("omni")
    omni.ext = types.ModuleType("omni.ext")

    class IExt:
        def on_startup(self, ext_id):
            pass

        def on_shutdown(self):
            pass

    omni.ext.IExt = IExt
    omni.ext.get_extension_name = lambda ext_id: ext_id.split("-")[0]

    saved_gvt = {name: module for name, module in sys.modules.items()
                 if name == "gvt" or name.startswith("gvt.")}
    saved_omni = {name: sys.modules.get(name) for name in ("omni", "omni.ext")}
    for name in saved_gvt:
        del sys.modules[name]
    sys.modules["omni"], sys.modules["omni.ext"] = omni, omni.ext
    try:
        for name in declared:
            module = importlib.import_module(name)
            found = [obj for obj in vars(module).values()
                     if isinstance(obj, type) and issubclass(obj, IExt) and obj is not IExt]
            assert found, (f"Kit would find no omni.ext.IExt subclass in '{name}', so "
                           "on_startup would never run")
            # and it has to be callable the way Kit calls it
            instance = found[0]()
            assert callable(instance.on_startup) and callable(instance.on_shutdown)
    finally:
        for name in [n for n in sys.modules if n == "gvt" or n.startswith("gvt.")]:
            del sys.modules[name]
        sys.modules.update(saved_gvt)
        for name, module in saved_omni.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _toml():
    try:
        import tomllib

        return tomllib
    except ImportError:
        import tomli

        return tomli


# ---------------------------------------------------------------------- runner
def test_runner_builds_entities_and_tears_them_down_in_reverse():
    events: list[str] = []

    @gvt.entity("thing")
    def build_thing(entity, ctx):
        events.append(f"build {entity.name}")
        # a shared resource: created once however many entities ask for it
        ctx.resource("pool", lambda: events.append("open pool") or _Closer(events, "pool"))
        return _Closer(events, entity.name)

    sim = gvt.Simulation(name="s", time=gvt.TimeContext(start="2026-03-03T00:00:00Z", scale=10))
    sim.add("thing", "a")
    sim.add("thing", "b")
    sim.add("thing", "off", enabled=False)
    clock = FakeClock()

    runner = gvt.SimulationRunner(sim, stage="fake-stage", clock=clock).start()
    assert events == ["build a", "open pool", "build b"]
    assert [h.status for h in runner.handles] == ["built", "built", "skipped"]
    assert runner["a"].ok and runner["off"].detail == "disabled in the scenario"
    assert len(runner.objects("thing")) == 2
    assert clock.utc == dt.datetime(2026, 3, 3, tzinfo=UTC) and clock._scale == 10.0
    assert "2026-03-03" in runner.report() and "units/km" in runner.report()

    events.clear()
    runner.stop()
    # entities in reverse, then the shared resources
    assert events == ["close b", "close a", "close pool"]
    assert runner.handles == [] and not runner.started


class _Closer:
    def __init__(self, events, name):
        self.events, self.name = events, name

    def close(self):
        self.events.append(f"close {self.name}")


def test_runner_survives_a_missing_provider_and_a_failing_one():
    @gvt.entity("good")
    def build_good(entity, ctx):
        return lambda: None          # a bare callable is a valid teardown

    @gvt.entity("bad")
    def build_bad(entity, ctx):
        raise RuntimeError("no files on disk")

    sim = gvt.Simulation(name="mixed")
    sim.add("good", "g")
    sim.add("bad", "b")
    sim.add("road_network", "roads", path="x")   # written ahead of its extension

    runner = gvt.SimulationRunner(sim, stage="fake").start()
    assert [h.status for h in runner.handles] == ["built", "failed", "no provider"]
    assert "no files on disk" in runner["b"].detail
    assert [h.name for h in runner.failures] == ["b", "roads"]
    report = runner.report()
    assert "no provider for: road_network" in report and "Registered kinds: bad, good" in report
    runner.stop()

    # strict turns both into errors, for CI or a scenario that must be complete
    with pytest.raises(gvt.ScenarioError, match="nothing provides kind 'road_network'"):
        gvt.SimulationRunner(gvt.Simulation(entities=[gvt.Entity("road_network", "r")]),
                             stage="fake", strict=True).start()
    with pytest.raises(RuntimeError, match="no files on disk"):
        gvt.SimulationRunner(gvt.Simulation(entities=[gvt.Entity("bad", "b")]),
                             stage="fake", strict=True).start()


def test_build_context_gives_providers_the_scale_and_the_clock():
    seen: dict = {}

    @gvt.entity("probe")
    def build_probe(entity, ctx):
        seen["units_per_km"] = ctx.units_per_km
        seen["earth_radius"] = ctx.earth_radius
        seen["altitude_units"] = ctx.km_to_units(420.0)
        seen["setting"] = ctx.setting("probe.depth", 3)
        seen["now"] = ctx.clock.now()
        seen["has_clock"] = ctx.has_clock
        seen["stage"] = ctx.stage
        return None

    sim = gvt.Simulation(settings={"earth_radius": 63.71, "probe": {"depth": 9}})
    sim.add("probe", "p")
    gvt.SimulationRunner(sim, stage="fake", clock=FakeClock()).start()
    assert seen["earth_radius"] == 63.71
    assert seen["units_per_km"] == pytest.approx(0.01)       # 63.71 / 6371
    assert seen["altitude_units"] == pytest.approx(4.2, abs=1e-3)
    assert seen["setting"] == 9 and seen["has_clock"] and seen["stage"] == "fake"
    assert seen["now"] == dt.datetime(2026, 1, 1, tzinfo=UTC)

    # and without a clock the provider is told, rather than crashing
    seen.clear()
    gvt.SimulationRunner(sim, stage="fake").start()
    assert seen["has_clock"] is False and seen["now"] is None


def test_module_level_run_stop_and_reload(tmp_path):
    builds: list[str] = []

    @gvt.entity("thing")
    def build_thing(entity, ctx):
        builds.append(entity.name)
        return None

    scenario = tmp_path / "s.yaml"
    scenario.write_text("name: one\nentities: [{ name: a, kind: thing }]\n")
    runner = gvt.run(scenario, stage="fake", clock=FakeClock())
    assert gvt.running() is runner and builds == ["a"]

    # run() replaces what was running rather than stacking scenarios
    scenario.write_text("name: two\nentities: [{ name: b, kind: thing }]\n")
    second = gvt.reload()
    assert gvt.running() is second and second is not runner
    assert builds == ["a", "b"] and second.simulation.name == "two"

    gvt.stop()
    assert gvt.running() is None
    gvt.stop()  # idempotent

    gvt.run(gvt.Simulation(name="in memory"), stage="fake")
    with pytest.raises(gvt.ScenarioError, match="no file to reload"):
        gvt.reload()
    gvt.stop()


# ---------------------------------------------------------------------- providers
def test_weather_provider_translates_params_without_a_stage():
    """The provider's job is parameter translation; here it is, with the manager faked."""
    from gvt.providers import weather

    calls: list[tuple] = []

    class FakeLayers:
        def add(self, name, glob, select, **kwargs):
            calls.append(("add", name, glob, select, kwargs))

        def add_wind(self, name, glob, select_u, select_v, **kwargs):
            calls.append(("add_wind", name, glob, select_u, select_v, kwargs))
            return {"arrows": types.SimpleNamespace(name=f"{name}_arrows")}

        def __contains__(self, name):
            return False

    class Ctx:
        def resource(self, key, factory):
            assert key == weather.RESOURCE_KEY
            return FakeLayers()

    shell = gvt.Entity("weather", "pwat", glob="/d/*.grib2", select={"shortName": "pwat"},
                       cmap="turbo", opacity_ramp=[20, 60, 0.0, 0.15], vmax=65, bogus=1)
    weather.build_weather(shell, Ctx())
    _, name, glob, select, kwargs = calls[-1]
    assert (name, glob, select) == ("pwat", "/d/*.grib2", {"shortName": "pwat"})
    assert kwargs == {"cmap": "turbo", "opacity_ramp": [20, 60, 0.0, 0.15], "vmax": 65}
    assert "bogus" not in kwargs  # unknown params are dropped (and warned about)

    wind = gvt.Entity("wind", "wind10m", glob="/d/*.wind.grib2", select_u={"shortName": "10u"},
                      select_v={"shortName": "10v"}, mode="arrows", step_deg=0.75)
    handle = weather.build_wind(wind, Ctx())
    _, name, _glob, u, v, kwargs = calls[-1]
    assert (u, v) == ({"shortName": "10u"}, {"shortName": "10v"})
    assert kwargs == {"mode": "arrows", "step_deg": 0.75}
    assert handle.names == ("wind10m_arrows",)

    with pytest.raises(gvt.EntityError, match="'glob' is required"):
        weather.build_weather(gvt.Entity("weather", "x"), Ctx())
    with pytest.raises(gvt.EntityError, match="'select_u' is required"):
        weather.build_wind(gvt.Entity("wind", "x", glob="a"), Ctx())


# python-sgp4's sample ISS element set with its epoch moved to 2026 day 289, so the
# columns stay exactly where SGP4 reads them from.
ISS_TLE = [
    "1 25544U 98067A   26289.69339541  .00001764  00000+0  38792-4 0  9997",
    "2 25544  51.6439 211.2001 0007417  17.6667  85.6398 15.50103472202482",
]


def test_satellite_tle_reading(tmp_path):
    from gvt.providers.satellite import _read_tle

    assert _read_tle(gvt.Entity("satellite", "ISS", tle=ISS_TLE)) == ISS_TLE
    assert _read_tle(gvt.Entity("satellite", "ISS", tle=["ISS (ZARYA)"] + ISS_TLE)) == ISS_TLE
    assert _read_tle(gvt.Entity("satellite", "ISS", tle="\n".join(ISS_TLE))) == ISS_TLE

    catalog = tmp_path / "stations.txt"
    catalog.write_text("ISS (ZARYA)\n" + "\n".join(ISS_TLE) + "\nCSS (TIANHE)\n"
                       "1 48274U 21035A   26289.50000000  .00012345  00000+0  20000-3 0  9990\n"
                       "2 48274  41.4700 100.0000 0005000 100.0000 260.0000 15.61000000 20000\n")
    assert _read_tle(gvt.Entity("satellite", "ISS", tle_file=str(catalog)))[0].startswith("1 25544")
    picked = _read_tle(gvt.Entity("satellite", "tiangong", tle_file=str(catalog), tle_name="CSS"))
    assert picked[0].startswith("1 48274")

    with pytest.raises(gvt.EntityError, match="no TLE named 'nope'"):
        _read_tle(gvt.Entity("satellite", "nope", tle_file=str(catalog)))
    with pytest.raises(gvt.EntityError, match="needs 'tle'"):
        _read_tle(gvt.Entity("satellite", "x"))
    with pytest.raises(gvt.EntityError, match="cannot read tle_file"):
        _read_tle(gvt.Entity("satellite", "x", tle_file=str(tmp_path / "absent.txt")))


def test_satellite_colour_parsing():
    from gvt.providers.satellite import _color

    assert _color([0.1, 0.2, 0.3]) == (0.1, 0.2, 0.3)
    assert _color("#33ff88") == pytest.approx((0.2, 1.0, 0.533), abs=0.01)
    with pytest.raises(gvt.EntityError, match="not #rrggbb"):
        _color("green")
    with pytest.raises(gvt.EntityError, match="three components"):
        _color([1.0, 0.0])


@pytest.mark.skipif(not HAS_SKYFIELD, reason="skyfield not installed")
def test_satellite_propagation_is_in_earth_fixed_km():
    from gvt.providers.satellite import TLEPropagator

    sat = TLEPropagator(ISS_TLE, name="ISS")
    assert sat.period_minutes == pytest.approx(92.9, abs=0.5)   # mean motion 15.49 rev/day
    assert "NORAD 25544" in sat.describe()

    when = dt.datetime(2026, 10, 16, 12, tzinfo=UTC)
    x, y, z = sat.position_km(when)
    radius = (x * x + y * y + z * z) ** 0.5
    assert 6600 < radius < 6900, f"ISS should be ~400 km up, got {radius - 6371:.0f} km"

    # naive datetimes are read as UTC, not rejected
    assert sat.position_km(when.replace(tzinfo=None)) == pytest.approx((x, y, z), abs=1e-6)

    # it moves, and a whole period brings it back near where it started (earth-fixed,
    # so not exactly: the frame has rotated under it)
    later = sat.position_km(when + dt.timedelta(minutes=5))
    assert 1000 < _distance(later, (x, y, z)) < 3000, "ISS covers ~7.7 km/s"

    track = sat.track_km(when, when + dt.timedelta(minutes=10), samples=20)
    assert len(track) == 20 and track[0] == pytest.approx((x, y, z), abs=1e-6)
    steps = [_distance(a, b) for a, b in zip(track, track[1:])]
    assert max(steps) - min(steps) < 0.2 * max(steps), "samples should be evenly spaced in time"

    with pytest.raises(gvt.EntityError, match="a TLE is two lines"):
        TLEPropagator(["1 only"], name="x").position_km(when)
    # a TLE that parses but means nothing is caught at load, not drawn at NaN
    with pytest.raises(gvt.EntityError, match="SGP4 rejected the element set"):
        TLEPropagator(["1 not a tle", "2 also not"], name="x").position_km(when)
    shifted = [ISS_TLE[0], " " + ISS_TLE[1][:-1]]   # every column off by one
    with pytest.raises(gvt.EntityError, match="not an orbit|SGP4 rejected"):
        TLEPropagator(shifted, name="x").position_km(when)


#: A catalogue-shaped TLE file: a LEO imager, a geostationary one, a duplicate name
#: and a piece of debris, which is the mix a real group file has.
CATALOGUE = """NOAA 19
1 33591U 09005A   26289.50000000  .00000100  00000+0  12345-4 0  9992
2 33591  99.0000   0.0000 0012000   0.0000   0.0000 14.13000000 10008
METEOSAT-11
1 40732U 15034A   26289.50000000  .00000100  00000+0  12345-4 0  9992
2 40732   0.1000  86.0000 0002000   0.0000   0.0000  1.00270000 10001
NOAA 19
1 33592U 09005B   26289.50000000  .00000100  00000+0  12345-4 0  9993
2 33592  99.0000  10.0000 0012000   0.0000  20.0000 14.13000000 10000
SL-16 R/B
1 33593U 09005C   26289.50000000  .00000100  00000+0  12345-4 0  9994
2 33593  71.0000  30.0000 0020000   0.0000  40.0000 14.20000000 10006
COSMOS 2251 DEB
1 33594U 09005D   26289.50000000  .00000100  00000+0  12345-4 0  9995
2 33594  74.0000  50.0000 0030000   0.0000  60.0000 14.30000000 10001
"""


@pytest.mark.skipif(not HAS_SKYFIELD, reason="skyfield not installed")
def test_satellite_group_loads_a_whole_tle_file(tmp_path):
    """One entity, many satellites: the shape a real catalogue file needs."""
    from gvt.providers import satellite

    gvt.register("satellite_group", satellite.build_satellite_group)
    catalogue = tmp_path / "weather.txt"
    catalogue.write_text(CATALOGUE)

    stage = _stage("Z")
    clock = FakeClock(now=dt.datetime(2026, 10, 16, 12, tzinfo=UTC))
    sim = gvt.Simulation(name="catalogue", settings={"earth_radius": 63.71})
    sim.add("satellite_group", "weather", tle_file=str(catalogue), exclude=["DEB", "R/B"])
    runner = gvt.SimulationRunner(sim, stage=stage, clock=gvt.SimClock(clock)).start()
    handle = runner["weather"]
    assert handle.ok, handle.detail
    group = handle.obj

    # the two excluded objects are gone, the duplicate name is kept and made unique
    assert len(group) == 3 and group.names == ["NOAA 19", "METEOSAT-11", "NOAA 19"]
    assert handle.detail == "3 satellites"      # the runner reports a group's size
    assert stage.GetPrimAtPath("/World/Satellites/weather/NOAA_19")
    assert stage.GetPrimAtPath("/World/Satellites/weather/NOAA_19_2"), "duplicate names are suffixed"
    assert stage.GetPrimAtPath("/World/Satellites/weather/METEOSAT_11")

    # one subscription and one change block for the group, not one per satellite
    assert len(clock.subscribers) == 1
    assert runner._resources[satellite.FLEET_KEY].members == 0, "the group shares the fleet"

    # coloured by orbit band, which is what makes a mixed group readable
    from pxr import UsdGeom

    def colour(prim_name):
        sphere = UsdGeom.Sphere(stage.GetPrimAtPath(
            f"/World/Satellites/weather/{prim_name}/Body/Marker"))
        return tuple(round(c, 3) for c in sphere.GetDisplayColorAttr().Get()[0])

    assert colour("NOAA_19") == pytest.approx(satellite.ORBIT_COLORS["leo"], abs=1e-3)
    assert colour("METEOSAT_11") == pytest.approx(satellite.ORBIT_COLORS["geo"], abs=1e-3)

    # groups default to no trails - 70 of them is not a picture, it is a bill
    for name in ("NOAA_19", "METEOSAT_11"):
        curves = UsdGeom.BasisCurves(stage.GetPrimAtPath(f"/World/Satellites/weather/{name}/Trail"))
        assert len(curves.GetPointsAttr().Get() or []) == 0

    # they all move together on one tick
    def position(prim_name):
        body = stage.GetPrimAtPath(f"/World/Satellites/weather/{prim_name}/Body")
        return UsdGeom.Xformable(body).GetOrderedXformOps()[0].Get()

    before = {n: position(n) for n in ("NOAA_19", "METEOSAT_11")}
    clock.advance(minutes=20)
    after = {n: position(n) for n in before}
    assert (after["NOAA_19"] - before["NOAA_19"]).GetLength() > 10, "a LEO satellite covers ground"
    moved_geo = (after["METEOSAT_11"] - before["METEOSAT_11"]).GetLength()
    assert moved_geo < 1.0, "earth-fixed, so a geostationary satellite barely moves"

    group.set_visible(False)
    assert UsdGeom.Imageable(stage.GetPrimAtPath("/World/Satellites/weather")) \
        .ComputeVisibility() == "invisible"

    runner.stop()
    assert not stage.GetPrimAtPath("/World/Satellites/weather")
    assert clock.subscribers == []


@pytest.mark.skipif(not HAS_SKYFIELD, reason="skyfield not installed")
def test_satellite_group_filters_and_failures(tmp_path):
    from gvt.providers import satellite

    gvt.register("satellite_group", satellite.build_satellite_group)
    catalogue = tmp_path / "weather.txt"
    catalogue.write_text(CATALOGUE)
    stage = _stage("Z")
    clock = gvt.SimClock(FakeClock(now=dt.datetime(2026, 10, 16, 12, tzinfo=UTC)))

    def build(**params):
        sim = gvt.Simulation(settings={"earth_radius": 63.71})
        sim.add("satellite_group", "g", tle_file=str(catalogue), **params)
        return gvt.SimulationRunner(sim, stage=_stage("Z"), clock=clock).start()["g"]

    assert len(build().obj) == 5                                   # everything
    assert build(match="noaa").obj.names == ["NOAA 19", "NOAA 19"]  # a bare string works
    assert len(build(match=["noaa", "meteosat"]).obj) == 3
    assert len(build(limit=2).obj) == 2
    assert build(exclude=["noaa", "deb", "r/b"]).obj.names == ["METEOSAT-11"]
    assert len(build(match=["noaa"], limit=1).obj) == 1             # match, then limit

    # a flat colour overrides colouring by band, for every member
    from pxr import UsdGeom

    group = build(color=[1.0, 0.0, 0.0]).obj
    for follower in group.followers:
        sphere = UsdGeom.Sphere(group.stage.GetPrimAtPath(follower.marker.marker_path))
        assert tuple(sphere.GetDisplayColorAttr().Get()[0]) == pytest.approx((1.0, 0.0, 0.0))

    # filters that leave nothing, and a file that isn't one
    sim = gvt.Simulation()
    sim.add("satellite_group", "empty", tle_file=str(catalogue), match="starlink")
    with pytest.raises(gvt.ScenarioError, match="nothing left in"):
        gvt.SimulationRunner(sim, stage=stage, clock=clock, strict=True).start()

    junk = tmp_path / "junk.txt"
    junk.write_text("this is not a TLE file\nnor is this\n")
    sim = gvt.Simulation()
    sim.add("satellite_group", "junk", tle_file=str(junk))
    with pytest.raises(gvt.EntityError, match="no element sets found"):
        gvt.SimulationRunner(sim, stage=stage, clock=clock, strict=True).start()

    sim = gvt.Simulation()
    sim.add("satellite_group", "absent", tle_file=str(tmp_path / "nope.txt"))
    with pytest.raises(gvt.EntityError, match="cannot read tle_file"):
        gvt.SimulationRunner(sim, stage=stage, clock=clock, strict=True).start()


def test_orbit_classification():
    from gvt.providers.satellite import _eccentricity, classify_orbit

    assert classify_orbit(101.0, 0.001) == "leo"
    assert classify_orbit(718.0, 0.001) == "meo"
    assert classify_orbit(1436.0, 0.0002) == "geo"
    assert classify_orbit(718.0, 0.74) == "heo"      # eccentricity wins over period
    assert classify_orbit(0.0, 0.0) == "meo"         # unknown period, don't guess
    assert _eccentricity("2 33591  99.0000   0.0000 0012000   0.0000   0.0000 14.13") \
        == pytest.approx(0.0012)
    assert _eccentricity("2 90017  63.4000   0.0000 7400000 270.0000") == pytest.approx(0.74)
    assert _eccentricity("too short") == 0.0


def test_reading_a_tle_file_handles_the_shapes_catalogues_come_in(tmp_path):
    from gvt.providers.satellite import read_tle_file

    catalogue = tmp_path / "c.txt"
    catalogue.write_text(CATALOGUE)
    objects = read_tle_file(catalogue)
    assert len(objects) == 5
    assert [o[0] for o in objects][:2] == ["NOAA 19", "METEOSAT-11"]
    assert all(o[1].startswith("1 ") and o[2].startswith("2 ") for o in objects)

    # no name lines: fall back to the catalogue number
    bare = tmp_path / "bare.txt"
    bare.write_text("\n".join(CATALOGUE.splitlines()[1:3]))
    assert read_tle_file(bare)[0][0] == "NORAD 33591"

    # blank lines and trailing whitespace are survivable
    messy = tmp_path / "messy.txt"
    messy.write_text("\n\n" + CATALOGUE.replace("\n", "   \n") + "\n\n")
    assert len(read_tle_file(messy)) == 5


def _checksum_ok(line: str) -> bool:
    """TLE line checksum: digits summed mod 10, '-' counting as 1, in column 69."""
    total = sum(int(c) if c.isdigit() else 1 if c == "-" else 0 for c in line[:68])
    return len(line) == 69 and str(total % 10) == line[68]


@pytest.mark.skipif(not HAS_SKYFIELD, reason="skyfield not installed")
def test_every_element_set_in_the_examples_is_well_formed():
    """The examples ship 21 element sets; all of them must be valid and propagate.

    Regression: re-epoching a sample TLE by hand left line 1's checksum stale, which
    SGP4 happily ignores but any real TLE tool flags. The column layout matters more -
    a space in the wrong place propagates to NaN rather than erroring - so each one is
    also run through the provider.
    """
    from gvt.providers.satellite import TLEPropagator, _read_tle

    folder = os.path.join(os.path.dirname(HERE), "gvt", "scenarios")
    checked = 0
    for scenario in ("example.yaml", "example.py"):
        simulation = gvt.load(os.path.join(folder, scenario))
        inline = [e for e in simulation.of_kind("satellite") if e.get("tle")]
        assert inline, f"{scenario} ships no inline element set"
        for entity in inline:
            lines = _read_tle(entity)
            assert len(lines) == 2, entity.name
            for i, line in enumerate(lines, start=1):
                assert _checksum_ok(line), f"{scenario} {entity.name} line {i}: {line!r}"
            # and it has to be a real orbit at the scenario's own start time
            position = TLEPropagator(lines, name=entity.name).position_km(
                simulation.time.start or dt.datetime(2026, 10, 16, 12, tzinfo=UTC))
            radius = _distance(position, (0.0, 0.0, 0.0))
            assert 6500 < radius < 500_000, f"{entity.name} at radius {radius:,.0f} km"
            checked += 1
    assert checked == 2, "the ISS element set, in both example files"

    # and the two files agree on it, so editing one can't silently fork the scene
    def inline_tles(scenario):
        return {e.name: _read_tle(e) for e in
                gvt.load(os.path.join(folder, scenario)).of_kind("satellite") if e.get("tle")}

    assert inline_tles("example.yaml") == inline_tles("example.py")


@pytest.mark.skipif(not HAS_SKYFIELD, reason="skyfield not installed")
def test_the_fleet_is_shared_so_one_instant_is_computed_once():
    """Every satellite propagates against one Time per tick, not one Time each.

    Most of a skyfield propagation is the astronomical setup carried on the Time object,
    which is identical for every satellite at the same instant - measured 3.6x at 21
    satellites. If this regresses, a constellation gets expensive quietly.
    """
    from gvt.providers import satellite

    gvt.register("satellite", satellite.build_satellite)
    stage = _stage("Z")
    clock = FakeClock(now=dt.datetime(2026, 10, 16, 12, tzinfo=UTC))

    sim = gvt.Simulation(name="fleet", settings={"earth_radius": 63.71})
    for i in range(5):
        sim.add("satellite", f"sat{i}", tle=ISS_TLE, trail_minutes=0)
    runner = gvt.SimulationRunner(sim, stage=stage, clock=gvt.SimClock(clock)).start()
    assert all(h.ok for h in runner.handles), [h.detail for h in runner.handles]

    fleet = runner._resources[satellite.FLEET_KEY]
    assert fleet.members == 5, "all five share one fleet resource"
    assert runner._resource_order == [satellite.FLEET_KEY]

    # one Time object serves the whole tick, and it is replaced when time moves
    times = []
    real_time = fleet.time

    def spy(when):
        built = real_time(when)
        times.append(id(built))
        return built

    fleet.time = spy
    clock.advance(seconds=30)
    assert len(times) == 5 and len(set(times)) == 1, "five satellites, one Time"
    clock.advance(seconds=30)
    assert len(set(times)) == 2, "a new instant gets a new Time"

    runner.stop()
    assert not stage.GetPrimAtPath("/World/Satellites").GetChildren()


@pytest.mark.skipif(not HAS_SKYFIELD, reason="skyfield not installed")
def test_a_vectorised_track_matches_propagating_point_by_point():
    """track_km does one vectorised call; it must agree with the per-point answer."""
    from gvt.providers.satellite import TLEPropagator

    sat = TLEPropagator(ISS_TLE, name="ISS")
    start = dt.datetime(2026, 10, 16, 12, tzinfo=UTC)
    end = start + dt.timedelta(minutes=90)
    samples = 24
    track = sat.track_km(start, end, samples)

    step = (end - start).total_seconds() / (samples - 1)
    for i, point in enumerate(track):
        expected = sat.position_km(start + dt.timedelta(seconds=step * i))
        # millimetres, i.e. the same computation by a different route
        assert _distance(point, expected) < 1e-6, i


@pytest.mark.skipif(not HAS_SKYFIELD, reason="skyfield not installed")
def test_trail_minutes_unset_means_one_orbit_and_zero_means_none():
    from gvt.providers import satellite

    gvt.register("satellite", satellite.build_satellite)
    stage = _stage("Z")
    clock = gvt.SimClock(FakeClock(now=dt.datetime(2026, 10, 16, 12, tzinfo=UTC)))

    sim = gvt.Simulation(settings={"earth_radius": 63.71})
    sim.add("satellite", "orbit", tle=ISS_TLE)                     # unset
    sim.add("satellite", "none", tle=ISS_TLE, trail_minutes=0)     # explicitly off
    sim.add("satellite", "span", tle=ISS_TLE, trail_minutes=30)
    runner = gvt.SimulationRunner(sim, stage=stage, clock=clock).start()

    followers = {h.name: h.obj for h in runner.handles}
    assert followers["orbit"].trail_minutes == pytest.approx(92.9, abs=0.5)  # from the TLE
    assert followers["none"].trail_minutes == 0.0
    assert followers["span"].trail_minutes == 30.0

    def trail_points(name):
        from pxr import UsdGeom

        curves = UsdGeom.BasisCurves(stage.GetPrimAtPath(f"/World/Satellites/{name}/Trail"))
        return len(curves.GetPointsAttr().Get() or [])

    assert trail_points("orbit") > 1 and trail_points("span") > 1
    assert trail_points("none") == 0, "trail_minutes: 0 draws nothing"
    runner.stop()


def _distance(a, b) -> float:
    return sum((p - q) ** 2 for p, q in zip(a, b)) ** 0.5


@pytest.mark.skipif(not HAS_SKYFIELD, reason="skyfield not installed")
def test_satellite_entity_end_to_end_on_a_stage():
    """The real provider, on a real stage, following a clock: prims, scale and movement."""
    from pxr import Gf, UsdGeom

    from gvt.providers import satellite

    # The registry fixture emptied it, and an already-imported module does not re-run
    # its decorators, so put this one back explicitly.
    gvt.register("satellite", satellite.build_satellite)

    stage = _stage("Z")
    clock = FakeClock(now=dt.datetime(2026, 10, 16, 12, tzinfo=UTC))
    clock_adapter = gvt.SimClock(clock)
    clock.subscribers = []

    sim = gvt.Simulation(name="orbit", settings={"earth_radius": 63.71})
    sim.add("satellite", "ISS", tle=ISS_TLE, trail_minutes=90, trail_samples=24,
            color=[0.3, 1.0, 0.5], marker_radius=0.4)
    runner = gvt.SimulationRunner(sim, stage=stage, clock=clock_adapter).start()
    assert runner["ISS"].ok, runner["ISS"].detail

    body = stage.GetPrimAtPath("/World/Satellites/ISS/Body")
    marker = UsdGeom.Sphere(stage.GetPrimAtPath("/World/Satellites/ISS/Body/Marker"))
    trail = UsdGeom.BasisCurves(stage.GetPrimAtPath("/World/Satellites/ISS/Trail"))
    assert body and marker and trail
    assert marker.GetRadiusAttr().Get() == pytest.approx(0.4)
    assert trail.GetTypeAttr().Get() == "linear"

    # authored into the session layer only - never into the user's stage
    assert stage.GetRootLayer().GetPrimAtPath("/World/Satellites/ISS") is None
    assert stage.GetSessionLayer().GetPrimAtPath("/World/Satellites/ISS") is not None

    # the marker sits just above a 63.71-unit globe (ISS is ~420 km up -> ~4.2 units)
    def body_position() -> Gf.Vec3d:
        return UsdGeom.Xformable(body).GetOrderedXformOps()[0].Get()

    first = body_position()
    altitude = first.GetLength() - 63.71
    assert 3.5 < altitude < 5.0, f"expected ~4.2 units of altitude, got {altitude:.2f}"

    # one trail, evenly sampled, tapering to its oldest end
    counts = trail.GetCurveVertexCountsAttr().Get()
    widths = trail.GetWidthsAttr().Get()
    assert list(counts) == [24] and len(trail.GetPointsAttr().Get()) == 24
    assert widths[0] < widths[-1]

    # it follows the clock
    clock.advance(minutes=5)
    moved = (body_position() - first).GetLength()
    assert 10 < moved < 40, f"ISS should cross ~23 units in 5 min, moved {moved:.1f}"

    # The trail is not rebuilt on every tick: a 90 min trail comes due roughly every
    # 4.5 min of simulation time, jittered per satellite by up to a quarter either way,
    # so stay well clear of that band from both sides.
    points_before = list(trail.GetPointsAttr().Get())
    clock.advance(seconds=20)
    assert list(trail.GetPointsAttr().Get()) == points_before, "rebuilt far too eagerly"
    clock.advance(minutes=15)
    assert list(trail.GetPointsAttr().Get()) != points_before, "never rebuilt"

    # the jitter is stable across processes, or a scenario would not replay the same way
    phase = runner["ISS"].obj._phase
    assert 0.0 <= phase < 1.0
    assert phase == pytest.approx((zlib.crc32(b"ISS") % 1000) / 1000.0)

    runner["ISS"].obj.set_visible(False)
    assert UsdGeom.Imageable(stage.GetPrimAtPath("/World/Satellites/ISS")).ComputeVisibility() \
        == "invisible"

    runner.stop()
    assert not stage.GetPrimAtPath("/World/Satellites/ISS")
    assert clock.subscribers == [], "the clock subscription is released on teardown"
