"""Offline tests: GRIB decode, mesh winding, USD authoring, player loop (Kit stubbed).

    pip install usd-core eccodes numpy pytest
    python tests/make_test_grib.py tests/_data
    pytest -q tests/test_offline.py        (or: python tests/test_offline.py)
"""
from __future__ import annotations

import os
import sys
import time
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from make_test_grib import analytic, main as make_data  # noqa: E402

from talon_defense.weather_overlay import (GribGrid, GribSequence, OpacityRamp, Style,  # noqa: E402
                                     SyntheticSequence, build_shell_mesh, unit_vectors)

DATA = os.environ.get("GRIB_TEST_DATA", os.path.join(HERE, "_data"))


@pytest.fixture(scope="session", autouse=True)
def data():
    if not os.path.exists(os.path.join(DATA, "lambert_conus.grib2")):
        make_data(DATA)
    return DATA


def _gfs(**kw) -> GribSequence:
    return GribSequence(os.path.join(DATA, "gfs_2t_f*.grib2"), {"shortName": "2t"}, **kw)


# --------------------------------------------------------------------------- GRIB
def test_decode_full_resolution_matches_analytic():
    seq = _gfs(stride=1, max_points=None)
    assert seq.grid.shape == (721, 1440) and seq.grid.wrap_lon
    assert list(seq.hours) == [0, 3, 6, 9, 12]
    for i, h in enumerate(seq.hours):
        v = seq.load(i)
        truth = analytic(seq.grid.lats, seq.grid.lons, h).reshape(-1)
        ok = np.isfinite(v)
        assert np.abs(v[ok] - truth[ok]).max() < 0.01
        lat, lon = seq.grid.lats.reshape(-1), seq.grid.lons.reshape(-1)
        box = (lat >= 10) & (lat <= 20) & (lon >= 100) & (lon <= 120)
        assert np.array_equal(~ok, box), "missing-value bitmap must become NaN exactly in the box"
    seq.close()


@pytest.mark.parametrize("stride,rows,cols", [(2, 361, 720), (3, 241, 480), (7, 104, 206)])
def test_stride_keeps_poles_and_even_seam(stride, rows, cols):
    seq = _gfs(stride=stride)
    g = seq.grid
    assert g.shape == (rows, cols)
    assert g.lats[0, 0] == 90 and g.lats[-1, 0] == -90, "both pole rows kept"
    dlon = np.diff(np.r_[g.lons[0], g.lons[0, 0] + 360])
    assert dlon.max() <= stride * 0.25 + 1e-9
    v = seq.load(2)
    truth = analytic(g.lats, g.lons, 6).reshape(-1)
    ok = np.isfinite(v)
    assert np.abs(v[ok] - truth[ok]).max() < 0.01
    seq.close()


def test_auto_stride_under_budget():
    seq = _gfs(max_points=400_000)
    assert seq.grid.stride == 2 and seq.grid.n_points <= 400_000
    seq.close()


def test_multi_message_file_south_to_north_and_select():
    path = os.path.join(DATA, "multi_1deg_s2n.grib2")
    t2m = GribSequence(path, {"shortName": "2t", "typeOfLevel": "heightAboveGround", "level": 2})
    pwat = GribSequence(path, {"shortName": "pwat"})
    assert len(t2m) == 3 and len(pwat) == 3 and list(t2m.hours) == [0, 6, 12]
    g = t2m.grid
    assert g.lats[0, 0] == -90 and g.lats[-1, 0] == 90 and g.wrap_lon
    truth = analytic(g.lats, g.lons, 12).reshape(-1)
    assert np.abs(t2m.load(2) - truth).max() < 0.01
    with pytest.raises(LookupError):
        GribSequence(path, {"shortName": "nope"})
    t2m.close(), pwat.close()


def test_lambert_patch():
    seq = GribSequence(os.path.join(DATA, "lambert_conus.grib2"))
    g = seq.grid
    assert g.grid_type == "lambert" and g.shape == (106, 180) and not g.wrap_lon
    assert 20 < g.lats.min() < 22 and 50 < g.lats.max() < 54
    assert np.abs(seq.load(0) - 2 * g.lats.reshape(-1)).max() < 0.01
    assert (_face_facing(g, "Y") > 0).all()
    assert len(build_shell_mesh(g).face_counts) == 105 * 179  # open patch, no seam
    seq.close()


# --------------------------------------------------------------------------- mesh
def _face_facing(grid: GribGrid, up: str) -> np.ndarray:
    m = build_shell_mesh(grid, up)
    q = m.face_indices.reshape(-1, 4)
    p = m.points.astype(np.float64)
    n1 = np.cross(p[q[:, 1]] - p[q[:, 0]], p[q[:, 3]] - p[q[:, 0]])
    n2 = np.cross(p[q[:, 3]] - p[q[:, 2]], p[q[:, 1]] - p[q[:, 2]])
    n = np.where(np.linalg.norm(n1, axis=1, keepdims=True) > 1e-12, n1, n2)  # pole quads are triangles
    centre = p[q].mean(axis=1)
    return np.einsum("ij,ij->i", n, centre)


@pytest.mark.parametrize("up", ["Y", "Z"])
def test_winding_outward_both_scan_orders(up):
    for seq in (_gfs(stride=4), GribSequence(os.path.join(DATA, "multi_1deg_s2n.grib2"), {"shortName": "2t"})):
        facing = _face_facing(seq.grid, up)
        assert (facing > 0).all(), f"{(facing <= 0).sum()} faces point inward"
        rows, cols = seq.grid.shape
        m = build_shell_mesh(seq.grid, up)
        assert len(m.face_counts) == (rows - 1) * cols  # seam stitched, no gap
        assert m.face_indices.max() == rows * cols - 1
        seq.close()


def test_axes():
    v = unit_vectors(np.array([0, 0, 90]), np.array([0, 90, 0]), "Y")
    np.testing.assert_allclose(v, [[1, 0, 0], [0, 0, -1], [0, 1, 0]], atol=1e-12)
    v = unit_vectors(np.array([0, 0, 90]), np.array([0, 90, 0]), "Z")
    np.testing.assert_allclose(v, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], atol=1e-12)


# --------------------------------------------------------------------------- style
def test_style():
    s = Style(cmap="viridis", vmin=0, vmax=10, opacity=OpacityRamp(2, 8, 0.0, 0.8), missing_opacity=0.0)
    rgb, a = s.colorize(np.array([0, 5, 10, np.nan, 100], dtype=np.float32))
    assert rgb.dtype == np.float32 and rgb.shape == (5, 3)
    np.testing.assert_allclose(a, [0, 0.4, 0.8, 0, 0.8], atol=1e-6)
    np.testing.assert_allclose(rgb[4], rgb[2])  # clamped above vmax
    lin = Style(cmap="gray", vmin=0, vmax=1, linear_color=True).colorize(np.array([0.5]))[0][0, 0]
    assert abs(lin - 0.214) < 0.01  # sRGB 0.5 -> linear 0.214
    auto = Style(log_scale=True).autoscale(np.array([1e-5, 1e-4, 1e-3, 1e-2], dtype=np.float32))
    assert 1e-5 <= auto.vmin < auto.vmax <= 1e-2
    with pytest.raises(KeyError):
        Style(cmap="nope").colorize(np.zeros(3))


# --------------------------------------------------------------------------- USD
pxr = pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdGeom, UsdShade  # noqa: E402

from talon_defense.weather_overlay import GribPlayer, GribSphere  # noqa: E402


def _stage(up: str = "Y") -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, up)
    UsdGeom.Xform.Define(stage, "/World")
    return stage


@pytest.mark.parametrize("unlit", [True, False])
def test_usd_structure(unlit):
    seq = GribSequence(os.path.join(DATA, "multi_1deg_s2n.grib2"), {"shortName": "2t"})
    stage = _stage()
    sphere = GribSphere(stage, "/World/GribSphere", seq.grid, radius=250, unlit=unlit, material="preview")
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/GribSphere/Shell"))
    n = seq.grid.n_points
    assert len(mesh.GetPointsAttr().Get()) == n
    color = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("dataColor")
    alpha = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("dataOpacity")
    assert color.GetInterpolation() == "vertex" and alpha.GetInterpolation() == "vertex"
    assert mesh.GetSubdivisionSchemeAttr().Get() == "none"
    assert UsdGeom.PrimvarsAPI(mesh).GetPrimvar("doNotCastShadows").Get() is True
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(mesh.GetPrim())
    assert abs(bbox.ComputeAlignedRange().GetMax()[1] - 250) < 1e-3  # radius via xformOp:scale

    mat, _ = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
    assert mat.GetPath() == Sdf.Path("/World/GribSphere/Looks/DataShell")
    surf = mat.ComputeSurfaceSource()[0]
    assert surf.GetIdAttr().Get() == "UsdPreviewSurface"

    def src(name):
        s = surf.GetInput(name).GetConnectedSources()[0]
        return (s[0].source.GetPath().name, s[0].sourceName) if s else None

    assert src("opacity") == ("OpacityReader", "result")
    assert src("emissiveColor" if unlit else "diffuseColor") == ("ColorReader", "result")
    assert src("diffuseColor" if unlit else "emissiveColor") is None
    reader = UsdShade.Shader(stage.GetPrimAtPath("/World/GribSphere/Looks/DataShell/ColorReader"))
    assert reader.GetInput("varname").Get() == "dataColor"
    assert surf.GetInput("opacityThreshold").Get() == 0.0

    # everything lives in the session layer; the file the user saves is untouched
    assert stage.GetRootLayer().GetPrimAtPath("/World/GribSphere") is None
    assert stage.GetSessionLayer().GetPrimAtPath("/World/GribSphere/Shell") is not None

    style = Style(cmap="turbo", vmin=240, vmax=310, opacity=0.5)
    values = seq.load(1)
    sphere.set_field(values, style)
    assert sphere.writer_name == "usd (warm-up)"
    for _ in range(2):
        sphere.set_field(values, style)
    assert sphere.writer_name == "usd"  # no FSD outside Kit
    rgb, a = style.colorize(values)
    np.testing.assert_allclose(np.array(color.Get()), rgb, atol=1e-7)
    np.testing.assert_allclose(np.array(alpha.Get()), a, atol=1e-7)

    sphere.radius = 10
    assert stage.GetPrimAtPath("/World/GribSphere").GetAttribute("xformOp:scale").Get()[0] == 10
    # rebuilding at the same path is clean (re-running a script)
    GribSphere(stage, "/World/GribSphere", seq.grid, material="preview")
    sphere.remove()
    assert not stage.GetPrimAtPath("/World/GribSphere")
    seq.close()


def test_mdl_material():
    from talon_defense.weather_overlay.usd_sphere import COLOR_PRIMVAR, DATA_SHELL_MDL, OPACITY_PRIMVAR
    import os, re
    assert os.path.isfile(DATA_SHELL_MDL)
    src = open(DATA_SHELL_MDL).read()
    # primvar names in the MDL must match what the sphere writes
    assert f'data_lookup_float3("{COLOR_PRIMVAR}"' in src and f'data_lookup_float("{OPACITY_PRIMVAR}"' in src
    assert "export material DataShell(" in src and "cutout_opacity:" in src
    code = re.sub(r"//.*", "", src)
    for a, b in ("()", "[]", "{}"):
        assert code.count(a) == code.count(b), (a, b)

    seq = SyntheticSequence(n_frames=1, lat_step=10, lon_step=10)
    stage = _stage("Z")
    sphere = GribSphere(stage, "/World/S", seq.grid, emissive_intensity=500.0)
    mat, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/World/S/Shell")).ComputeBoundMaterial()
    sh = mat.ComputeSurfaceSource("mdl")[0]
    assert sh.GetImplementationSource() == "sourceAsset"
    assert sh.GetSourceAsset("mdl").path == DATA_SHELL_MDL
    assert sh.GetSourceAssetSubIdentifier("mdl") == "DataShell"
    assert sh.GetInput("unlit").Get() is True and sh.GetInput("emissive_intensity").Get() == 500.0
    for output in (mat.GetSurfaceOutput("mdl"), mat.GetDisplacementOutput("mdl"), mat.GetVolumeOutput("mdl")):
        assert output.GetConnectedSources()[0][0].source.GetPath() == sh.GetPath()
    sphere.set_emissive_intensity(2500)
    sphere.set_opacity_scale(0.5)
    assert sh.GetInput("emissive_intensity").Get() == 2500.0 and sh.GetInput("opacity_scale").Get() == 0.5

    # the night-side glow: authored, live-settable, never negative
    assert sh.GetInput("ambient").Get() == pytest.approx(50.0)
    sphere.set_ambient(120.0)
    assert sh.GetInput("ambient").Get() == pytest.approx(120.0) and sphere.ambient == pytest.approx(120.0)
    sphere.set_ambient(-3.0)
    assert sh.GetInput("ambient").Get() == 0.0
    assert "float ambient" in src and "unlit ? emissive_intensity : ambient" in src
    sphere.set_field(seq.get(0), Style(vmin=0, vmax=1, opacity=0.4))
    alpha = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/S/Shell")).GetPrimvar("dataOpacity").Get()
    assert np.allclose(np.array(alpha), 0.4)
    assert stage.GetRootLayer().GetPrimAtPath("/World/S") is None


def test_emissive_scale_only_in_unlit_mode():
    seq = SyntheticSequence(n_frames=1, lat_step=10, lon_step=10)
    style = Style(cmap="turbo", vmin=0, vmax=1, opacity=0.5)
    rgb, _ = style.colorize(seq.get(0))
    for unlit, expect in ((True, rgb * 250.0), (False, rgb)):
        stage = _stage("Z")
        sphere = GribSphere(stage, "/World/S", seq.grid, unlit=unlit, emissive_scale=250.0)
        sphere.set_field(seq.get(0), style)
        got = np.array(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/S/Shell")).GetPrimvar("dataColor").Get())
        np.testing.assert_allclose(got, expect, rtol=1e-6)


def test_fractional_cutout_on_render_products():
    from talon_defense.weather_overlay.usd_sphere import enable_fractional_cutout_opacity
    stage = _stage("Z")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        vp = stage.DefinePrim("/Render/OmniverseKit/HydraTextures/Viewport0", "RenderProduct")
        vp.CreateAttribute("omni:rtx:rendermode", Sdf.ValueTypeNames.Token).Set("RealTimePathTracing")
        vp.CreateAttribute("omni:rtx:rt:fractionalOpacity", Sdf.ValueTypeNames.Bool).Set(False)
        vp.CreateAttribute("omni:rtx:pt:fractionalCutoutOpacity", Sdf.ValueTypeNames.Bool).Set(False)
        rs = stage.DefinePrim("/Render/Settings", "RenderSettings")
        rs.CreateAttribute("omni:rtx:pt:fractionalCutoutOpacity", Sdf.ValueTypeNames.Int).Set(0)
        stage.DefinePrim("/Render/Bare", "RenderProduct")
        stage.DefinePrim("/Render/NotARenderPrim", "Scope").CreateAttribute(
            "omni:rtx:rt:fractionalOpacity", Sdf.ValueTypeNames.Bool).Set(False)
    report = enable_fractional_cutout_opacity(True, stage)
    assert vp.GetAttribute("omni:rtx:rt:fractionalOpacity").Get() is True
    assert vp.GetAttribute("omni:rtx:pt:fractionalCutoutOpacity").Get() is True
    assert rs.GetAttribute("omni:rtx:pt:fractionalCutoutOpacity").Get() == 1
    assert stage.GetPrimAtPath("/Render/NotARenderPrim").GetAttribute("omni:rtx:rt:fractionalOpacity").Get() is False
    assert not stage.GetPrimAtPath("/Render/Bare").GetAttribute("omni:rtx:rt:fractionalOpacity")
    assert len(report) == 3 and "rendermode=RealTimePathTracing" in report[0]
    assert "fractionalCutoutOpacity False->True" in report[0] and "no fractional-opacity attributes" in report[2]
    assert enable_fractional_cutout_opacity(True, stage)[0].count("True->True") == 2  # idempotent
    assert enable_fractional_cutout_opacity(True, _stage()) == []  # no /Render at all


def test_opacity_probe_builds_four_variants():
    from talon_defense.weather_overlay.diagnostics import PROBE_ROOT, opacity_probe, remove_opacity_probe
    seq = SyntheticSequence(n_frames=1, lat_step=10, lon_step=10)
    stage = _stage("Z")
    shell = GribSphere(stage, "/World/GribSphere", seq.grid, radius=64.0)
    shell.set_field(seq.get(0), Style(vmin=0, vmax=1, opacity=OpacityRamp(0.3, 0.8, 0.0, 0.85)))
    report = opacity_probe(stage)
    assert "usd shell opacity (vertex): n=" in report and "zeros=" in report
    assert "usd shell surface: MDL " in report and "(DataShell, file exists: True)" in report
    assert "unlit=True" in report and "emissive_intensity=1000.0" in report
    names = [p.GetName() for p in stage.GetPrimAtPath(PROBE_ROOT).GetChildren()]
    assert names == ["A_red_omnipbr_constant", "B_yellow_mdl_primvar_lit", "C_cyan_mdl_primvar_unlit",
                     "D_white_preview_constant"]
    positions = []
    for name in names:
        mesh = stage.GetPrimAtPath(f"{PROBE_ROOT}/{name}/Shell")
        mat, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
        if "omnipbr" in name:
            sh = mat.ComputeSurfaceSource("mdl")[0]
            assert sh.GetSourceAsset("mdl").path == "OmniPBR.mdl"
            assert sh.GetInput("enable_opacity").Get() is True and abs(sh.GetInput("opacity_constant").Get() - 0.3) < 1e-6
        elif "mdl" in name:
            sh = mat.ComputeSurfaceSource("mdl")[0]
            assert sh.GetSourceAssetSubIdentifier("mdl") == "DataShell"
            assert sh.GetInput("unlit").Get() == ("unlit" in name)
        else:
            surf = UsdShade.Shader(stage.GetPrimAtPath(f"{PROBE_ROOT}/{name}/Looks/DataShell/Surface"))
            assert surf.GetIdAttr().Get() == "UsdPreviewSurface"
            assert not surf.GetInput("opacity").GetConnectedSources()[0]
            assert abs(surf.GetInput("opacity").Get() - 0.3) < 1e-6
        alpha = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(f"{PROBE_ROOT}/{name}/Shell")).GetPrimvar("dataOpacity").Get()
        assert np.allclose(np.array(alpha), 0.3)
        xf = UsdGeom.Xformable(stage.GetPrimAtPath(f"{PROBE_ROOT}/{name}"))
        positions.append(xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())
    assert all(64 < p.GetLength() < 192 for p in positions)  # between the (fallback) camera and the globe
    assert len({tuple(round(c, 3) for c in p) for p in positions}) == 4
    assert stage.GetRootLayer().GetPrimAtPath(PROBE_ROOT) is None  # session layer only
    opacity_probe(stage)  # re-running replaces, not duplicates
    assert len(stage.GetPrimAtPath(PROBE_ROOT).GetChildren()) == 4
    remove_opacity_probe(stage)
    assert not stage.GetPrimAtPath(PROBE_ROOT)
    assert stage.GetPrimAtPath("/World/GribSphere/Shell")


def test_fabric_backend_falls_back_without_usdrt():
    seq = SyntheticSequence(n_frames=2, lat_step=5, lon_step=5)
    sphere = GribSphere(_stage("Z"), "/World/S", seq.grid, backend="fabric")
    for _ in range(3):
        sphere.set_field(seq.get(0), Style(vmin=0, vmax=1))
    assert sphere.writer_name == "usd"


def test_fabric_writer_with_fake_usdrt():
    """backend=auto + FSD on: 2 warm-up writes via USD, then usdrt Set() calls with numpy-built arrays."""
    sets = []

    class Attr:
        def __init__(self, name):
            self.name = name

        def IsValid(self):
            return True

        def Set(self, value):
            sets.append((self.name, value))

    class Prim:
        def IsValid(self):
            return True

        def GetAttribute(self, name):
            return Attr(name)

    class RtStage:
        @staticmethod
        def Attach(stage_id):
            assert isinstance(stage_id, int)
            return types.SimpleNamespace(GetPrimAtPath=lambda path: Prim())

    usdrt = types.ModuleType("usdrt")
    usdrt.Usd = types.SimpleNamespace(Stage=RtStage)
    def float_array(a):
        if a.ndim != 2:
            raise ValueError("Incompatible array dimension: 1 - FloatArray requires 2")
        return ("FloatArray", a.shape, a.dtype)

    usdrt.Vt = types.SimpleNamespace(Vec3fArray=lambda a: ("Vec3fArray", a.shape, a.dtype),
                                     FloatArray=float_array)
    carb = types.ModuleType("carb")
    carb.settings = types.ModuleType("carb.settings")
    carb.settings.get_settings = lambda: types.SimpleNamespace(
        get_as_bool=lambda key: key == "/app/useFabricSceneDelegate")
    saved = {k: sys.modules.get(k) for k in ("usdrt", "carb", "carb.settings")}
    sys.modules.update({"usdrt": usdrt, "carb": carb, "carb.settings": carb.settings})
    try:
        seq = SyntheticSequence(n_frames=2, lat_step=5, lon_step=5)
        stage = _stage()
        sphere = GribSphere(stage, "/World/S", seq.grid)
        style = Style(vmin=0, vmax=1)
        for _ in range(4):
            sphere.set_field(seq.get(1), style)
        assert sphere.writer_name == "fabric"
        n = seq.grid.n_points
        assert sets == [("primvars:dataColor", ("Vec3fArray", (n, 3), np.float32)),
                        ("primvars:dataOpacity", ("FloatArray", (n, 1), np.float32))] * 2
        usd_alpha = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/S/Shell")).GetPrimvar("dataOpacity")
        np.testing.assert_allclose(np.array(usd_alpha.Get()), style.colorize(seq.get(1))[1])  # warm-up reached USD
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_upload_timing():
    """Per-frame cost of colorize + USD write at GFS 0.25 deg and at stride 2."""
    stage = _stage()
    for stride in (1, 2):
        seq = _gfs(stride=stride, max_points=None)
        sphere = GribSphere(stage, f"/World/S{stride}", seq.grid)
        style = Style(vmin=240, vmax=310, opacity=OpacityRamp(260, 300, 0.1, 0.8))
        a, b = seq.load(0), seq.load(1)
        times = []
        for k in range(10):
            t0 = time.perf_counter()
            sphere.set_field(a + (b - a) * np.float32(k / 10), style)
            times.append(time.perf_counter() - t0)
        ms = 1000 * np.median(times)
        print(f"\n  stride {stride}: {seq.grid.n_points:,} vertices, colorize+write {ms:.1f} ms")
        assert ms < 250
        seq.close()


# --------------------------------------------------------------------------- player (Kit stubbed)
class _FakeKit:
    """Installs fake omni.kit.app / carb.eventdispatcher modules and pumps updates."""

    def __init__(self):
        self.observers = []
        self.saved = {k: sys.modules.get(k) for k in ("omni", "omni.kit", "omni.kit.app", "carb",
                                                      "carb.eventdispatcher")}
        omni, kit, app, carb, ed = (types.ModuleType(n) for n in
                                    ("omni", "omni.kit", "omni.kit.app", "carb", "carb.eventdispatcher"))
        app.GLOBAL_EVENT_UPDATE = "omni.kit.app:update"
        outer = self

        class Guard:
            def __init__(self, fn):
                self.fn = fn
                outer.observers.append(self)

            def reset(self):
                if self in outer.observers:
                    outer.observers.remove(self)

        class Dispatcher:
            def observe_event(self, observer_name, event_name, on_event, **_):
                assert event_name == app.GLOBAL_EVENT_UPDATE
                return Guard(on_event)

        ed.get_eventdispatcher = lambda: Dispatcher()
        omni.kit, kit.app, carb.eventdispatcher = kit, app, ed
        sys.modules.update({"omni": omni, "omni.kit": kit, "omni.kit.app": app, "carb": carb,
                            "carb.eventdispatcher": ed})

    def pump(self, n: int, dt: float = 1 / 60) -> None:
        for _ in range(n):
            for g in list(self.observers):
                g.fn({"dt": dt})

    def restore(self):
        for k, v in self.saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_player_interpolates_and_prefetches():
    kit = _FakeKit()
    try:
        seq = _gfs(stride=4)
        stage = _stage()
        sphere = GribSphere(stage, "/World/GribSphere", seq.grid)
        style = Style(vmin=240, vmax=310, opacity=0.6)
        uploads = []
        player = GribPlayer(sphere, seq, style, hours_per_second=6.0, max_upload_hz=None,
                            on_frame=lambda p: uploads.append(p.hours)).start()
        assert len(kit.observers) == 1 and uploads == [0.0]  # frame 0 decoded at init, shown at once
        deadline = time.time() + 20
        while player.hours < 7.5 and time.time() < deadline:
            kit.pump(1, dt=1 / 60)
            time.sleep(0.002)  # give the decode thread air, as a real frame would
        assert player.hours >= 7.5 and len(uploads) > 20
        # land exactly between f003 and f006 and check the blended colors
        while seq.get(1) is None or seq.get(2) is None:
            time.sleep(0.01)
        player.seek(4.5)
        expect_rgb, _ = style.colorize(0.5 * (seq.get(1) + seq.get(2)))
        color = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/GribSphere/Shell")).GetPrimvar("dataColor")
        np.testing.assert_allclose(np.array(color.Get()), expect_rgb, atol=1e-6)
        assert str(player.current_time) == "2026-09-22 04:30:00+00:00"
        # loops past the end
        player.seek(12.0 + 1.5)
        assert player._wrapped_hours() == pytest.approx(1.5)
        # stop releases the observer; removing the prim stops the player cleanly
        player.stop()
        assert kit.observers == []
        player.start()
        sphere.remove()
        kit.pump(3)
        assert kit.observers == [] and not player.playing
        seq.close()
    finally:
        kit.restore()


def test_weather_layers_shared_clock_and_visibility():
    """Two variables, different grids and different time ranges, on one clock."""
    import datetime as dt

    from talon_defense.weather_overlay import WeatherLayers, weather_layers

    kit = _FakeKit()
    try:
        stage = _stage("Z")
        w = WeatherLayers(stage, root="/World/Weather", base_radius=64.0, separation=0.5,
                          hours_per_second=6.0, max_upload_hz=None, fractional_cutout=False)
        assert weather_layers() is w
        pwat = w.add("pwat", os.path.join(DATA, "multi_1deg_s2n.grib2"), {"shortName": "pwat"},
                     cmap="viridis", opacity=0.5)
        late = [os.path.join(DATA, f"gfs_2t_f{h:03d}.grib2") for h in (6, 9, 12)]
        t2m = w.add("t2m", late, {"shortName": "2t"}, stride=3, cmap="coolwarm", vmin=240, vmax=310)
        for layer in (pwat, t2m):  # decode up front so render() never waits in this test
            for i in range(len(layer.sequence)):
                layer.sequence.load(i)

        # nested shells under one parent, in insertion order
        assert (pwat.sphere.radius, t2m.sphere.radius) == (64.0, 64.5)
        assert stage.GetPrimAtPath("/World/Weather/pwat/Shell")
        assert stage.GetPrimAtPath("/World/Weather/t2m/Shell")
        assert pwat.sequence.grid.shape != t2m.sequence.grid.shape  # different grids are fine
        assert pwat.sequence.grid.key != t2m.sequence.grid.key

        # one shared absolute-time axis: epoch is the earliest frame of any layer
        assert w.epoch == dt.datetime(2026, 9, 22, 0, tzinfo=dt.timezone.utc)
        assert list(pwat.hours_abs) == [0, 6, 12] and list(t2m.hours_abs) == [6, 9, 12]
        assert w.span_hours == 12

        w.start(play=False)
        assert len(kit.observers) == 1, "one update subscription for all layers"

        # at +9 h both layers show 09Z; t2m's own axis says frame 1
        w.seek(9.0)
        assert w.current_time == dt.datetime(2026, 9, 22, 9, tzinfo=dt.timezone.utc)
        grid = t2m.sequence.grid
        frame = t2m.sequence.load(1)  # its own frame 1 is +9 h on the shared axis
        truth = analytic(grid.lats, grid.lons, 9).reshape(-1)
        ok = np.isfinite(frame)  # the test files carry a missing-value box
        assert np.abs(frame[ok] - truth[ok]).max() < 0.01
        expected, _ = t2m.style.colorize(frame)
        shown = np.array(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/Weather/t2m/Shell"))
                         .GetPrimvar("dataColor").Get())
        np.testing.assert_allclose(shown, expected, atol=1e-6)

        # before its data starts, a layer holds its first frame instead of disappearing
        w.seek(0.0)
        assert t2m._last_key == (0, 0.0) and pwat._last_key == (0, 0.0)

        # hidden layers upload nothing
        t2m.set_visible(False)
        assert UsdGeom.Imageable(stage.GetPrimAtPath("/World/Weather/t2m")).ComputeVisibility() == "invisible"
        frozen = np.array(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/Weather/t2m/Shell"))
                          .GetPrimvar("dataColor").Get())
        pwat_before = np.array(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/Weather/pwat/Shell"))
                               .GetPrimvar("dataColor").Get())
        w.seek(11.0)  # not 12.0: on a 12 h span that wraps back to the start
        assert np.array_equal(np.array(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/Weather/t2m/Shell"))
                                       .GetPrimvar("dataColor").Get()), frozen)
        assert not np.array_equal(np.array(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/Weather/pwat/Shell"))
                                           .GetPrimvar("dataColor").Get()), pwat_before)

        # solo / toggle / show-all
        w.solo("t2m")
        assert w.visible_names == ["t2m"]
        assert w.toggle("pwat") is True and w.visible_names == ["pwat", "t2m"]
        w.set_all_visible(False)
        assert UsdGeom.Imageable(stage.GetPrimAtPath("/World/Weather")).ComputeVisibility() == "invisible"
        w.set_all_visible(True)

        # playing advances every layer together, and the shared span loops
        w.seek(11.9)
        w.play()
        kit.pump(6, dt=1 / 60)
        assert w.hours == pytest.approx(11.9 + 6 * 6.0 / 60)  # 6 h/s at 60 fps = 0.1 h per frame
        assert w.hours > 12 and w._wrapped_hours() == pytest.approx(0.5)

        w.remove("pwat")
        assert not stage.GetPrimAtPath("/World/Weather/pwat") and list(w.layers) == ["t2m"]
        w.close()
        assert kit.observers == [] and not stage.GetPrimAtPath("/World/Weather")
        assert weather_layers() is None
    finally:
        kit.restore()


def test_weather_layers_defaults_and_names():
    from talon_defense.weather_overlay import WeatherLayers

    kit = _FakeKit()
    try:
        stage = _stage()
        w = WeatherLayers(stage, base_radius=10.0, separation=0.25, fractional_cutout=False)
        a = w.add("demo one", None, opacity_ramp=[0.2, 0.8, 0.0, 0.9])  # synthetic field
        b = w.add("demo two", None, radius=20.0)
        c = w.add("demo three", None)
        assert stage.GetPrimAtPath("/World/Weather/demo_one/Shell")
        assert (a.sphere.radius, b.sphere.radius, c.sphere.radius) == (10.0, 20.0, 10.25)
        assert isinstance(a.style.opacity, OpacityRamp) and a.style.opacity(np.array([0.8]))[0] == 0.9
        assert a.sphere.material == "mdl" and a.sphere.unlit is True
        a.set_opacity_scale(0.4)
        shader = UsdShade.Shader(stage.GetPrimAtPath("/World/Weather/demo_one/Looks/DataShell/Surface"))
        assert shader.GetInput("opacity_scale").Get() == pytest.approx(0.4)
        w.add("demo one", None)  # re-adding replaces
        assert len(w.layers) == 3
        w.close()
    finally:
        kit.restore()


def test_vector_sequence_pairs_u_and_v():
    from talon_defense.weather_overlay.vector import VectorSequence
    from make_test_grib import wind_u, wind_v

    uv = VectorSequence(os.path.join(DATA, "wind10m_global.grib2"),
                        {"shortName": "10u"}, {"shortName": "10v"}, stride=1, max_points=None)
    assert len(uv) == 2 and list(uv.hours) == [0, 6]
    grid = uv.grid
    for i, hour in enumerate(uv.hours):
        u, v = uv.load(i)
        np.testing.assert_allclose(u, wind_u(grid.lats, grid.lons, hour).reshape(-1), atol=0.01)
        np.testing.assert_allclose(v, wind_v(grid.lats, grid.lons, hour).reshape(-1), atol=0.01)

    speed = uv.component("speed")
    assert speed.meta["units"] == "m s**-1" and len(speed) == 2 and list(speed.hours) == [0, 6]
    u, v = uv.load(1)
    np.testing.assert_allclose(speed.load(1), np.hypot(u, v), atol=1e-5)
    np.testing.assert_allclose(uv.component("u").load(0), uv.load(0)[0])

    # meteorological direction: a westerly (u > 0, v = 0) blows *from* 270 deg
    direction = uv.component("direction")
    assert direction.meta["units"] == "deg"
    straight = np.abs(v) < 0.05
    np.testing.assert_allclose(direction.load(1)[straight], 270.0, atol=0.5)
    uv.close()


def test_vector_sequence_rotates_grid_relative_components():
    """HRRR-style grids give grid-relative u/v; they must come back earth-relative."""
    from talon_defense.weather_overlay.vector import VectorSequence, cone_constant

    path = os.path.join(DATA, "wind10m_lambert.grib2")
    uv = VectorSequence(path, {"shortName": "u"}, {"shortName": "v"}, stride=1, max_points=None)
    assert uv._rotation is not None and uv._rotation.lov == 262.5
    cone = uv._rotation.cone
    assert cone == pytest.approx(np.sin(np.radians(38.5)), rel=1e-6)  # Latin1 == Latin2

    u, v = uv.load(0)                      # grid space: u = 1, v = 0 everywhere
    lons = uv.grid.lons.reshape(-1)
    rot = cone * np.radians((lons - 262.5 + 180) % 360 - 180)
    np.testing.assert_allclose(u, np.cos(rot), atol=1e-3)
    np.testing.assert_allclose(v, -np.sin(rot), atol=1e-3)
    np.testing.assert_allclose(np.hypot(u, v), 1.0, atol=1e-3)  # rotation preserves speed
    at_lov = np.abs(lons - 262.5) < 0.2
    np.testing.assert_allclose(u[at_lov], 1.0, atol=2e-3)  # no rotation on the reference meridian

    plain = VectorSequence(path, {"shortName": "u"}, {"shortName": "v"}, stride=1,
                           max_points=None, rotate_to_earth=False)
    assert plain._rotation is None
    np.testing.assert_allclose(plain.load(0)[0], 1.0, atol=1e-3)
    uv.close(), plain.close()
    assert cone_constant.__doc__


def test_wind_arrows_geometry():
    from talon_defense.weather_overlay.arrows import POINTS_PER_ARROW, WindArrows, sample_indices
    from talon_defense.weather_overlay.vector import VectorSequence

    uv = VectorSequence(os.path.join(DATA, "wind10m_global.grib2"),
                        {"shortName": "10u"}, {"shortName": "10v"}, stride=1, max_points=None)
    grid = uv.grid
    idx = sample_indices(grid, step_deg=10.0)
    lats = grid.lats.reshape(-1)[idx]
    assert 300 < len(idx) < 900                      # ~ equal-area 10 deg sample of a globe
    near_pole = np.abs(lats) > 70
    assert np.sum(near_pole) < 0.25 * len(idx), "arrows must thin out towards the poles"

    stage = _stage("Z")
    arrows = WindArrows(stage, "/World/Wind", grid, radius=64.0, step_deg=10.0, length=2.0,
                        speed_ref=20.0, layer=stage.GetSessionLayer())
    n = arrows.n_arrows
    curves = UsdGeom.BasisCurves(stage.GetPrimAtPath("/World/Wind/Arrows"))
    assert curves.GetTypeAttr().Get() == "linear"
    assert list(curves.GetCurveVertexCountsAttr().Get()) == [POINTS_PER_ARROW] * n
    assert len(curves.GetWidthsAttr().Get()) == n * POINTS_PER_ARROW
    assert curves.GetWidthsInterpolation() == "vertex"

    # pure eastward wind: every arrow points east and sits on the shell radius
    east_only = np.zeros(grid.n_points, dtype=np.float32) + 20.0
    zero = np.zeros_like(east_only)
    points, speed = arrows.geometry(east_only, zero)
    assert points.shape == (n * POINTS_PER_ARROW, 3) and np.allclose(speed, 20.0)
    tail, tip = points[0::3], points[2::3]
    centres = (tail + tip) / 2.0
    np.testing.assert_allclose(np.linalg.norm(centres, axis=1), 64.0, atol=1e-3)
    np.testing.assert_allclose(np.linalg.norm(tip - tail, axis=1), 2.0, atol=1e-3)  # full length at speed_ref
    direction = (tip - tail) / np.linalg.norm(tip - tail, axis=1)[:, None]
    lon = np.radians(grid.lons.reshape(-1)[arrows.indices])
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=-1)
    np.testing.assert_allclose(direction, east, atol=1e-3)

    # slower wind draws shorter arrows, down to the floor
    _, _ = arrows.geometry(east_only * 0.5, zero)
    half = arrows.geometry(east_only * 0.5, zero)[0]
    assert np.linalg.norm(half[2::3] - half[0::3], axis=1).max() == pytest.approx(1.0, abs=1e-3)
    calm = arrows.geometry(zero, zero)[0]  # no wind = no direction: the dart collapses
    np.testing.assert_allclose(np.linalg.norm(calm[2::3] - calm[0::3], axis=1), 0.0, atol=1e-6)

    # update writes colours per point and binds the shared data material
    style = Style(cmap="turbo", vmin=0, vmax=20, opacity=0.9)
    arrows.update(east_only, zero, style)
    primvars = UsdGeom.PrimvarsAPI(curves.GetPrim())
    colors = np.array(primvars.GetPrimvar("dataColor").Get())
    expect_rgb, expect_a = style.colorize(np.full(n, 20.0, dtype=np.float32))
    np.testing.assert_allclose(colors, np.repeat(expect_rgb, POINTS_PER_ARROW, axis=0), atol=1e-6)
    np.testing.assert_allclose(np.array(primvars.GetPrimvar("dataOpacity").Get()),
                               np.repeat(expect_a, POINTS_PER_ARROW), atol=1e-6)
    mat, _ = UsdShade.MaterialBindingAPI(curves.GetPrim()).ComputeBoundMaterial()
    assert mat.ComputeSurfaceSource("mdl")[0].GetSourceAssetSubIdentifier("mdl") == "DataShell"
    assert stage.GetRootLayer().GetPrimAtPath("/World/Wind") is None
    uv.close()


def test_add_wind_makes_shell_and_arrows_sharing_one_decode():
    from talon_defense.weather_overlay import WeatherLayers

    kit = _FakeKit()
    try:
        stage = _stage("Z")
        w = WeatherLayers(stage, base_radius=64.0, separation=0.5, fractional_cutout=False,
                          max_upload_hz=None, loop=False)  # so seek(6 h) is the end, not a wrap
        made = w.add_wind("wind10m", os.path.join(DATA, "wind10m_global.grib2"),
                          {"shortName": "10u"}, {"shortName": "10v"},
                          cmap="viridis", vmin=0, vmax=30, step_deg=10.0, stride=1)
        assert set(made) == {"speed", "arrows"} and list(w.layers) == ["wind10m", "wind10m_arrows"]
        shell, arrows = made["speed"], made["arrows"]
        assert shell.sequence.vector is arrows.sequence, "one decode feeds both"
        assert (shell.sphere.radius, arrows.arrows.radius) == (64.0, 64.5)
        assert stage.GetPrimAtPath("/World/Weather/wind10m/Shell")
        assert stage.GetPrimAtPath("/World/Weather/wind10m_arrows/Arrows")
        assert arrows.units == "m s**-1"

        for i in range(len(arrows.sequence)):
            arrows.sequence.load(i)
        w.start(play=False)
        w.seek(3.0)  # half way between the 0 h and 6 h frames
        u0, v0 = arrows.sequence.load(0)
        u1, v1 = arrows.sequence.load(1)
        # the shell blends the scalar speed between steps; the arrows blend u/v and then
        # take the magnitude, so mid-step they differ slightly (and never by much)
        expect_speed = 0.5 * (np.hypot(u0, v0) + np.hypot(u1, v1))
        assert not np.allclose(expect_speed, np.hypot(0.5 * (u0 + u1), 0.5 * (v0 + v1)))
        shown = np.array(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/Weather/wind10m/Shell"))
                         .GetPrimvar("dataColor").Get())
        np.testing.assert_allclose(shown, shell.style.colorize(expect_speed)[0], atol=1e-6)
        arrow_colors = np.array(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/Weather/wind10m_arrows/Arrows"))
                                .GetPrimvar("dataColor").Get())
        assert len(arrow_colors) == arrows.arrows.n_arrows * 3

        # on a data step both representations land on exactly the same speeds
        w.seek(6.0)
        shown = np.array(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/Weather/wind10m/Shell"))
                         .GetPrimvar("dataColor").Get())
        np.testing.assert_allclose(shown, shell.style.colorize(np.hypot(u1, v1))[0], atol=1e-6)
        np.testing.assert_allclose(arrows.arrows.geometry(u1, v1)[1],
                                   np.hypot(u1, v1).reshape(-1)[arrows.arrows.indices], atol=1e-5)

        # both behave like any other layer for the panel and toggling
        arrows.set_visible(False)
        assert UsdGeom.Imageable(stage.GetPrimAtPath("/World/Weather/wind10m_arrows")).ComputeVisibility() == "invisible"
        assert w.visible_names == ["wind10m"]
        arrows.set_opacity_scale(0.5)
        shader = UsdShade.Shader(stage.GetPrimAtPath("/World/Weather/wind10m_arrows/Looks/DataShell/Surface"))
        assert shader.GetInput("opacity_scale").Get() == pytest.approx(0.5)

        # one night-side floor for the whole overlay, shells and arrows alike
        shell_shader = UsdShade.Shader(stage.GetPrimAtPath("/World/Weather/wind10m/Looks/DataShell/Surface"))
        assert shader.GetInput("ambient").Get() == pytest.approx(50.0)
        w.set_ambient(90.0)
        assert shader.GetInput("ambient").Get() == pytest.approx(90.0)
        assert shell_shader.GetInput("ambient").Get() == pytest.approx(90.0)
        assert w.defaults["ambient"] == pytest.approx(90.0)  # layers added later inherit it

        # closing one layer must not stop the decode the other still needs
        w.remove("wind10m_arrows")
        assert arrows.sequence.u._pool is not None
        w.seek(6.0)
        assert shell.is_valid() and shell._last_key == (1, 0.0)
        w.close()
        assert arrows.sequence.u._pool is None
    finally:
        kit.restore()


class _FakeSimClock:
    """Stands in for GvtManager: a UTC datetime plus a carb-style event stream."""

    EVENT_TYPE = 4242

    def __init__(self, start):
        self.utc = start
        self.subscribers = []

        outer = self

        class Stream:
            def create_subscription_to_pop_by_type(self, event_type, fn, name=None, **_):
                assert event_type == _FakeSimClock.EVENT_TYPE
                outer.subscribers.append(fn)
                return types.SimpleNamespace(unsubscribe=lambda: outer.subscribers.remove(fn))

        self._stream = Stream()

    def get_simulation_event_stream(self):
        return self._stream

    def get_simulation_utc_datetime(self):
        return self.utc

    def advance(self, **delta):
        import datetime as dt

        self.utc += dt.timedelta(**delta)
        for fn in list(self.subscribers):
            fn(types.SimpleNamespace(type=self.EVENT_TYPE, payload={}))


def test_layers_follow_a_simulation_clock():
    import datetime as dt

    from talon_defense.weather_overlay import WeatherLayers

    kit = _FakeKit()
    try:
        stage = _stage("Z")
        # the GRIB test data is valid 2026-09-22 00Z..12Z; start the sim inside that
        sim = _FakeSimClock(dt.datetime(2026, 9, 22, 2, 0, tzinfo=dt.timezone.utc))
        w = WeatherLayers(stage, fractional_cutout=False, max_upload_hz=None,
                          clock="simulation", sim_clock=sim, sim_event_type=_FakeSimClock.EVENT_TYPE)
        assert w.loop is False and w.follows_simulation  # a sim timeline holds its ends
        layer = w.add("pwat", os.path.join(DATA, "multi_1deg_s2n.grib2"), {"shortName": "pwat"})
        for i in range(len(layer.sequence)):
            layer.sequence.load(i)

        w.start()
        assert len(kit.observers) == 0, "no app-update subscription: the sim stream drives it"
        assert len(sim.subscribers) == 1
        assert w.current_time == sim.utc                      # data time == simulation time
        assert layer._last_key == (0, 0.333)  # between the 00Z and 06Z frames (key rounds w)

        sim.advance(hours=4)                                  # 06Z: exactly on a frame
        assert w.current_time == dt.datetime(2026, 9, 22, 6, tzinfo=dt.timezone.utc)
        assert layer._last_key == (1, 0.0)

        sim.advance(hours=9)                                  # past the data: hold the last frame
        assert w.hours == pytest.approx(15.0) and layer._last_key == (2, 0.0)
        sim.advance(hours=-18)                                # before it: hold the first
        assert w.hours == pytest.approx(-3.0) and layer._last_key == (0, 0.0)

        # Pause holds the weather while the host's clock keeps running
        sim.advance(hours=12)
        assert w.hours == pytest.approx(9.0)
        w.pause()
        sim.advance(hours=3)
        assert w.hours == pytest.approx(9.0) and sim.utc.hour == 12
        w.play()
        sim.advance(hours=0)
        assert w.hours == pytest.approx(12.0)

        # an offset shifts data time against simulation time
        w.sim_offset_hours = -6.0
        sim.advance(hours=0)
        assert w.hours == pytest.approx(6.0)

        # naive datetimes from a host are treated as UTC rather than blowing up
        sim.utc = dt.datetime(2026, 9, 22, 4, 0)
        w.sim_offset_hours = 0.0
        sim.advance(hours=0)
        assert w.hours == pytest.approx(4.0)

        w.close()
        assert sim.subscribers == []
    finally:
        kit.restore()


def test_sync_to_simulation_switches_an_existing_manager():
    import datetime as dt

    from talon_defense.weather_overlay import WeatherLayers

    kit = _FakeKit()
    try:
        stage = _stage("Z")
        w = WeatherLayers(stage, fractional_cutout=False, max_upload_hz=None, hours_per_second=6.0)
        w.add("demo", None)
        w.start()
        assert len(kit.observers) == 1 and w.clock == "wall" and w.loop is True

        sim = _FakeSimClock(dt.datetime(2026, 1, 1, 5, 0, tzinfo=dt.timezone.utc))
        w.sync_to_simulation(sim, event_type=_FakeSimClock.EVENT_TYPE, offset_hours=1.0)
        assert kit.observers == [] and len(sim.subscribers) == 1  # swapped over, not doubled
        assert w.clock == "simulation" and w.loop is False and w.playing
        sim.advance(hours=0)
        assert w.hours == pytest.approx(6.0)  # epoch is 2026-01-01 00Z + 5 h + 1 h offset
        w.close()
    finally:
        kit.restore()


def test_simulation_clock_without_a_source_falls_back():
    from talon_defense.weather_overlay import WeatherLayers

    kit = _FakeKit()
    try:
        w = WeatherLayers(_stage(), fractional_cutout=False, clock="simulation")
        w.add("demo", None)
        w.start()
        assert w.clock == "wall" and len(kit.observers) == 1  # logged, then carried on
        w.close()
    finally:
        kit.restore()


def test_sim_clock_adapter_reads_every_host_spelling():
    import datetime as dt

    from talon_defense.weather_overlay.sim_clock import SimClock

    when = dt.datetime(2026, 3, 4, 5, 6, tzinfo=dt.timezone.utc)
    hosts = [
        types.SimpleNamespace(get_simulation_utc_datetime=lambda: when),
        types.SimpleNamespace(get_current_datetime=lambda: when),
        types.SimpleNamespace(utc_datetime=when),
        lambda: when,                                   # a plain callable clock
    ]
    for host in hosts:
        assert SimClock(host).now() == when, host
        assert SimClock(host)                           # truthy: a usable clock

    # a naive datetime is read as UTC instead of raising on later arithmetic
    naive = types.SimpleNamespace(utc_datetime=dt.datetime(2026, 3, 4, 5, 6))
    assert SimClock(naive).now() == when

    for empty in (None, types.SimpleNamespace(), types.SimpleNamespace(utc_datetime="soon")):
        assert SimClock(empty).now() is None and not SimClock(empty)


def test_sim_clock_adapter_writes_through_to_the_host():
    import datetime as dt

    from talon_defense.weather_overlay.sim_clock import SimClock

    class Manager:
        """The host this was written for: GvtManager's named setters."""

        def __init__(self):
            self.utc = dt.datetime(2026, 5, 1, tzinfo=dt.timezone.utc)
            self._time_scale = 1000.0
            self._paused = False

        def get_simulation_utc_datetime(self):
            return self.utc

        def set_simulation_utc_datetime(self, when):
            self.utc = when

        def get_simulation_time_scale(self):
            return self._time_scale

        def set_simulation_time_scale(self, scale):
            self._time_scale = max(0.0, float(scale))

        def is_simulation_paused(self):
            return self._paused

        def set_simulation_paused(self, paused):
            self._paused = bool(paused)

    manager = Manager()
    clock = SimClock(manager)
    assert clock.can_set_now and clock.can_set_scale and clock.can_pause

    assert clock.set_now(dt.datetime(2026, 6, 1, 12))          # naive in, UTC out
    assert manager.utc == dt.datetime(2026, 6, 1, 12, tzinfo=dt.timezone.utc)
    assert clock.shift(hours=3) and manager.utc.hour == 15

    assert clock.scale == 1000.0 and clock.describe_scale() == "16.7 min/s"
    clock.set_scale(-5)                                        # clamped, never negative time
    assert manager._time_scale == 0.0 and clock.describe_scale() == "stopped"
    clock.set_scale(2)
    assert clock.describe_scale() == "2x"
    clock.set_scale(7200)
    assert clock.describe_scale() == "2.0 h/s"

    assert clock.paused is False
    assert clock.toggle_paused() is True and manager._paused is True
    clock.set_paused(False)
    assert clock.paused is False

    # a host with the attributes but none of the setters: written directly
    plain = types.SimpleNamespace(utc_datetime=dt.datetime(2026, 5, 1, tzinfo=dt.timezone.utc),
                                  _time_scale=60.0, _sim_paused=False)
    plain_clock = SimClock(plain)
    assert plain_clock.can_set_now and plain_clock.can_set_scale and plain_clock.can_pause
    assert plain_clock.set_now(dt.datetime(2026, 5, 2, tzinfo=dt.timezone.utc))
    assert plain.utc_datetime.day == 2
    assert plain_clock.set_scale(120) and plain._time_scale == 120.0
    assert plain_clock.set_paused(True) and plain._sim_paused is True
    assert plain_clock.describe_scale() == "2.0 min/s"

    # and a read-only host reports what it can't do rather than failing
    frozen = SimClock(types.SimpleNamespace(get_current_datetime=lambda: dt.datetime(2026, 5, 1)))
    assert not frozen.can_set_now and not frozen.can_set_scale and not frozen.can_pause
    assert frozen.set_now(dt.datetime(2026, 5, 2)) is False
    assert frozen.set_scale(10) is False and frozen.set_paused(True) is False
    assert frozen.scale == 1.0 and frozen.paused is False and frozen.event_stream() is None


def test_sim_clock_adapter_drives_a_time_controller():
    """A host that keeps its clock in a sub-object (their SimulationTimeController shape)."""
    import datetime as dt

    from talon_defense.weather_overlay.sim_clock import SimClock

    calls: list[tuple] = []

    class Controller:
        _is_running = False
        _time_scale = 10.0

        def set_time(self, *args):
            calls.append(("set_time", args))

        def set_time_scale(self, scale):
            calls.append(("set_time_scale", scale))

        def play(self):
            calls.append(("play",))

        def pause(self):
            calls.append(("pause",))

    host = types.SimpleNamespace(get_current_datetime=lambda: dt.datetime(2026, 7, 8, 9, 10, 11),
                                time_controller=Controller())
    clock = SimClock(host)
    assert clock.can_set_now and clock.can_set_scale and clock.can_pause
    assert clock.scale == 10.0 and clock.paused is True       # not running == paused

    assert clock.set_now(dt.datetime(2026, 7, 9, 1, 2, 3))
    assert clock.set_scale(30) and clock.set_paused(False)
    assert calls == [("set_time", (2026, 7, 9, 1, 2, 3)), ("set_time_scale", 30.0), ("play",)]


def test_extension_autostart_layers_from_settings():
    """`layers` in extension.toml -> one shell per entry, one manager, shared clock."""
    import asyncio
    import importlib

    kit = _FakeKit()
    stage = _stage("Z")
    prefix = "/exts/talon_defense.weather_overlay"
    store = {
        f"{prefix}/radius": 64.0, f"{prefix}/layer_separation": 0.4, f"{prefix}/ui": False,
        f"{prefix}/fractional_cutout": False, f"{prefix}/hours_per_second": 12.0,
        f"{prefix}/layers": {
            "t2m": {"glob": os.path.join(DATA, "gfs_2t_f*.grib2"), "select": {"shortName": "2t"},
                    "cmap": "coolwarm", "vmin": 240.0, "vmax": 310.0, "order": 2, "stride": 4},
            "pwat": {"glob": os.path.join(DATA, "multi_1deg_s2n.grib2"),
                     "select": {"shortName": "pwat"}, "opacity_ramp": [20.0, 60.0, 0.0, 0.85],
                     "order": 1, "visible": False},
        },
    }

    class Settings:
        def get(self, key):
            return store.get(key)

        def set_bool(self, key, value):
            pass

        def get_as_bool(self, key):
            return bool(store.get(key))

    carb = sys.modules["carb"]
    carb.settings = types.ModuleType("carb.settings")
    carb.settings.get_settings = lambda: Settings()
    carb.log_info = carb.log_warn = carb.log_error = lambda msg: None
    omni = sys.modules["omni"]
    omni.ext = types.ModuleType("omni.ext")
    omni.ext.IExt = type("IExt", (), {})
    omni.usd = types.ModuleType("omni.usd")
    omni.usd.get_context = lambda: types.SimpleNamespace(get_stage=lambda: stage)

    async def next_update_async():
        await asyncio.sleep(0)

    sys.modules["omni.kit.app"].get_app = lambda: types.SimpleNamespace(next_update_async=next_update_async)
    extra = {"carb.settings": carb.settings, "omni.ext": omni.ext, "omni.usd": omni.usd}
    saved = {k: sys.modules.get(k) for k in extra}
    sys.modules.update(extra)
    try:
        from talon_defense.weather_overlay import weather_layers

        # extension.py binds `carb` at import time, so reload it under this test's stubs
        ext_mod = importlib.reload(importlib.import_module("talon_defense.weather_overlay.extension"))
        ext = ext_mod.GribSphereExtension()

        async def run():
            ext.on_startup("talon_defense.weather_overlay-0.1.0")
            await ext._task

        asyncio.run(run())
        w = weather_layers()
        assert w is not None and list(w.layers) == ["pwat", "t2m"]  # `order` decides, not the dict
        assert (w["pwat"].sphere.radius, w["t2m"].sphere.radius) == (64.0, 64.4)
        assert w.visible_names == ["t2m"] and w.hours_per_second == 12.0
        assert w["t2m"].style.vmin == 240.0 and isinstance(w["pwat"].style.opacity, OpacityRamp)
        assert w["t2m"].sequence.grid.stride == 4
        assert len(kit.observers) == 1 and w.playing
        ext.on_shutdown()
        assert weather_layers() is None and not stage.GetPrimAtPath("/World/Weather")
        assert kit.observers == []
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        kit.restore()


def test_extension_autostart_demo():
    """Extension on_startup with demo=true builds the shell and plays (Kit modules stubbed)."""
    import asyncio
    import importlib

    kit = _FakeKit()
    stage = _stage()
    store = {"/exts/talon_defense.weather_overlay/demo": True,
             "/exts/talon_defense.weather_overlay/radius": 42.0,
             "/exts/talon_defense.weather_overlay/emissive_scale": 3.0,
             "/exts/some.other_ext/demo": True}
    set_calls = {}

    class Settings:
        def get(self, key):
            return store.get(key)

        def set_bool(self, key, value):
            set_calls[key] = value

        def get_as_bool(self, key):
            return bool(store.get(key))

    carb = sys.modules["carb"]
    carb.settings = types.ModuleType("carb.settings")
    carb.settings.get_settings = lambda: Settings()
    carb.log_info = carb.log_warn = carb.log_error = lambda msg: None
    omni = sys.modules["omni"]
    omni.ext = types.ModuleType("omni.ext")
    omni.ext.IExt = type("IExt", (), {})
    omni.usd = types.ModuleType("omni.usd")
    omni.usd.get_context = lambda: types.SimpleNamespace(get_stage=lambda: stage)

    async def next_update_async():
        await asyncio.sleep(0)

    sys.modules["omni.kit.app"].get_app = lambda: types.SimpleNamespace(next_update_async=next_update_async)
    extra = {"carb.settings": carb.settings, "omni.ext": omni.ext, "omni.usd": omni.usd}
    saved = {k: sys.modules.get(k) for k in extra}
    sys.modules.update(extra)
    try:
        # extension.py binds `carb` at import time, so reload it under this test's stubs
        ext_mod = importlib.reload(importlib.import_module("talon_defense.weather_overlay.extension"))
        ext = ext_mod.GribSphereExtension()

        async def run():
            ext.on_startup("talon_defense.weather_overlay-0.1.0")
            await ext._task

        asyncio.run(run())
        from talon_defense.weather_overlay import session

        assert len(session._ACTIVE) == 1
        s = session._ACTIVE[0]
        assert s.sphere.radius == 42.0 and s.sphere.emissive_scale == 3.0
        assert s.player.playing and len(kit.observers) == 1
        assert set_calls == {k: True for k in ("/rtx/raytracing/fractionalCutoutOpacity",
                                               "/rtx/pathtracing/fractionalCutoutOpacity")}
        alpha = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/GribSphere/Shell")).GetPrimvar("dataOpacity")
        assert 0 < np.array(alpha.Get()).max() <= 0.9
        kit.pump(30)
        ext.on_shutdown()
        assert session._ACTIVE == [] and kit.observers == []
        assert not stage.GetPrimAtPath("/World/GribSphere")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        kit.restore()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
