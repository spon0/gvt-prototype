"""The Kit extension: find the host clock, load the configured scenario, expose the API.

Enabling this extension does nothing visible on its own. Point it at a scenario file -
in the app's ``.kit``, in this extension's ``extension.toml``, or from the Script
Editor - and it applies that scenario's time context to the app's master clock and
builds its entities:

    [settings]
    exts."talon_defense.gvt_simulation".scenario = "C:/scenarios/pacific.yaml"

    # or, live:
    import gvt; gvt.run("C:/scenarios/pacific.yaml")

The host clock is resolved lazily *by name* (``sim_clock_module``/``sim_clock_getter``)
rather than imported, so this extension does not depend on the viewer extension and the
two can be enabled in either order.
"""
from __future__ import annotations

import asyncio
from typing import Any

import omni.ext

from . import run as _run
from . import stop as _stop
from ._log import error, info, warn
from .loaders import find
from .registry import describe
from .clock import SimClock

#: Defaults for the host clock lookup - the GVT viewer extension's master clock.
DEFAULT_CLOCK_MODULE = "talon_defense.geospatial_virtual_testbed_viewer_ext.extension"
DEFAULT_CLOCK_GETTER = "get_sim_manager"

_INSTANCE: "GvtSimulationExtension | None" = None


def host_clock() -> Any:
    """The host simulation clock this extension resolved, or None.

    ``gvt.run()`` falls back to this when no clock is passed, which is what makes
    ``import gvt; gvt.run("scenario.yaml")`` work from the Script Editor with no
    further ceremony.
    """
    return _INSTANCE.clock_host if _INSTANCE is not None else None


def extension() -> "GvtSimulationExtension | None":
    return _INSTANCE


class GvtSimulationExtension(omni.ext.IExt):
    """Settings-driven scenario autoload, and the home of the resolved host clock."""

    def on_startup(self, ext_id: str) -> None:
        global _INSTANCE
        _INSTANCE = self

        self._task: asyncio.Task | None = None
        self._settings_prefix = _settings_prefix(ext_id)
        self.clock_host: Any = None
        info(f"entity providers available:\n{describe()}")

        get = _setting_reader(self._settings_prefix)
        self.clock_host = _resolve_clock(get)
        scenario = get("scenario", "") or ""
        if not scenario:
            info("no scenario configured; run one with gvt.run(path)")
            return
        if not bool(get("autostart", True)):
            info(f"scenario '{scenario}' configured but autostart is off")
            return
        self._task = asyncio.ensure_future(self._autostart(scenario, get))

    def on_shutdown(self) -> None:
        global _INSTANCE
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None
        try:
            _stop()
        except Exception as exc:  # noqa: BLE001 - shutdown must not raise
            warn(f"stopping the scenario failed: {type(exc).__name__}: {exc}")
        self.clock_host = None
        _INSTANCE = None

    # ------------------------------------------------------------------ autostart
    async def _autostart(self, scenario: str, get: Any) -> None:
        """Wait for a stage (and optionally the clock), then run the scenario."""
        warn("Made it to _autostart!")
        try:
            stage = await _wait_for_stage()
            if stage is None:
                warn(f"no stage opened; scenario '{scenario}' not run")
                return
            # The viewer extension may still be starting up; its clock is what the
            # scenario's time context is applied to, so it is worth a short wait.
            if self.clock_host is None:
                self.clock_host = await _wait_for_clock(get, seconds=float(get("clock_timeout", 5.0)))
            if find(scenario) is None:
                warn(f"scenario file not found: {scenario}")
                return
            runner = _run(scenario, stage=stage, clock=self.clock_host,
                          strict=bool(get("strict", False)))
            info(f"scenario started:\n{runner.report()}")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - report, don't break app startup
            error(f"scenario '{scenario}' failed to start: {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------- internals
def _settings_prefix(ext_id: str) -> str:
    try:
        name = omni.ext.get_extension_name(ext_id)
    except Exception:  # noqa: BLE001 - older Kit, or an odd id
        name = ext_id.split("-")[0]
    return f"/exts/{name}"


def _setting_reader(prefix: str) -> Any:
    import carb.settings

    settings = carb.settings.get_settings()

    def get(key: str, default: Any = None) -> Any:
        value = settings.get(f"{prefix}/{key}")
        return default if value is None or value == "" else value

    return get


def _resolve_clock(get: Any) -> Any:
    """Import the host clock provider by name. Never raises - a scenario can run without it."""
    module_name = get("sim_clock_module", DEFAULT_CLOCK_MODULE)
    getter_name = get("sim_clock_getter", DEFAULT_CLOCK_GETTER)
    if not module_name:
        return None
    try:
        import importlib

        module = importlib.import_module(str(module_name))
        getter = getattr(module, str(getter_name), None)
        host = getter() if callable(getter) else getter
    except Exception as exc:  # noqa: BLE001
        info(f"host clock {module_name}.{getter_name} not available yet ({type(exc).__name__}: {exc})")
        return None
    if host is None:
        return None
    if not SimClock(host):
        warn(f"{module_name}.{getter_name} returned {type(host).__name__}, which exposes no "
             "readable simulation time; ignoring it")
        return None
    info(f"following the host clock from {module_name}.{getter_name}")
    return host


async def _wait_for_stage(tries: int = 5000) -> Any:
    """The stage, once Kit has finished opening it.

    It exists a while before that, but what is added while it is still opening may never
    be rendered: the prims are there, visible and updating, yet nothing shows.
    """
    import omni.kit.app
    import omni.usd

    app = omni.kit.app.get_app()
    for _ in range(tries):
        context = omni.usd.get_context()
        if context.get_stage_state() == omni.usd.StageState.OPENED:
            return context.get_stage()
        await app.next_update_async()
    return None


async def _wait_for_clock(get: Any, *, seconds: float = 5.0) -> Any:
    import omni.kit.app

    app = omni.kit.app.get_app()
    for _ in range(max(1, int(seconds * 60))):
        host = _resolve_clock(get)
        if host is not None:
            return host
        await app.next_update_async()
    warn("no host simulation clock found; the scenario's time context will not be applied")
    return None
