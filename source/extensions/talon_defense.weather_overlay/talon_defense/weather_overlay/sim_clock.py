"""Adapter for a host application's simulation clock.

The weather layers follow a clock they don't own. This wraps whatever the host
exposes so the rest of the package (and any UI) can read and drive it without
knowing the host's spelling:

    read   now()            get_simulation_utc_datetime() / get_current_datetime() / utc_datetime
                            / the object itself if it is callable
    speed  scale            get_simulation_time_scale() / _time_scale / time_controller
    run    paused           is_simulation_paused() / _sim_paused / time_controller.play|pause
    set    set_now(when)    set_simulation_utc_datetime() / utc_datetime / set_time(y, m, d, ...)
    tick   event_stream()   get_simulation_event_stream()

Anything missing simply reports as unsupported (``can_*``), so a panel can grey
out what the host doesn't offer instead of failing.
"""
from __future__ import annotations

import datetime as _dt
from typing import Any

UTC = _dt.timezone.utc


def as_utc(value: _dt.datetime) -> _dt.datetime:
    """Treat a naive datetime as UTC rather than raising on arithmetic."""
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


class SimClock:
    """Read/write view of a host simulation clock. Cheap: make one per use."""

    def __init__(self, host: Any):
        self.host = host

    def __bool__(self) -> bool:
        return self.host is not None and self.now() is not None

    # ---------------------------------------------------------------- time
    def now(self) -> _dt.datetime | None:
        host = self.host
        if host is None:
            return None
        for name in ("get_simulation_utc_datetime", "get_current_datetime", "utc_datetime"):
            value = getattr(host, name, None)
            if value is not None:
                value = value() if callable(value) else value
                break
        else:
            value = host() if callable(host) else None
        return as_utc(value) if isinstance(value, _dt.datetime) else None

    @property
    def can_set_now(self) -> bool:
        return (callable(getattr(self.host, "set_simulation_utc_datetime", None))
                or isinstance(getattr(self.host, "utc_datetime", None), _dt.datetime)
                or callable(getattr(getattr(self.host, "time_controller", None), "set_time", None)))

    def set_now(self, when: _dt.datetime) -> bool:
        when = as_utc(when)
        setter = getattr(self.host, "set_simulation_utc_datetime", None)
        if callable(setter):
            setter(when)
            return True
        if isinstance(getattr(self.host, "utc_datetime", None), _dt.datetime):
            self.host.utc_datetime = when
            self._push()
            return True
        controller = getattr(self.host, "time_controller", None)
        if callable(getattr(controller, "set_time", None)):
            controller.set_time(when.year, when.month, when.day, when.hour, when.minute, when.second)
            return True
        return False

    def shift(self, **delta: float) -> bool:
        """Jump the clock by a timedelta, e.g. ``shift(hours=1)``."""
        now = self.now()
        return False if now is None else self.set_now(now + _dt.timedelta(**delta))

    # ---------------------------------------------------------------- speed
    @property
    def can_set_scale(self) -> bool:
        return (callable(getattr(self.host, "set_simulation_time_scale", None))
                or isinstance(getattr(self.host, "_time_scale", None), (int, float))
                or callable(getattr(getattr(self.host, "time_controller", None), "set_time_scale", None)))

    @property
    def scale(self) -> float:
        getter = getattr(self.host, "get_simulation_time_scale", None)
        if callable(getter):
            return float(getter())
        value = getattr(self.host, "_time_scale", None)
        if isinstance(value, (int, float)):
            return float(value)
        controller = getattr(self.host, "time_controller", None)
        value = getattr(controller, "_time_scale", None)
        return float(value) if isinstance(value, (int, float)) else 1.0

    def set_scale(self, scale: float) -> bool:
        scale = max(0.0, float(scale))
        setter = getattr(self.host, "set_simulation_time_scale", None)
        if callable(setter):
            setter(scale)
            return True
        if isinstance(getattr(self.host, "_time_scale", None), (int, float)):
            self.host._time_scale = scale
            return True
        controller = getattr(self.host, "time_controller", None)
        if callable(getattr(controller, "set_time_scale", None)):
            controller.set_time_scale(scale)
            return True
        return False

    # ---------------------------------------------------------------- run state
    @property
    def can_pause(self) -> bool:
        host, controller = self.host, getattr(self.host, "time_controller", None)
        return (callable(getattr(host, "set_simulation_paused", None))
                or isinstance(getattr(host, "_sim_paused", None), bool)
                or (callable(getattr(controller, "play", None))
                    and callable(getattr(controller, "pause", None))))

    @property
    def paused(self) -> bool:
        getter = getattr(self.host, "is_simulation_paused", None)
        if callable(getter):
            return bool(getter())
        value = getattr(self.host, "_sim_paused", None)
        if isinstance(value, bool):
            return value
        running = getattr(getattr(self.host, "time_controller", None), "_is_running", None)
        return (not running) if isinstance(running, bool) else False

    def set_paused(self, paused: bool) -> bool:
        paused = bool(paused)
        setter = getattr(self.host, "set_simulation_paused", None)
        if callable(setter):
            setter(paused)
            return True
        if isinstance(getattr(self.host, "_sim_paused", None), bool):
            self.host._sim_paused = paused
            return True
        controller = getattr(self.host, "time_controller", None)
        if callable(getattr(controller, "pause", None)) and callable(getattr(controller, "play", None)):
            controller.pause() if paused else controller.play()
            return True
        return False

    def toggle_paused(self) -> bool:
        self.set_paused(not self.paused)
        return self.paused

    # ---------------------------------------------------------------- events
    def event_stream(self) -> Any:
        getter = getattr(self.host, "get_simulation_event_stream", None)
        return getter() if callable(getter) else None

    def _push(self) -> None:
        """Nudge followers after writing the time directly onto an attribute."""
        stream = self.event_stream()
        if stream is None:
            return
        try:
            import carb.events

            event_type = carb.events.type_from_string("gvt.SIMULATION_TIME_UPDATED")
            stream.push(event_type)
            stream.pump()
        except Exception:  # noqa: BLE001 - best effort; the next host tick will catch up
            pass

    def describe_scale(self) -> str:
        """Human reading of the speed: 1000x is '16.7 min/s'."""
        scale = self.scale
        if scale <= 0:
            return "stopped"
        if scale < 60:
            return f"{scale:g}x"
        if scale < 3600:
            return f"{scale / 60:.1f} min/s"
        if scale < 86400:
            return f"{scale / 3600:.1f} h/s"
        return f"{scale / 86400:.2f} day/s"
