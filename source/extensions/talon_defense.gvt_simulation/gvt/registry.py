"""Which code builds which kind of entity.

A provider is a function that takes an :class:`~gvt.model.Entity` and a build context
and returns whatever it made. Registering one is the only thing an extension has to do
to become a usable entity type:

    import gvt

    @gvt.entity("road_network")
    def build_roads(entity, ctx):
        shapefile = entity.get("path", required=True)
        ...
        return handle          # None, a callable, or an object with close/stop/remove

The loader and the runner never import any of this, so a new entity type is a new
extension and nothing in the scenario machinery changes. The flip side is that a kind
with no provider loaded is only discovered at run time - the runner reports it rather
than failing, unless the scenario is run with ``strict=True``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from ._log import warn
from .model import Entity

#: What a provider is handed and what it may return.
Builder = Callable[[Entity, Any], Any]

_BUILTINS_LOADED = False


@dataclass(frozen=True)
class Provider:
    """A registered entity builder."""

    kind: str
    build: Builder
    aliases: tuple[str, ...] = ()
    doc: str = ""
    source: str = ""

    @property
    def names(self) -> tuple[str, ...]:
        return (self.kind,) + self.aliases

    def __str__(self) -> str:
        extra = f" (also {', '.join(self.aliases)})" if self.aliases else ""
        return f"{self.kind}{extra} -> {self.source or self.build.__module__}"


_PROVIDERS: dict[str, Provider] = {}


def register(kind: str, build: Builder, *aliases: str, doc: str = "",
             source: str = "", replace: bool = True) -> Provider:
    """Register a builder for ``kind`` (and any aliases). Returns the provider."""
    if not callable(build):
        raise TypeError(f"provider for '{kind}' must be callable, got {type(build).__name__}")
    summary = doc or _first_line(getattr(build, "__doc__", ""))
    provider = Provider(kind=str(kind).lower(), build=build,
                        aliases=tuple(a.lower() for a in aliases), doc=summary,
                        source=source or getattr(build, "__module__", ""))
    for name in provider.names:
        existing = _PROVIDERS.get(name)
        # Re-registration is normal: Kit reloads an extension's modules on hot-reload,
        # so erroring here would break the edit-reload loop. Replacing is only worth a
        # word when it's a *different* provider taking the name over.
        if existing is not None and not replace:
            raise ValueError(f"entity kind '{name}' is already provided by {existing}")
        if existing is not None and existing.source != provider.source:
            warn(f"entity kind '{name}': {provider.source} replaces {existing.source}")
        _PROVIDERS[name] = provider
    return provider


def _first_line(text: str | None) -> str:
    for line in (text or "").strip().splitlines():
        if line.strip():
            return line.strip()
    return ""


def entity(kind: str, *aliases: str, doc: str = "") -> Callable[[Builder], Builder]:
    """Decorator form of :func:`register`, which is how providers normally declare themselves."""
    def decorate(build: Builder) -> Builder:
        register(kind, build, *aliases, doc=doc)
        return build
    return decorate


def unregister(*kinds: str) -> None:
    """Drop providers (an extension's on_shutdown, mostly)."""
    for kind in kinds:
        provider = _PROVIDERS.get(str(kind).lower())
        if provider is not None:
            for name in provider.names:
                _PROVIDERS.pop(name, None)


def provider_for(kind: str) -> Provider | None:
    ensure_builtin_providers()
    return _PROVIDERS.get(str(kind).lower())


def kinds() -> list[str]:
    """Every registered kind name, aliases included."""
    ensure_builtin_providers()
    return sorted(_PROVIDERS)


def registered() -> list[Provider]:
    """Every distinct provider (not once per alias).

    Named ``registered`` rather than ``providers`` on purpose: ``gvt.providers`` is the
    subpackage of built-in providers, and a function of that name exported from
    ``gvt/__init__.py`` shadows it - which silently stops them ever being imported.
    """
    ensure_builtin_providers()
    return sorted({id(p): p for p in _PROVIDERS.values()}.values(), key=lambda p: p.kind)


def describe() -> str:
    """One line per provider - what this build of the app can actually put in a scene."""
    found = registered()
    if not found:
        return "no entity providers registered"
    return "\n".join(f"  {p}" + (f"\n      {p.doc}" if p.doc else "") for p in found)


def ensure_builtin_providers(reload: bool = False) -> None:
    """Import the providers that ship with gvt, once, tolerating missing dependencies.

    They are imported here rather than from ``gvt/__init__.py`` so that ``import gvt``
    stays cheap and Kit-free: the model and the loaders are useful in a plain Python
    process (tests, a validation CLI), and only an actual run needs the providers.
    """
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED and not reload:
        return
    _BUILTINS_LOADED = True
    try:
        # import_module, not `from . import providers`: the latter resolves to whatever
        # `gvt.providers` is already bound to as an attribute, which is how this went
        # quietly wrong once already.
        import importlib

        importlib.import_module(f"{__package__}.providers")
    except Exception as exc:  # noqa: BLE001 - a broken optional provider must not stop a run
        warn(f"built-in entity providers failed to load: {type(exc).__name__}: {exc}")


def registered_kinds_for(entities: Iterable[Entity]) -> tuple[list[Entity], list[Entity]]:
    """Split entities into (have a provider, don't)."""
    known, unknown = [], []
    for e in entities:
        (known if provider_for(e.kind) else unknown).append(e)
    return known, unknown
