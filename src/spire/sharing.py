"""Construction-time sharing of expression instances and generated wires."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Optional

# expr imports these helpers, so look up its node classes only when building expressions.
from spire import expr
from spire.shape import HDLType
from spire.signal_name_inference import sanitize_signal_name


@dataclass
class _SharedCache:
    """Expression state local to one module or temporary computation."""
    expr2sig: dict[int, expr.Signal] = field(default_factory=dict)
    wires: list[expr.Signal] = field(default_factory=list)
    index: int = 0
    shareable: bool = True
    scope: object | None = None


_definitions = ContextVar("spire_definitions", default=None)
_expressions = ContextVar("spire_expressions", default=None)
_opportunistic = ContextVar("spire_opportunistic", default=True)


@contextmanager
def definition_scope():
    """Only the outermost constructor owns the dictionary."""
    definitions = _definitions.get()
    if definitions is not None:
        yield definitions, False
        return
    token = _definitions.set({})
    try:
        yield _definitions.get(), True
    finally:
        _definitions.reset(token)


def shared_cache() -> _SharedCache:
    cache = _expressions.get()
    if cache is None:  # standalone expressions outside Component construction
        cache = _SharedCache()
        _expressions.set(cache)
    return cache


@contextmanager
def expression_scope(*, module=False):
    parent = _expressions.get()
    cache = _SharedCache(scope=object() if module else parent.scope if parent else None)
    token = _expressions.set(cache)
    try:
        yield cache
    finally:
        _expressions.reset(token)


def reset_shared_cache():
    """Clear local expression sharing without changing construction policy."""
    cache = shared_cache()
    cache.wires.clear()
    cache.expr2sig.clear()
    cache.index = 0


@contextmanager
def flat_emit(enabled: bool = True):
    """Disable opportunistic wire creation while constructing expressions."""
    token = _opportunistic.set(not enabled)
    try:
        yield
    finally:
        _opportunistic.reset(token)


def get_shared_wires() -> list[expr.Signal]:
    return list(shared_cache().wires)


def _create_new_shared_wire(typ: HDLType, suggested_name: Optional[str] = None) -> expr.Signal:
    # Construction names are provisional (possibly duplicated across builds); the collector assigns canonical
    # per-design names at emission — suggested names are uniquified there, anonymous ones renumbered.
    cache = shared_cache()
    base = sanitize_signal_name(suggested_name) if suggested_name else None
    if base:
        name = base
    else:
        name = f"sig_{cache.index}"
        cache.index += 1
    sig = expr.Signal(typ=typ, kind="wire", name=name)
    sig._auto_generated = True
    sig._anonymous_name = base is None
    cache.wires.append(sig)
    return sig


def _maybe_share(e: expr.Expr, force_share=False) -> expr.Expr:
    """Reuse a wire by expression identity in the active scope.

    The wire retains its driver, so the key cannot be recycled while that
    binding is live. Graph copies automatically get independent identities.
    """
    if isinstance(e, (expr.Signal, expr.Const)):
        return e

    cache = shared_cache()
    sig = cache.expr2sig.get(id(e))
    if sig is not None and sig._driver is e:
        return sig
    if force_share or _opportunistic.get():
        sig = _create_new_shared_wire(e.typ, getattr(e, "_suggested_name", None))
        sig._driver = e
        cache.expr2sig[id(e)] = sig
        return sig
    return e
