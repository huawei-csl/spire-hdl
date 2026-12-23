"""Construction-time sharing of expression instances and generated wires."""
from __future__ import annotations

import itertools
from contextlib import contextmanager
from typing import Optional

# expr imports these helpers, so look up its node classes only when building expressions.
from spire import expr
from spire.shape import HDLType
from spire.signal_name_inference import sanitize_signal_name


class _SharedCache:
    """Process-wide sharing state for expression instances and generated wires."""
    counts: dict[int, int] = {}              # node_id -> count
    expr2sig: dict[int, expr.Signal] = {}       # node_id -> created Signal
    wires: list[expr.Signal] = []               # all created wires in encounter order
    index: int = 0                           # for naming sig_{index}
    uid = itertools.count(1)                 # unique id for each expression
    used_names: set[str] = set()             # legacy, no longer consulted (kept for optimize-state snapshots)
    opportunistic: bool = True               # wrap every subexpr into a wire (see flat_emit)

    @classmethod
    def reset(cls):
        cls.counts.clear()
        cls.expr2sig.clear()
        cls.wires.clear()
        cls.index = 0
        cls.used_names.clear()
        # note: `opportunistic` is intentionally NOT reset — it's a caller policy (see flat_emit), not per-module state.


def reset_shared_cache():
    """Call this before emitting each Verilog module to avoid cross-module bleed."""
    _SharedCache.reset()


@contextmanager
def flat_emit(enabled: bool = True):
    """Build without opportunistic subexpression sharing — keeps value-safe (1-bit boolean) logic inline,
    which can map better on PPA. Emission stays value-conformant: see ``spire.passes.width_isolation``."""
    old = _SharedCache.opportunistic
    _SharedCache.opportunistic = not enabled
    try:
        yield
    finally:
        _SharedCache.opportunistic = old


def get_shared_wires() -> list[expr.Signal]:
    """Access the created wires (for inclusion in module's declarations/assigns)."""
    return list(_SharedCache.wires)


def _create_new_shared_wire(typ: HDLType, suggested_name: Optional[str] = None) -> expr.Signal:
    # Construction names are provisional (possibly duplicated across builds); the collector assigns canonical
    # per-design names at emission — suggested names are uniquified there, anonymous ones renumbered.
    base = sanitize_signal_name(suggested_name) if suggested_name else None
    if base:
        name = base
    else:
        name = f"sig_{_SharedCache.index}"
        _SharedCache.index += 1
    sig = expr.Signal(typ=typ, kind="wire", name=name)
    sig._auto_generated = True
    sig._anonymous_name = base is None
    _SharedCache.wires.append(sig)
    return sig


def _maybe_share(e: expr.Expr, force_share=False) -> expr.Expr:
    """
    Reuse a wire for this expression instance. By default the first use creates it.
    A forced share (e.g. for a slice) can also create it after an earlier inline use.
    Signals and constants are already named or literal.

    Each Expr is keyed by a monotonically increasing UID (assigned lazily)
    rather than ``id(e)``, so that Python's address recycling after GC
    cannot cause false cache hits.
    """
    if isinstance(e, (expr.Signal, expr.Const)):
        return e

    uid = getattr(e, '_cse_uid', None)
    if uid is None:
        uid = next(_SharedCache.uid)
        e._cse_uid = uid
    cnt = _SharedCache.counts.get(uid, 0) + 1
    _SharedCache.counts[uid] = cnt

    # Reuse an already-created wire for this exact instance.
    if uid in _SharedCache.expr2sig:
        return _SharedCache.expr2sig[uid]

    cnt_share = 1  # at what count start sharing
    opportunistic = _SharedCache.opportunistic and cnt == cnt_share
    if force_share or opportunistic:
        sig = _create_new_shared_wire(e.typ, getattr(e, "_suggested_name", None))
        sig._driver = e  # continuous assignment: assign sig = <original expr>;
        _SharedCache.expr2sig[uid] = sig
        return sig
    return e
