"""Generic nested-array vocabulary + tracer — the automatic Spire→Lean path for structured designs.

A design's step logic is written *once* as a straight-line Python ``step(acc, k)`` composed from
``head`` / ``tail`` / ``cons`` / ``apply_at`` / ``take`` / ``drop`` / ``append`` / ``zip_with``, with Spire's own
operators and ``fit_width`` on the leaves. ``trace_term`` runs it once on placeholders: every combinator records the
operation as a `symbolic.Term`, and a leaf is a typed `symbolic.SymLeaf` that Spire's operators build ordinary
expression nodes over, so the result is the step's body as a term. A `Fold`/`Scan` builds its hardware by evaluating
that term over the schedule (`symbolic.evaluate`) and its Lean model by printing it (`symbolic.lean`): one term, both
outputs. A placeholder refuses plain-Python use (branching, comparing, measuring), since such a decision would be
taken once at tracing and silently fixed for every schedule entry.

Addressing (``apply_at``) maps to ``Structured.lean``'s generic ``applyAt`` (peeling), so the emitted ``stepAt``
stays in a clean recursive shape. Nothing here is specific to any design.
"""
from __future__ import annotations

import itertools
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional, Tuple

from spire.design_db.lean.structured.symbolic import SymLeaf, Term, as_term, lean, var
from spire.expr import Expr, HDLType, _SharedCache

Shape = Tuple[int, Optional[HDLType]]   # nesting depth (0: a leaf) and the leaves' type


class _Placeholder:
    """What a step computes on while tracing, besides leaves (`SymLeaf`, Spire expressions): it carries the term it
    denotes. A step may not branch on, compare or measure its inputs in Python, since such a decision would be taken
    once at tracing and fixed for every schedule entry."""

    __slots__ = ("term",)

    def __init__(self, term):
        self.term = term if isinstance(term, Term) else var(term)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({lean(self.term)!r})"

    def _refuse(self, *_):
        raise TypeError("a structured step cannot branch on, compare or measure its inputs in Python; "
                        "express it with the combinators (apply_at, take, drop, zip_with, …) and Spire's operators")

    __bool__ = __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _refuse
    __len__ = __iter__ = __contains__ = __int__ = __index__ = _refuse
    __hash__ = None


class _Pos(_Placeholder):
    """A schedule position: the entry `k` of an index schedule, a Lean `Nat`. `k + 1` is the next position, and
    `//` / `%` unpack several positions from one entry (evaluated by `Nat.reduceDiv` / `Nat.reduceMod` on
    literals). Positions say where `apply_at`, `take` and `drop` work; they never become hardware."""

    __slots__ = ()

    def __add__(self, o) -> "_Pos":
        return _Pos(Term("add", self.term, _term(o)))

    def __floordiv__(self, o) -> "_Pos":
        return _Pos(Term("div", self.term, _term(o)))

    def __mod__(self, o) -> "_Pos":
        return _Pos(Term("mod", self.term, _term(o)))


class _Sym(_Placeholder):
    """An array (the accumulator, a region, a schedule element, or a value a combinator built) with its shape: the
    nesting depth and the leaves' type. Only the combinators act on it."""

    __slots__ = ("depth", "typ")

    def __init__(self, term, depth: int, typ: Optional[HDLType]):
        super().__init__(term)
        self.depth, self.typ = depth, typ


def _t(x):
    """The term of a traced value; plain values (ints, bools, lists, Spire expressions) are left for `as_term`."""
    if isinstance(x, _Placeholder):
        return x.term
    if isinstance(x, (list, tuple)):
        return [_t(e) for e in x]
    return x


def _term(x) -> Term:
    return as_term(_t(x))


def _shape(x) -> Shape:
    if isinstance(x, _Sym):
        return x.depth, x.typ
    if isinstance(x, _Pos):
        raise TypeError("a schedule position is not an array")
    if isinstance(x, Expr):
        return 0, x.typ
    if isinstance(x, (list, tuple)):
        d, t = _shape(x[0]) if x else (0, None)
        return d + 1, t
    return 0, None


def _placeholder(name_or_term, depth: int, typ: Optional[HDLType]):
    """An array placeholder of the given shape, or at depth 0 the typed leaf."""
    term = name_or_term if isinstance(name_or_term, Term) else var(name_or_term)
    if depth > 0:
        return _Sym(term, depth, typ)
    if typ is None:
        raise TypeError("a structured step reads a leaf of unknown type (an empty literal list?)")
    return SymLeaf(typ, term)


# fresh binder names for `apply_at` / `zip_with` lambdas; reset per `trace_term`
_fresh = itertools.count()


def _reset_fresh() -> None:
    global _fresh
    _fresh = itertools.count()


# ----------------------------------------------------------------------------------------------------
# Generic nested-array vocabulary, agnostic to the element type — the same `head`/`tail`/`cons` work at any
# nesting level. Each records its Lean image; `symbolic.evaluate` gives it its meaning on concrete values.
# ----------------------------------------------------------------------------------------------------

def head(xs):
    """First element of the array (`xs.headD default`)."""
    d, t = _shape(xs)
    if d == 0:
        raise TypeError("head of a leaf")
    return _placeholder(Term("headD", _term(xs)), d - 1, t)


def tail(xs):
    """The array without its first element (`xs.tail`)."""
    return _Sym(Term("tail", _term(xs)), *_shape(xs))


def cons(x, xs):
    """Prepend an element (`x :: xs`)."""
    d, t = _shape(x)
    return _Sym(Term("cons", _term(x), _term(xs)), d + 1, t if t is not None else _shape(xs)[1])


def apply_at(xs, k, f: Callable):
    """Apply the transform ``f`` to the sub-array starting at index ``k`` (elements `0..k-1` untouched). Lean image:
    ``applyAt k f xs`` (`Structured.lean`). ``f`` is traced on a fresh placeholder for the region."""
    d, t = _shape(xs)
    r = f"r{next(_fresh)}"
    return _Sym(Term("applyAt", _term(k), r, _term(f(_Sym(r, d, t))), _term(xs)), d, t)


def take(n, xs):
    """The first ``n`` elements (`xs.take n`)."""
    return _Sym(Term("take", _term(xs), _term(n)), *_shape(xs))


def drop(n, xs):
    """The array without its first ``n`` elements (`xs.drop n`)."""
    return _Sym(Term("drop", _term(xs), _term(n)), *_shape(xs))


def append(xs, ys):
    """Concatenation (`xs ++ ys`)."""
    return _Sym(Term("append", _term(xs), _term(ys)), *_shape(xs))


def zip_with(f: Callable, xs, ys):
    """Element-wise ``f`` over two arrays, truncating to the shorter (`List.zipWith f xs ys`). ``f`` is traced
    on two fresh placeholders, like `apply_at`'s region op."""
    (dx, tx), (dy, ty) = _shape(xs), _shape(ys)
    x, y = f"x{next(_fresh)}", f"y{next(_fresh)}"
    body = f(_placeholder(x, dx - 1, tx), _placeholder(y, dy - 1, ty))
    return _Sym(Term("zipWith", x, y, _term(body), _term(xs), _term(ys)), dx, tx)


# ----------------------------------------------------------------------------------------------------
# Tracer
# ----------------------------------------------------------------------------------------------------

@contextmanager
def _no_shared_wires():
    """Spire wraps shared subexpressions and truncations in named wires as expressions are built. Those built while
    tracing drive symbolic leaves: they must neither reach the IR nor consume wire names, so the sharing cache
    is restored after the trace. The hardware is built per entry and gets its own wires."""
    c = _SharedCache
    n, index, sigs, counts = len(c.wires), c.index, set(c.expr2sig), set(c.counts)
    try:
        yield
    finally:
        del c.wires[n:]
        c.index = index
        for k in set(c.expr2sig) - sigs:
            del c.expr2sig[k]
        for k in set(c.counts) - counts:
            del c.counts[k]


def _check_leaves(t, typ: HDLType) -> None:
    """Every leaf expression in the step's body has the accumulator's type: a fold cannot change its width."""
    if isinstance(t, Term) and t.op == "expr":
        e = t.args[0]
        if bool(e.typ.signed) != bool(typ.signed):
            kind = {True: "signed", False: "unsigned"}
            raise TypeError(f"the step returns {'a' if e.typ.signed else 'an'} {kind[bool(e.typ.signed)]} leaf for "
                            f"{'a' if typ.signed else 'an'} {kind[bool(typ.signed)]} accumulator (a difference is "
                            "always signed)")
        if e.typ.width != typ.width:
            raise TypeError(f"the step returns a {e.typ.width}-bit leaf for a {typ.width}-bit accumulator; fit it "
                            "with fit_width")
    elif isinstance(t, Term):
        for a in t.args:
            _check_leaves(a, typ)
    elif isinstance(t, list):
        for a in t:
            _check_leaves(a, typ)


def trace_term(step: Callable, acc: Shape = (2, None), elem: Optional[Shape] = None) -> Term:
    """Run a straight-line ``step(acc, k)`` once on the placeholders ``H`` and ``k``; its body as a term. ``acc`` is
    the accumulator's shape; ``elem`` the shape of a schedule element, or None for an index schedule (``k`` is then
    a position)."""
    _reset_fresh()
    with _no_shared_wires():
        body = _term(step(_placeholder("H", *acc), _Pos("k") if elem is None else _placeholder("k", *elem)))
    if acc[1] is not None:
        _check_leaves(body, acc[1])
    return body


def step_def(body: Term, *, name: str = "stepAt", acc_type: str = "List (List α)", elem_type: str = "Nat",
             binders: str = "{α : Type _} [Inhabited α]") -> str:
    """The Lean definition of a traced step. ``acc_type`` / ``elem_type`` / ``binders`` set the Lean types of the
    accumulator and of the iterated element (an index schedule → ``Nat``; structured elements → their own type)."""
    sig = f"def {name}{(' ' + binders) if binders else ''} (k : {elem_type}) (H : {acc_type}) : {acc_type} :="
    return f"{sig}\n  {lean(body)}"


def trace_step(step: Callable, **kw) -> str:
    """Trace ``step`` into its Lean definition (`trace_term` + `step_def`)."""
    return step_def(trace_term(step), **kw)


# The generic Lean module the emitted model imports (`applyAt`, `pack`, …). The bridge copies it into every
# Lake project next to SpireSemantics.lean.
STRUCTURED_LEAN = Path(__file__).with_name("Structured.lean")


def structured_lean() -> str:
    return STRUCTURED_LEAN.read_text()
