"""Generic nested-array vocabulary + tracer — the automatic Spire→Lean path for structured designs.

A design's step logic is written *once* as a straight-line Python ``step(acc, k)`` composed from
``head`` / ``tail`` / ``cons`` / ``apply_at`` / ``take`` / ``drop`` / ``append`` / ``zip_with`` (plus the bit ops
``^ & | ~`` on bit leaves and ``add`` / ``sub`` / ``mul`` on word leaves, the outermost with its result type).
``trace_term`` runs it once on placeholders: every combinator records the operation as a `symbolic.Term`, so the
result is the step's body as a term. A `Fold`/`Scan` builds its hardware by evaluating that
term over the schedule (`symbolic.evaluate`) and its Lean model by printing it (`symbolic.lean`): one term, both
outputs. A placeholder refuses plain-Python use (branching, comparing, measuring), since such a decision would be
taken once at tracing and silently fixed for every schedule entry.

Addressing (``apply_at``) maps to ``Structured.lean``'s generic ``applyAt`` (peeling), so the emitted ``stepAt``
stays in a clean recursive shape. Nothing here is specific to any design; the leaf algebra is ordinary Bool ops.
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Callable

from spire.design_db.lean.structured.symbolic import WORD_OPS, Term, as_term, lean, var


class _Sym:
    """A placeholder while tracing: it carries the term it denotes (an array, an element, or an index). Combinators
    and the operators below compose terms; everything else raises."""

    __slots__ = ("term",)

    def __init__(self, term):
        self.term = term if isinstance(term, Term) else var(term)

    @property
    def lean(self) -> str:
        return lean(self.term)

    def __repr__(self) -> str:
        return f"_Sym({self.lean!r})"

    # -- index arithmetic: `k + 1` for the next position; `//` and `%` unpack several positions from one
    #    schedule entry (Lean `Nat` `/` and `%`, evaluated by `Nat.reduceDiv` / `Nat.reduceMod` on literals) ---
    def __add__(self, o) -> "_Sym":
        return _Sym(Term("add", self.term, _term(o)))

    def __floordiv__(self, o) -> "_Sym":
        return _Sym(Term("div", self.term, _term(o)))

    def __mod__(self, o) -> "_Sym":
        return _Sym(Term("mod", self.term, _term(o)))

    # -- leaf algebra (Bool ops) for the bits of a bit array ---------------------------------------------------
    def __xor__(self, o) -> "_Sym":
        return _Sym(Term("xor", self.term, _term(o)))

    def __and__(self, o) -> "_Sym":
        return _Sym(Term("and", self.term, _term(o)))

    def __or__(self, o) -> "_Sym":
        return _Sym(Term("or", self.term, _term(o)))

    def __invert__(self) -> "_Sym":
        return _Sym(Term("not", self.term))

    # -- strict: a step may not branch on, compare or measure its inputs -----------------------------------------
    def _refuse(self, *_):
        raise TypeError("a structured step cannot branch on, compare or measure its inputs in Python; "
                        "express it with the combinators (apply_at, take, drop, zip_with, …) and ^ & | ~")

    __bool__ = __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _refuse
    __len__ = __iter__ = __contains__ = __int__ = __index__ = _refuse
    __hash__ = None


def _t(x):
    """The term of a traced value; plain values (ints, bools, lists) are left for `as_term`."""
    if isinstance(x, _Sym):
        if x.term.op in WORD_OPS and x.term.args[2] is None:
            raise TypeError("word arithmetic in a step needs its result type: add(x, y, UInt(w)) or SInt(w)")
        return x.term
    if isinstance(x, (list, tuple)):
        return [_t(e) for e in x]
    return x


def _term(x) -> Term:
    return as_term(_t(x))


# fresh binder names for `apply_at` / `zip_with` lambdas; reset per `trace_term`
_fresh = itertools.count()


def _reset_fresh() -> None:
    global _fresh
    _fresh = itertools.count()


# ----------------------------------------------------------------------------------------------------
# Generic nested-array vocabulary, agnostic to the element type — the same `head`/`tail`/`cons` work at any
# nesting level. Each records its Lean image; `symbolic.evaluate` gives it its meaning on concrete values.
# ----------------------------------------------------------------------------------------------------

def _word_op(op: str, x, y, t) -> "_Sym":
    if t is not None and op == "wsub" and not t.signed:
        raise TypeError("sub needs an SInt result type: Spire's unsigned - wraps")
    raw = lambda v: v.term if isinstance(v, _Sym) else as_term(_t(v))     # an operand may be an unsized word op
    return _Sym(Term(op, raw(x), raw(y), (t.width, bool(t.signed)) if t is not None else None))


def add(x, y, t=None):
    """Word sum ``x + y`` at the result type ``t`` (`UInt(w)` / `SInt(w)`; Lean `addUU w x y` / `addSS`). Without
    ``t`` the sum is an operand of an enclosing word operation and takes its type."""
    return _word_op("wadd", x, y, t)


def sub(x, y, t=None):
    """Word difference ``x - y`` (`subSS w x y`); the result type must be signed."""
    return _word_op("wsub", x, y, t)


def mul(x, y, t=None):
    """Word product ``x * y`` (`mulUU w x y` / `mulSS`)."""
    return _word_op("wmul", x, y, t)


def head(xs):
    """First element of the array (`xs.headD default`)."""
    return _Sym(Term("headD", _term(xs)))


def tail(xs):
    """The array without its first element (`xs.tail`)."""
    return _Sym(Term("tail", _term(xs)))


def cons(x, xs):
    """Prepend an element (`x :: xs`)."""
    return _Sym(Term("cons", _term(x), _term(xs)))


def apply_at(xs, k, f: Callable):
    """Apply the transform ``f`` to the sub-array starting at index ``k`` (elements `0..k-1` untouched). Lean image:
    ``applyAt k f xs`` (`Structured.lean`). ``f`` is traced on a fresh placeholder for the region."""
    r = f"r{next(_fresh)}"
    return _Sym(Term("applyAt", _term(k), r, _term(f(_Sym(r))), _term(xs)))


def take(n, xs):
    """The first ``n`` elements (`xs.take n`)."""
    return _Sym(Term("take", _term(xs), _term(n)))


def drop(n, xs):
    """The array without its first ``n`` elements (`xs.drop n`)."""
    return _Sym(Term("drop", _term(xs), _term(n)))


def append(xs, ys):
    """Concatenation (`xs ++ ys`)."""
    return _Sym(Term("append", _term(xs), _term(ys)))


def zip_with(f: Callable, xs, ys):
    """Element-wise ``f`` over two arrays, truncating to the shorter (`List.zipWith f xs ys`). ``f`` is traced
    on two fresh placeholders, like `apply_at`'s region op."""
    x, y = f"x{next(_fresh)}", f"y{next(_fresh)}"
    return _Sym(Term("zipWith", x, y, _term(f(_Sym(x), _Sym(y))), _term(xs), _term(ys)))


# ----------------------------------------------------------------------------------------------------
# Tracer
# ----------------------------------------------------------------------------------------------------

def trace_term(step: Callable) -> Term:
    """Run a straight-line ``step(acc, k)`` once on the placeholders ``H`` and ``k``; its body as a term."""
    _reset_fresh()
    return _term(step(_Sym("H"), _Sym("k")))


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
