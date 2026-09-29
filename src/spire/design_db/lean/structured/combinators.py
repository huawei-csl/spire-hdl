"""Generic nested-array vocabulary + tracer — the automatic Spire→Lean path for structured designs.

A design's step logic is written *once* as a straight-line Python ``step(acc, k)`` composed from
``head`` / ``tail`` / ``cons`` / ``apply_at`` / ``take`` / ``drop`` / ``append`` / ``zip_with`` (plus the bit ops
``^ & | ~`` on leaves). Each combinator has
two behaviours, selected by its operand's type:

* **concrete** (a real nested list / ``IRComposite``) — real list surgery, so unrolling ``step`` over a
  schedule builds the hardware; and
* **symbolic** (a ``_Sym`` placeholder) — it builds the Lean term it denotes, so running ``step`` once on
  symbolic inputs *traces* it into the Lean ``stepAt`` the proof reasons about.

One source, no hand-written Lean step. Addressing (``apply_at``) maps to ``Structured.lean``'s generic
``applyAt`` (peeling), so the emitted ``stepAt`` stays in a clean recursive shape. Nothing here is specific
to any design; the leaf algebra is ordinary Bool ops.
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Callable


class _Sym:
    """A symbolic trace value: it carries the Lean term it denotes (an array, an element, or an
    index). A combinator applied to a ``_Sym`` returns a new ``_Sym`` with the composed Lean term; that
    is how tracing ``step`` on symbolic inputs yields the Lean ``stepAt`` body."""

    __slots__ = ("lean",)

    def __init__(self, lean: str):
        self.lean = lean

    def __str__(self) -> str:
        return self.lean

    def __repr__(self) -> str:
        return f"_Sym({self.lean!r})"

    # -- index arithmetic: `k + 1` for the next position; `//` and `%` unpack several positions from one
    #    schedule entry (Lean `Nat` `/` and `%`, evaluated by `Nat.reduceDiv` / `Nat.reduceMod` on literals) ---
    def __add__(self, o) -> "_Sym":
        return _Sym(f"({self.lean} + {_lean(o)})")

    def __floordiv__(self, o) -> "_Sym":
        return _Sym(f"({self.lean} / {_lean(o)})")

    def __mod__(self, o) -> "_Sym":
        return _Sym(f"({self.lean} % {_lean(o)})")

    # -- leaf/element algebra (Bool ops), for a full adder when the leaves are bits — NOT part of the
    #    generic structural vocabulary; unused until a bit-array `step` (Step 4). ------------------
    def __xor__(self, o) -> "_Sym":
        return _Sym(f"(xor {self.lean} {_lean(o)})")

    def __and__(self, o) -> "_Sym":
        return _Sym(f"({self.lean} && {_lean(o)})")

    def __or__(self, o) -> "_Sym":
        return _Sym(f"({self.lean} || {_lean(o)})")

    def __invert__(self) -> "_Sym":
        return _Sym(f"(!{self.lean})")


def _lean(x) -> str:
    """Render a Python leaf value to a Lean term for embedding in a `_Sym`."""
    if isinstance(x, _Sym):
        return x.lean
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    return str(x)


def _is_sym(x) -> bool:
    return isinstance(x, _Sym)


def _cells(x) -> list:
    """Concrete array as a plain list (accepts a list or any iterable `IRComposite`/`Array`)."""
    return list(x)


# fresh region-variable names for `apply_at` lambdas; reset per `trace_step`
_fresh = itertools.count()


def _reset_fresh() -> None:
    global _fresh
    _fresh = itertools.count()


# ----------------------------------------------------------------------------------------------------
# Generic nested-array vocabulary. Each op dispatches concrete (real surgery) vs symbolic (Lean term)
# and is agnostic to the element type — the same `head`/`tail`/`cons` work at any nesting level.
# ----------------------------------------------------------------------------------------------------

def head(xs):
    """First element of the array (`xs.headD default`), or `xs[0]` concretely."""
    if _is_sym(xs):
        return _Sym(f"({xs.lean}.headD default)")
    cells = _cells(xs)
    if not cells:   # the Lean model totalizes this (`headD default`); a valid schedule never reaches it
        raise ValueError("head of an empty array")
    return cells[0]


def tail(xs):
    """The array without its first element (`xs.tail`)."""
    if _is_sym(xs):
        return _Sym(f"({xs.lean}.tail)")
    return _cells(xs)[1:]


def cons(x, xs):
    """Prepend an element (`x :: xs`)."""
    if _is_sym(x) or _is_sym(xs):
        return _Sym(f"({_lean(x)} :: {_lean(xs)})")
    return [x] + _cells(xs)


def apply_at(xs, k, f: Callable):
    """Apply the transform ``f`` to the sub-array starting at index ``k`` (elements `0..k-1`
    untouched). Lean image: ``applyAt k f xs`` (`Structured.lean`). Generic over the element type."""
    if _is_sym(xs):
        r = _Sym(f"r{next(_fresh)}")
        return _Sym(f"(applyAt {_lean(k)} (fun {r.lean} => {f(r)}) {xs.lean})")
    cells = _cells(xs)
    kk = int(k)
    prefix, suffix = cells[:kk], cells[kk:]
    return prefix + _cells(f(suffix))


def take(n, xs):
    """The first ``n`` elements (`xs.take n`)."""
    if _is_sym(xs) or _is_sym(n):
        return _Sym(f"({_lean(xs)}.take {_lean(n)})")
    return _cells(xs)[: int(n)]


def drop(n, xs):
    """The array without its first ``n`` elements (`xs.drop n`)."""
    if _is_sym(xs) or _is_sym(n):
        return _Sym(f"({_lean(xs)}.drop {_lean(n)})")
    return _cells(xs)[int(n):]


def append(xs, ys):
    """Concatenation (`xs ++ ys`)."""
    if _is_sym(xs) or _is_sym(ys):
        return _Sym(f"({_lean(xs)} ++ {_lean(ys)})")
    return _cells(xs) + _cells(ys)


def zip_with(f: Callable, xs, ys):
    """Element-wise ``f`` over two arrays, truncating to the shorter (`List.zipWith f xs ys`). ``f`` is traced
    on two fresh symbolic elements, like `apply_at`'s region op."""
    if _is_sym(xs) or _is_sym(ys):
        x, y = _Sym(f"x{next(_fresh)}"), _Sym(f"y{next(_fresh)}")
        return _Sym(f"(List.zipWith (fun {x.lean} {y.lean} => {f(x, y)}) {_lean(xs)} {_lean(ys)})")
    return [f(x, y) for x, y in zip(_cells(xs), _cells(ys))]


# ----------------------------------------------------------------------------------------------------
# Tracer
# ----------------------------------------------------------------------------------------------------

def trace_step(step: Callable, *, name: str = "stepAt", acc_type: str = "List (List α)", elem_type: str = "Nat",
               binders: str = "{α : Type _} [Inhabited α]") -> str:
    """Trace a straight-line ``step(acc, k)`` into a Lean definition by running it once on symbolic
    inputs. ``acc_type`` / ``elem_type`` / ``binders`` set the Lean types of the accumulator and of the
    iterated element (an index schedule → ``Nat``; structured elements → their own type)."""
    _reset_fresh()
    acc = _Sym("H")
    k = _Sym("k")
    body = step(acc, k)
    if not _is_sym(body):
        raise TypeError("step did not produce a symbolic value when traced; it must be composed of the "
                        "combinators in this module (no raw Python list surgery on the accumulator)")
    sig = f"def {name}{(' ' + binders) if binders else ''} (k : {elem_type}) (H : {acc_type}) : {acc_type} :="
    return f"{sig}\n  {body.lean}"


# The generic Lean module the emitted model imports (`applyAt`, `pack`, …). The bridge copies it into every
# Lake project next to SpireSemantics.lean.
STRUCTURED_LEAN = Path(__file__).with_name("Structured.lean")


def structured_lean() -> str:
    return STRUCTURED_LEAN.read_text()
