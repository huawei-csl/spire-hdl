"""Lean representation of structured expressions and traced schedule steps."""
from __future__ import annotations

import itertools
from typing import Callable

from spire.expr import Const, Expr, Op1, Op2, Resize, Signal
from spire.structured.combinators import trace_term
from spire.structured.ir import IRComposite, Iter, NDSlice, Scan, _leaf_width
from spire.structured.symbolic import SymLeaf, Term, _BITS, _WORD


_BIN = {"add": "({} + {})", "mul": "({} * {})", "div": "({} / {})", "mod": "({} % {})",
        "cons": "({} :: {})", "take": "({}.take {})", "drop": "({}.drop {})", "append": "({} ++ {})"}
_BOOL = {"&": "({} && {})", "|": "({} || {})", "^": "(xor {} {})"}
_BITVEC = {"&": "bitAnd", "|": "bitOr", "^": "bitXor"}


def lean(t: Term) -> str:
    o, a = t.op, t.args
    if o == "var" or o == "opaque":
        return a[0]
    if o == "lit":
        return ("true" if a[0] else "false") if isinstance(a[0], bool) else str(a[0])
    if o == "list":
        return "[" + ", ".join(lean(e) for e in a[0]) + "]"
    if o == "expr":
        return _lean_expr(a[0])
    if o == "headD":
        return f"({lean(a[0])}.headD default)"
    if o == "tail":
        return f"({lean(a[0])}.tail)"
    if o == "applyAt":                                  # k, binder, body, xs
        return f"(applyAt {lean(a[0])} (fun {a[1]} => {lean(a[2])}) {lean(a[3])})"
    if o == "zipWith":                                  # x binder, y binder, body, xs, ys
        return f"(List.zipWith (fun {a[0]} {a[1]} => {lean(a[2])}) {lean(a[3])} {lean(a[4])})"
    return _BIN[o].format(lean(a[0]), lean(a[1]))


def _lean_expr(e: Expr) -> str:
    """A leaf expression as Lean: `Bool` algebra for a bit, a `BitVec` for a word."""
    if isinstance(e, SymLeaf):
        return lean(e.term)
    if isinstance(e, Signal):
        return _lean_expr(e._driver)
    if isinstance(e, Const):
        if e.typ.width == 1:
            return "true" if e.value else "false"
        w = e.typ.width
        return f"(BitVec.ofInt {w} ({e.value}))" if e.typ.signed else f"(BitVec.ofNat {w} {e.value})"
    if e.typ.width == 1:
        if isinstance(e, Op1):
            return f"(!{_lean_expr(e.a)})"
        return _BOOL[e.op].format(_lean_expr(e.a), _lean_expr(e.b))
    if isinstance(e, Op1):
        return f"(bitNot ({_lean_expr(e.a)}))"
    if isinstance(e, Op2) and e.op in _BITS:
        return f"({_BITVEC[e.op]} {e.typ.width} ({_lean_expr(e.a)}) ({_lean_expr(e.b)}))"
    inner = e.a if isinstance(e, Resize) else e        # a fit truncates (or extends) the value of what it wraps
    return f"(BitVec.{'ofInt' if e.typ.signed else 'ofNat'} {e.typ.width} {_value(inner, e.typ.signed)})"


def _value(e: Expr, signed: bool) -> str:
    """The exact value of a word expression, as `Nat` or (if `signed`) `Int`: arithmetic stays exact, an extension
    keeps the value, and anything else is read back from its bitvector."""
    # Proofs can ignore the truncation: by `foldl_ofNat_toNat` in Structured.lean, a fold of this form computes the
    # exact `Nat` sum as long as no intermediate value reaches `2 ^ w`.
    if isinstance(e, Signal):
        return _value(e._driver, signed)
    if isinstance(e, Const):
        return f"({e.value})"
    if isinstance(e, Op2) and e.op in _WORD:
        return f"({_value(e.a, signed)} {e.op} {_value(e.b, signed)})"
    if isinstance(e, Resize) and e.to_width >= e.a.typ.width:
        return _value(e.a, signed)
    v = f"({_lean_expr(e)}.{'toInt' if e.typ.signed else 'toNat'})"
    return f"(({v} : Int))" if signed and not e.typ.signed else v


def step_def(body: Term, *, name: str = "stepAt", acc_type: str = "List (List α)", elem_type: str = "Nat",
             binders: str = "{α : Type _} [Inhabited α]") -> str:
    """The Lean definition of a traced step. ``acc_type`` / ``elem_type`` / ``binders`` set the Lean types of the
    accumulator and of the iterated element (an index schedule → ``Nat``; structured elements → their own type)."""
    sig = f"def {name}{(' ' + binders) if binders else ''} (k : {elem_type}) (H : {acc_type}) : {acc_type} :="
    return f"{sig}\n  {lean(body)}"


def trace_step(step: Callable, **kw) -> str:
    """Trace ``step`` into its Lean definition (`trace_term` + `step_def`)."""
    return step_def(trace_term(step), **kw)


def _list_type(depth: int, leaf: str = "Bool") -> str:
    inner = leaf if depth <= 1 else f"({_list_type(depth - 1, leaf)})"
    return inner if depth == 0 else f"List {inner}"


def _lean_type(x: Expr) -> str:
    """Lean type of a structured value or a leaf: nested `List …` for an aggregate, `Bool` for a bit,
    `BitVec k` for a word."""
    if isinstance(x, IRComposite) and x.depth() > 0:
        k = _leaf_width(x)
        return _list_type(x.depth(), "Bool" if k == 1 else f"(BitVec {k})")
    return "Bool" if x.typ.width == 1 else f"BitVec {x.typ.width}"


def validate_slice(spec) -> None:
    """Lean list operations and the Design DB slice format use nonnegative indices and unit steps."""
    for s in spec:
        if isinstance(s, slice) and s.step not in (None, 1):
            raise ValueError(f"Unsupported structured slice step {s.step}. Use flat=True for unrolled Lean source.")
        bounds = (s.start, s.stop) if isinstance(s, slice) else (s,)
        if any(n is not None and (type(n) is not int or n < 0) for n in bounds):
            raise ValueError(f"Structured indices must be nonnegative integers, got {s!r}. Use flat=True for Lean.")


class StructuredRenderer:
    """Names and state parameters belong to one emitted module, including any inlined children."""

    def __init__(self, folds=(), *, sequential=False):
        self.binders = "(s : State) (i : Inputs)" if sequential else "(i : Inputs)"
        self.args = "s i" if sequential else "i"
        self._fresh = itertools.count()
        self._ids = {}
        # Inlined copies can share a UID. Preserve proof-visible names where possible.
        fresh = itertools.count(max((f.uid for f in folds), default=-1) + 1)
        seen = set()
        for f in folds:
            self._ids[id(f)] = next(fresh) if f.uid in seen else f.uid
            seen.add(f.uid)

    def value(self, x: Expr, visit: Callable[[Expr], str]) -> str:
        if isinstance(x, Iter):
            return f"({x.kind}{self._ids[id(x)]} {self.args})"
        if isinstance(x, NDSlice):
            validate_slice(x.spec)
            return self._slice(self.value(x.base, visit), x.spec)
        if isinstance(x, IRComposite):
            return "[" + ", ".join(self.value(p, visit) for p in x.parts) + "]"
        term = visit(x)
        return f"({term}).getLsbD 0" if x.typ.width == 1 else term

    def as_bitvec(self, x: IRComposite, visit: Callable[[Expr], str]) -> str:
        term = self.value(x, visit)
        depth = x.depth()
        if depth == 0:
            return f"pack 1 ([{term}])" if x.typ.width == 1 else term
        flat = term + ".flatten" * (depth - 1)
        k = _leaf_width(x)
        return f"pack {x.typ.width} ({flat})" if k == 1 else f"packW {k} {x.typ.width} ({flat})"

    def definitions(self, fold: Iter, visit: Callable[[Expr], str]) -> list[str]:
        n = self._ids[id(fold)]
        b, a = self.binders, self.args
        acc = _lean_type(fold.init)
        schedule = fold.over
        elem = "Nat"
        if isinstance(schedule, IRComposite):
            elem = _lean_type(schedule.parts[0]) if len(schedule) else "Bool"
        defs = [step_def(fold.term, name=f"stepAt{n}", acc_type=acc, elem_type=elem, binders=""),
                f"def init{n} {b} : {acc} :=\n  {self.value(fold.init, visit)}"]
        if isinstance(schedule, IRComposite):
            defs.append(f"def over{n} {b} : List ({elem}) :=\n  {self.value(schedule, visit)}")
            over = f"(over{n} {a})"
        else:
            over = f"([{', '.join(map(str, schedule))}] : List Nat)"
        fn, result = ("scanl", f"List ({acc})") if isinstance(fold, Scan) else ("foldl", acc)
        defs.append(f"def {fold.kind}{n} {b} : {result} :=\n"
                    f"  {over}.{fn} (fun acc k => stepAt{n} k acc) (init{n} {a})")
        return defs

    def _slice(self, t: str, spec) -> str:
        if not spec:
            return t
        s, rest = spec[0], spec[1:]
        if isinstance(s, slice):                        # ':' or a:b keeps the dimension: narrow, then map the rest
            a, b = s.start or 0, s.stop
            t = f"({t}.drop {a})" if a else t
            if b is not None:
                t = f"({t}.take {max(0, b - a)})"
            if not rest:
                return t
            x = f"x{next(self._fresh)}"
            return f"({t}.map (fun {x} => {self._slice(x, rest)}))"
        return self._slice(f"({t}.getD {s} default)", rest)   # an int drops the dimension
