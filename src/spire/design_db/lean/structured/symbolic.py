"""A traced step as a term: the body of a `Fold`/`Scan` step, recorded once by `combinators.trace_term`.

The term is the single source of a structured step. `evaluate` gives it its meaning on concrete values, with the
semantics of the Lean definitions it prints to (`applyAt` is the identity past the end, `Nat` division by zero is 0):
that builds the hardware, one evaluation per schedule entry. `lean` prints it: that is the `stepAt` of the Lean
model. Leaves are the hardware bits themselves, and the bit operators build Spire expressions. Word arithmetic
(`wadd`/`wsub`/`wmul`, each with an optional result type) evaluates to Spire's `+ - *` fitted to that type, and
prints as exact `Nat`/`Int` arithmetic on the leaves' values, truncated once at the result type
(`BitVec.ofNat w (s.toNat + a.toNat * b.toNat)`): literally what Spire's widening arithmetic followed by the fit
computes.

A small term language for step bodies only, separate from Spire's expression graph.
"""
from __future__ import annotations

import sys
from typing import Any, Dict

from spire.expr import Bool, Const, Expr, SInt, UInt, as_expr, fit_width


class StepError(ValueError):
    """A traced step cannot be evaluated on the fold's values (it would read past the data, or uses a value that is
    not part of the vocabulary)."""


class Term:
    """One node of a traced step: `op` names the operation, `args` its operands (terms, names or literals)."""

    __slots__ = ("op", "args")

    def __init__(self, op: str, *args: Any):
        self.op, self.args = op, args

    def __repr__(self) -> str:
        return lean(self)


def var(name: str) -> Term:
    return Term("var", name)


def as_term(x: Any) -> Term:
    """A value met while tracing: a term stays, an int or bool is a literal, a list a list literal; anything else
    is opaque (printed as-is, never evaluated)."""
    if isinstance(x, Term):
        return x
    if isinstance(x, bool) or isinstance(x, int):
        return Term("lit", x)
    if isinstance(x, (list, tuple)):
        return Term("list", [as_term(e) for e in x])
    return Term("opaque", str(x))


# ---- Lean text ------------------------------------------------------------------------------------------------------

_BIN = {"xor": "(xor {} {})", "and": "({} && {})", "or": "({} || {})", "add": "({} + {})", "div": "({} / {})",
        "mod": "({} % {})", "cons": "({} :: {})", "take": "({}.take {})", "drop": "({}.drop {})",
        "append": "({} ++ {})"}


WORD_OPS = {"wadd": "add", "wsub": "sub", "wmul": "mul"}


_WORD_SYM = {"wadd": "+", "wsub": "-", "wmul": "*"}


def _lean_word(t: Term, signed) -> str:
    """Word arithmetic as exact `Nat` (`Int` if signed) arithmetic on the leaves' values; an operation with a result
    type truncates once, `BitVec.ofNat w (...)`, and reads back `.toNat` where it is an operand."""
    # Proofs can ignore the truncation: by `foldl_ofNat_toNat` in Structured.lean, a fold of this form computes the
    # exact `Nat` sum as long as no intermediate value reaches `2 ^ w`.
    if t.op in WORD_OPS:
        s = t.args[2][1] if t.args[2] else signed
        v = f"({_lean_word(t.args[0], s)} {_WORD_SYM[t.op]} {_lean_word(t.args[1], s)})"
        if not t.args[2]:
            return v
        bv = f"(BitVec.{'ofInt' if s else 'ofNat'} {t.args[2][0]} {v})"
        return bv if signed is None else f"({bv}.{'toInt' if signed else 'toNat'})"
    if t.op == "lit":
        return f"({t.args[0]})"
    return f"({lean(t)}.{'toInt' if signed else 'toNat'})"


def lean(t: Term) -> str:
    o, a = t.op, t.args
    if o in WORD_OPS:
        return _lean_word(t, None)
    if o == "var" or o == "opaque":
        return a[0]
    if o == "lit":
        return ("true" if a[0] else "false") if isinstance(a[0], bool) else str(a[0])
    if o == "list":
        return "[" + ", ".join(lean(e) for e in a[0]) + "]"
    if o == "headD":
        return f"({lean(a[0])}.headD default)"
    if o == "tail":
        return f"({lean(a[0])}.tail)"
    if o == "not":
        return f"(!{lean(a[0])})"
    if o == "applyAt":                                  # k, binder, body, xs
        return f"(applyAt {lean(a[0])} (fun {a[1]} => {lean(a[2])}) {lean(a[3])})"
    if o == "zipWith":                                  # x binder, y binder, body, xs, ys
        return f"(List.zipWith (fun {a[0]} {a[1]} => {lean(a[2])}) {lean(a[3])} {lean(a[4])})"
    return _BIN[o].format(lean(a[0]), lean(a[1]))


# ---- evaluation: Lean's semantics on concrete values ---------------------------------------------------------

def _bit(v: Any):
    if isinstance(v, Expr) and v.typ.width > 1:          # Lean prints these as Bool operations
        raise StepError("^ & | ~ apply to single bits in a step; words use add / sub / mul")
    return Const(1 if v else 0, Bool()) if isinstance(v, bool) else v


def _word(t: Term, sc: "_Scope", ws) -> Any:
    """Hardware of word arithmetic: operands are words of the result type's signedness, or ints; a sized operation
    is fitted to its type."""
    if t.op in WORD_OPS:
        w, s = t.args[2] or ws
        x, y = _word(t.args[0], sc, (w, s)), _word(t.args[1], sc, (w, s))
        if t.op == "wsub" and not s:
            raise StepError("sub under an unsigned result type: Spire's unsigned - wraps")
        v = x + y if t.op == "wadd" else x - y if t.op == "wsub" else x * y
        return fit_width(as_expr(v), (SInt if s else UInt)(w)) if t.args[2] else v
    v = _ev(t, sc)
    if isinstance(v, int) and (v >= 0 or ws[1]):
        return v
    if not isinstance(v, Expr) or v.typ.width < 2 or bool(getattr(v.typ, "signed", False)) != ws[1]:
        raise StepError(f"word arithmetic needs {'signed' if ws[1] else 'unsigned'} words of 2+ bits (or ints) as its "
                        f"result type; got {v!r}")
    return v


class _Scope:
    """Variables in scope, and the value of every term node already evaluated in it or in an enclosing scope: a node
    the step used twice (``t = x ^ y`` read in two places, also inside a lambda) yields one gate, as in the step."""
    __slots__ = ("vars", "done", "parent")

    def __init__(self, vars: Dict[str, Any], parent: "_Scope | None" = None):
        self.vars, self.done, self.parent = vars, {}, parent

    def inner(self, **binders: Any) -> "_Scope":
        return _Scope({**self.vars, **binders}, self)


def evaluate(t: Term, env: Dict[str, Any]) -> Any:
    """Value of `t` with the variables of `env`: lists for arrays, Spire expressions for bits, ints for indices."""
    return _ev(t, _Scope(env))


def _ev(t: Term, sc: _Scope) -> Any:
    s = sc
    while s is not None:
        if id(t) in s.done:
            return s.done[id(t)]
        s = s.parent
    sc.done[id(t)] = v = _ev1(t, sc)
    return v


def _ev1(t: Term, sc: _Scope) -> Any:
    o, a = t.op, t.args
    if o == "var":
        return sc.vars[a[0]]
    if o == "lit":
        return a[0]
    if o == "list":
        return [_ev(e, sc) for e in a[0]]
    if o == "opaque":
        raise StepError(f"step uses a value outside the traced vocabulary: {a[0]}")
    if o == "headD":
        xs = _ev(a[0], sc)
        if not xs:                                      # Lean reads `default`: the schedule runs past the data
            raise StepError("step reads the head of an empty list")
        return xs[0]
    if o == "tail":
        return _ev(a[0], sc)[1:]
    if o == "cons":
        return [_ev(a[0], sc)] + _ev(a[1], sc)
    if o == "take":
        return _ev(a[0], sc)[:_ev(a[1], sc)]
    if o == "drop":
        return _ev(a[0], sc)[_ev(a[1], sc):]
    if o == "append":
        return _ev(a[0], sc) + _ev(a[1], sc)
    if o == "applyAt":                                  # Structured.applyAt: f applied at k, identity past the end
        k, xs = _ev(a[0], sc), _ev(a[3], sc)
        return xs[:k] + _ev(a[2], sc.inner(**{a[1]: xs[k:]})) if k <= len(xs) else xs
    if o == "zipWith":
        xs, ys = _ev(a[3], sc), _ev(a[4], sc)
        return [_ev(a[2], sc.inner(**{a[0]: x, a[1]: y})) for x, y in zip(xs, ys)]
    if o == "not":
        return ~_bit(_ev(a[0], sc))
    if o in WORD_OPS:
        return _word(t, sc, None)
    x, y = _ev(a[0], sc), _ev(a[1], sc)
    if o == "xor":
        return _bit(x) ^ _bit(y)
    if o == "and":
        return _bit(x) & _bit(y)
    if o == "or":
        return _bit(x) | _bit(y)
    if o == "add":
        return x + y
    if o == "div":
        return x // y if y else 0                       # Nat division: n / 0 = 0
    if o == "mod":
        return x % y if y else x                        # Nat remainder: n % 0 = n
    raise StepError(f"unknown operation {o}")


# ---- concrete values ----------------------------------------------------------------------------------------

def to_list(x: Any) -> Any:
    """A structured value as nested lists of bits (a scalar slice or scalar fold is a bit)."""
    from spire.design_db.lean.structured.ir import IRComposite
    if isinstance(x, IRComposite) and x.depth() > 0:
        return [to_list(p) for p in x.parts]
    if isinstance(x, (list, tuple)):
        return [to_list(p) for p in x]
    return x
