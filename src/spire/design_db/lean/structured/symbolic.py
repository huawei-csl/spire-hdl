"""A traced step as a term: the body of a `Fold`/`Scan` step, recorded once by `combinators.trace_term`.

The term is the single source of a structured step. `evaluate` gives it its meaning on concrete values, with the
semantics of the Lean definitions it prints to (`applyAt` is the identity past the end, `Nat` division by zero is 0):
that builds the hardware, one evaluation per schedule entry. `lean` prints it: that is the `stepAt` of the Lean
model.

The term language covers the list structure only: `headD`, `tail`, `cons`, `applyAt`, `take`, `drop`, `append`,
`zipWith`, and `Nat` arithmetic on schedule positions. Leaves are Spire expressions. While tracing, a leaf of the
accumulator or of a schedule element is a `SymLeaf`, typed like the wire it stands for, and a step combines leaves
with Spire's own operators and `fit_width`; such an expression is one `expr` term. Its hardware is the expression
rebuilt on the entry's concrete leaves. Its Lean text is `Bool` algebra for bits, and for words the exact `Nat`/`Int`
value of the leaves truncated once per `fit_width`, `BitVec.ofNat w (s.toNat + a.toNat * b.toNat)`: literally what
Spire's widening arithmetic followed by the fit computes.
"""
from __future__ import annotations

import operator
from typing import Any, Dict

from spire.expr import Const, Expr, HDLType, Op1, Op2, Resize, Signal, fit_width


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


class SymLeaf(Expr):
    """A leaf of the accumulator or of a schedule element while tracing: a Spire expression of the leaf's type with
    no wire behind it, named by the list term that selects it (`(H.headD default)`). Spire's operators build
    ordinary nodes over it; it never reaches emission."""

    def __init__(self, typ: HDLType, term: Term):
        super().__init__(typ)
        self.term = term

    def as_expr(self) -> Expr:                          # a leaf is never wrapped into a shared wire
        return self


def var(name: str) -> Term:
    return Term("var", name)


def as_term(x: Any) -> Term:
    """A value met while tracing: a term stays, an int or bool is a literal, a list a list literal, a Spire
    expression over symbolic leaves an `expr`; anything else is opaque (printed as-is, never evaluated)."""
    if isinstance(x, Term):
        return x
    if isinstance(x, Expr):
        return Term("expr", x) if _symbolic(x) else Term("opaque", str(x))
    if isinstance(x, bool) or isinstance(x, int):
        return Term("lit", x)
    if isinstance(x, (list, tuple)):
        return Term("list", [as_term(e) for e in x])
    return Term("opaque", str(x))


_WORD, _BITS = ("+", "-", "*"), ("&", "|", "^")


def _symbolic(e: Expr) -> bool:
    """Whether `e` is built over symbolic leaves; refuses the nodes a step cannot print."""
    if isinstance(e, SymLeaf):
        return True
    if isinstance(e, Const):
        return False
    if isinstance(e, Signal):                           # a wire Spire created while tracing: see its driver
        return e._driver is not None and _symbolic(e._driver)
    if isinstance(e, Resize):
        kids, ok = (e.a,), True
    elif isinstance(e, Op1):
        kids, ok = (e.a,), e.op == "~"
    elif isinstance(e, Op2):
        kids, ok = (e.a, e.b), e.op in _WORD + _BITS
    else:
        kids, ok = (), False
    sym = [_symbolic(k) for k in kids]
    if any(sym) and not ok:
        raise TypeError(f"a structured step supports + - *, & | ^ ~ and fit_width on its leaves; "
                        f"not {type(e).__name__} {getattr(e, 'op', '')}".rstrip())
    return any(sym)


# ---- Lean text ------------------------------------------------------------------------------------------------------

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


# ---- evaluation: Lean's semantics on concrete values ---------------------------------------------------------

class _Scope:
    """Variables in scope, and the value of every term node already evaluated in it or in an enclosing scope: a node
    the step used twice (``t = x ^ y`` read in two places, also inside a lambda) yields one gate, as in the step."""
    __slots__ = ("vars", "done", "parent")

    def __init__(self, vars: Dict[str, Any], parent: "_Scope | None" = None):
        self.vars, self.done, self.parent = vars, {}, parent

    def inner(self, **binders: Any) -> "_Scope":
        return _Scope({**self.vars, **binders}, self)

    def memo(self, key: Any, build) -> Any:
        s = self
        while s is not None:
            if key in s.done:
                return s.done[key]
            s = s.parent
        self.done[key] = v = build()
        return v


def evaluate(t: Term, env: Dict[str, Any]) -> Any:
    """Value of `t` with the variables of `env`: lists for arrays, Spire expressions for leaves, ints for indices."""
    return _ev(t, _Scope(env))


def _ev(t: Term, sc: _Scope) -> Any:
    return sc.memo(id(t), lambda: _ev1(t, sc))


def _ev1(t: Term, sc: _Scope) -> Any:
    o, a = t.op, t.args
    if o == "var":
        return sc.vars[a[0]]
    if o == "lit":
        return a[0]
    if o == "list":
        return [_ev(e, sc) for e in a[0]]
    if o == "expr":
        return _hw(a[0], sc)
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
    x, y = _ev(a[0], sc), _ev(a[1], sc)
    if o == "add":
        return x + y
    if o == "mul":
        if type(x) is not int or type(y) is not int or x < 0 or y < 0:
            raise StepError("position multiplication requires natural numbers")
        return x * y
    if o == "div":
        return x // y if y else 0                       # Nat division: n / 0 = 0
    if o == "mod":
        return x % y if y else x                        # Nat remainder: n % 0 = n
    raise StepError(f"unknown operation {o}")


_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "&": operator.and_, "|": operator.or_,
        "^": operator.xor}


def _hw(e: Expr, sc: _Scope) -> Any:
    """The leaf expression rebuilt on the entry's concrete leaves, through Spire's operators; a node the step used
    twice yields one gate."""
    if isinstance(e, SymLeaf):
        return _ev(e.term, sc)
    if isinstance(e, Const):
        return e
    if isinstance(e, Signal):
        return _hw(e._driver, sc)

    def build():
        if isinstance(e, Op1):
            return ~_hw(e.a, sc)
        if isinstance(e, Resize):
            a = _hw(e.a, sc)
            return fit_width(a, HDLType(e.to_width, signed=a.typ.signed))
        return _OPS[e.op](_hw(e.a, sc), _hw(e.b, sc))
    return sc.memo(id(e), build)


# ---- concrete values ----------------------------------------------------------------------------------------

def to_list(x: Any) -> Any:
    """A structured value as nested lists of bits (a scalar slice or scalar fold is a bit)."""
    from spire.design_db.lean.structured.ir import IRComposite
    if isinstance(x, IRComposite) and x.depth() > 0:
        return [to_list(p) for p in x.parts]
    if isinstance(x, (list, tuple)):
        return [to_list(p) for p in x]
    return x
