"""Symbolic-substitution evaluator.

Concrete-integer evaluation of an Expr DAG under a ``{Signal -> int}`` environment. Used by
``extract_transition_table`` to enumerate (state_value × input_combination) transitions when reconstructing the
FSM's transition table from ``reg._driver``.

Values are bit patterns of the node's width, as in the simulator (docs/README_semantics.md §2). Operators read a
signed operand as its two's-complement value, so a negative intermediate like ``state - 1`` keeps its meaning.

Auto-shared CSE wires (``_auto_generated=True``) are transparently followed via ``signal._driver``; user-named
signals must appear in the ``env`` dict or raise.
"""
from __future__ import annotations

from typing import Iterable

from spire.expr import (
    Concat, Const, Expr, Op1, Op2, Resize, Signal, Slice, Ternary,
)
from spire.visitor import ExprVisitor

# Bindings are passed as an iterable of (Signal, int) pairs because Signal overrides ``__eq__`` to build an Op2 Expr,
# so Signals can't be dict keys.
Bindings = Iterable[tuple[Signal, int]]


def _mask(width: int) -> int:
    return (1 << width) - 1 if width > 0 else 0


def _decode(e: Expr, pattern: int) -> int:
    """The integer a bit pattern of ``e`` stands for."""
    w = e.typ.width
    pattern &= _mask(w)
    return pattern - (1 << w) if e.typ.signed and w and pattern >> (w - 1) else pattern


def _apply_op1(op: str, a: int, width: int) -> int:
    if op == "~":  return (~a) & _mask(width)
    if op == "!":  return 0 if a else 1
    if op == "-":  return (-a) & _mask(width)
    raise NotImplementedError(f"Op1 op={op!r} not supported by evaluator")


def _apply_op2(op: str, a: int, b: int, width: int) -> int:
    m = _mask(width)
    if op == "&":    return (a & b) & m
    if op == "|":    return (a | b) & m
    if op == "^":    return (a ^ b) & m
    if op == "nand": return (~(a & b)) & m
    if op == "+":    return (a + b) & m
    if op == "-":    return (a - b) & m
    if op == "*":    return (a * b) & m
    if op == "==":   return 1 if a == b else 0
    if op == "!=":   return 0 if a == b else 1
    if op == "<":    return 1 if a <  b else 0
    if op == "<=":   return 1 if a <= b else 0
    if op == ">":    return 1 if a >  b else 0
    if op == ">=":   return 1 if a >= b else 0
    if op == "<<":   return (a << b) & m
    if op == ">>":   return (a >> b) & m
    raise NotImplementedError(f"Op2 op={op!r} not supported by evaluator")


class _Eval(ExprVisitor[int]):
    """Concrete evaluator; one instance per (expr, env) call.

    The visitor caches per-node so shared sub-Exprs are computed only once, which matters for deeply-nested mux
    trees built from `switch_/case_`.
    """

    def __init__(self, bindings: Bindings) -> None:
        super().__init__()
        # Keyed by id(signal) so we don't trigger Signal.__eq__ (which builds an Op2 Expr rather than returning a
        # bool).
        self._env: dict[int, int] = {id(s): int(v) for s, v in bindings}

    def _value(self, e: Expr) -> int:
        return _decode(e, self.visit(e))

    def visit_const(self, e: Const) -> int:
        return e.value & _mask(e.typ.width) if e.typ.width > 0 else 0

    def visit_signal(self, e: Signal) -> int:
        sid = id(e)
        if sid in self._env:
            return self._env[sid]
        if e._driver is not None:
            return self._value(e._driver) & _mask(e.typ.width)
        raise ValueError(f"evaluator: signal {e.name!r} has no value in env and no driver")

    def visit_op1(self, e: Op1) -> int:
        return _apply_op1(e.op, self._value(e.a), e.typ.width)

    def visit_op2(self, e: Op2) -> int:
        if e.op in ("<<", ">>"):   # logical shift of the pattern by an unsigned amount
            return _apply_op2(e.op, self.visit(e.a), self.visit(e.b), e.typ.width)
        return _apply_op2(e.op, self._value(e.a), self._value(e.b), e.typ.width)

    def visit_ternary(self, e: Ternary) -> int:
        return self._value(e.a if self.visit(e.sel) else e.b) & _mask(e.typ.width)

    def visit_slice(self, e: Slice) -> int:
        return (self.visit(e.a) >> e.start) & _mask(e.typ.width)

    def visit_resize(self, e: Resize) -> int:
        return self._value(e.a) & _mask(e.to_width)

    def visit_concat(self, e: Concat) -> int:
        # Concat is LSB-first in spire: parts[0] occupies the low bits.
        out = 0
        shift = 0
        for p in e.parts:
            out |= (self.visit(p) & _mask(p.typ.width)) << shift
            shift += p.typ.width
        return out


def eval_with(expr: Expr, bindings: Bindings) -> int:
    """Top-level entry point: evaluate ``expr`` under ``bindings``.

    Bindings is an iterable of ``(Signal, int)`` pairs (a list of tuples, not a dict — see the module-level
    ``Bindings`` type alias for the rationale). Raises ``ValueError`` if any referenced signal is unbound and has
    no driver to fall back to.
    """
    return _Eval(bindings).visit(expr)
