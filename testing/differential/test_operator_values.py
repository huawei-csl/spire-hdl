"""Exact values of the arithmetic operators: the simulated result, read by the result's own type, must equal the integer
result for every input (docs/README_semantics.md §2). The conformance tests next to this one compare backends with the
simulator; this one checks the simulator and the result types themselves, exhaustively at small widths."""
from __future__ import annotations

import itertools
import operator

import pytest

from spire.control_structures import case_, default, switch_
from spire.expr import SInt, UInt, as_expr, fit_width, mux, reinterpret
from spire.passes.selection_emission import MODES, selection_topology
from spire.reduce import max_, min_
from spire.selection_analysis import collect_chain
from spire.simulator import Simulator

from .harness import diff_sim_vs_aiger, diff_sim_vs_verilog, exhaustive, fresh_ir, output_like

T = {"u": UInt, "s": SInt}
SIGNS = ["uu", "ss", "us", "su"]
WIDTHS = [(1, 1), (3, 3), (4, 2), (2, 4)]


def values(kind, w):
    return range(1 << w) if kind == "u" else range(-(1 << (w - 1)), 1 << (w - 1))


def signed(pattern, w):
    return pattern - (1 << w) if pattern >> (w - 1) else pattern


def check(types, build, exact, name="v"):
    """`build(*inputs)` simulates to `exact(*integers)` and every backend agrees; returns the result type."""
    m = fresh_ir(name)
    names = "abcd"[:len(types)]
    ins = [m.input(T[k](w), n) for n, (k, w) in zip(names, types)]
    y = output_like(m, build(*ins), "y")
    sim = Simulator(m)
    for vals in itertools.product(*(values(*t) for t in types)):
        for n, v in zip(names, vals):
            sim.set(n, v)
        sim.eval()
        assert sim.get("y") == exact(*vals), (types, vals)
    vectors = exhaustive(*(w for _, w in types))
    assert not diff_sim_vs_verilog(m, names, vectors)[0]
    assert diff_sim_vs_aiger(m, names, vectors) == []
    return y.typ


@pytest.mark.parametrize("signs", SIGNS)
@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul], ids=["add", "sub", "mul"])
def test_arithmetic_is_exact(op, signs):
    for wa, wb in WIDTHS:
        check([(signs[0], wa), (signs[1], wb)], op, op)


@pytest.mark.parametrize("signs", SIGNS)
def test_mux_keeps_the_selected_value(signs):
    for wa, wb in WIDTHS:
        types = [("u", 1), (signs[0], wa), (signs[1], wb)]
        check(types, mux, lambda s, a, b: a if s else b)


def test_invert_and_negate():
    for w in (1, 2, 4):
        assert check([("s", w)], operator.invert, operator.invert) == SInt(w)
        check([("u", w)], operator.invert, lambda a: ~a % (1 << w))
        for k in "us":
            check([(k, w)], operator.neg, operator.neg)
            check([(k, w)], lambda a: ~a + 1, (lambda a: -a) if k == "s" else (lambda a: ~a % (1 << w) + 1))


@pytest.mark.parametrize("op", [operator.and_, operator.or_, operator.xor], ids=["and", "or", "xor"])
def test_bitwise(op):
    for wa, wb in WIDTHS:
        w = max(wa, wb)
        ss = [("s", wa), ("s", wb)]
        assert check(ss, op, op) == SInt(w)
        check(ss, lambda a, b: fit_width(op(a, b), SInt(w + 3)), op)            # parents see the signed value
        check(ss, lambda a, b: op(a, b) + a, lambda a, b: op(a, b) + a)
        check(ss, lambda a, b: op(a, b) < b, lambda a, b: op(a, b) < b)
        check(ss, lambda a, b: op(a, b) >> 1, lambda a, b: signed((op(a, b) % (1 << w)) >> 1, w))   # logical shift
        for signs in ("uu", "us", "su"):                                        # any unsigned operand: the bit pattern
            check([(signs[0], wa), (signs[1], wb)], op, lambda a, b: op(a, b) % (1 << w))
    check([("s", 3)], lambda a: a ^ -1, operator.invert)


def test_result_types():
    m = fresh_ir("t")
    u, s, u9 = m.input(UInt(8), "u"), m.input(SInt(8), "s"), m.input(UInt(9), "u9")
    sel = m.input(UInt(1), "sel")
    for e, t in [(u + u, UInt(9)), (s + s, SInt(9)), (u + s, SInt(10)), (s + u, SInt(10)), (u9 + s, SInt(11)),
                 (u - u, SInt(9)), (s - s, SInt(9)), (u - s, SInt(10)), (u - 1, SInt(9)), (s + 1, SInt(9)),
                 (-u, SInt(9)), (~s, SInt(8)), (~u, UInt(8)), (u * s, SInt(16)), (mux(sel, u, u9), UInt(9)),
                 (mux(sel, u, s), SInt(9)), (mux(sel, s, 1), SInt(8)), (s & s, SInt(8)),
                 (s | u, UInt(8)), (s ^ -1, SInt(8)), (u & u9, UInt(9)), (s & 0xFF, UInt(8))]:
        assert (e.typ.width, e.typ.signed) == (t.width, t.signed)


def test_nested_expressions_are_exact():
    three = [("u", 3), ("u", 3), ("u", 3)]
    check(three, lambda a, b, c: (a - b) + c, lambda a, b, c: a - b + c)
    check(three, lambda a, b, c: a - (b - c), lambda a, b, c: a - (b - c))
    check(three, lambda a, b, c: (a - b) * c, lambda a, b, c: (a - b) * c)
    check(three, lambda a, b, c: (a - b) < c, lambda a, b, c: a - b < c)
    check(three[:2], lambda a, b: mux(a < b, a - b, a), lambda a, b: a - b if a < b else a)
    check(three[:2], lambda a, b: (a - b)[0:3] < 4, lambda a, b: (a - b) % 8 < 4)   # wrap, then compare


def test_constant_folding_of_negative_results():
    m = fresh_ir("fold")
    sel = m.input(UInt(1), "a")
    for i, e in enumerate([as_expr(3) - as_expr(5), ~as_expr(-3), as_expr(-3) & as_expr(-2), as_expr(-3) >> 1]):
        output_like(m, mux(sel, e, 0), f"y{i}")
    sim = Simulator(m)
    want = [sim.set("a", 1).eval().get(f"y{i}") for i in range(4)]
    assert want[:3] == [-2, 2, -4]
    m.to_verilog(simplify=True)   # rewrites the design in place
    assert [sim.set("a", 1).eval().get(f"y{i}") for i in range(4)] == want


@pytest.mark.parametrize("mode", MODES)
def test_selection_modes_keep_type_and_value(mode):
    """Every emission mode of a cascade over signed and mixed-sign arms reads the same as the plain mux chain."""
    def chain(sel, a, b):
        arms = [a - b, b, b - a, a]
        e = arms[-1]
        for i in reversed(range(3)):
            e = mux(sel == i, arms[i], e)
        return e

    def exact(sel, a, b):
        return [a - b, b, b - a, a][sel]

    types = [("u", 2), ("u", 3), ("u", 3)]
    assert check(types, selection_topology(mode)(chain), exact) == check(types, chain, exact)


def test_matrix_max_min_of_signed_and_mixed_items():
    for topology in ("tree", "matrix"):
        types = [("u", 3), ("u", 3)]
        check(types, lambda a, b: max_([a - b, b - a, -a], topology), lambda a, b: max(a - b, b - a, -a))
        check(types, lambda a, b: min_([a - b, b, a], topology), lambda a, b: min(a - b, b, a))


def as_signed(e):
    return reinterpret(e, SInt(e.typ.width))


def pick(sel, arms):
    e = arms[-1]
    for i in reversed(range(len(arms) - 1)):
        e = mux(sel == i, arms[i], e)
    return e


@pytest.mark.parametrize("mode", MODES)
def test_selection_modes_with_retyped_expressions(mode):
    """A `reinterpret` on top of a cascade, on its arms, on its default or inside its tail keeps its meaning."""
    s3 = lambda v: v - 8 if v & 4 else v
    types = [("u", 2), ("u", 3), ("u", 3)]
    topology = selection_topology(mode)
    check(types, topology(lambda s, a, b: as_signed(pick(s, [a, b, a ^ b, a & b]))),
          lambda s, a, b: s3([a, b, a ^ b, a & b][s]))
    check(types, topology(lambda s, a, b: pick(s, [as_signed(a), b, a, as_signed(a ^ b)])),
          lambda s, a, b: [s3(a), b, a, s3(a ^ b)][s])
    check(types, topology(lambda s, a, b: pick(s, [as_signed(e) for e in (a, b, a, a ^ b)])),
          lambda s, a, b: s3([a, b, a, a ^ b][s]))
    check(types, topology(lambda s, a, b: mux(s == 0, a, mux(s == 1, b, as_signed(pick(s - 2, [a, b, a]))))),
          lambda s, a, b: [a, b, s3(a), s3(b)][s])
    inner = selection_topology("onehot")(pick)                      # a rewritten cascade as another one's default
    check(types, topology(lambda s, a, b: pick(s, [as_signed(a), as_signed(b), inner(s - 2, [a - b, b - a, a])])),
          lambda s, a, b: [s3(a), s3(b), a - b, b - a][s])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("typ", [UInt(3), SInt(4), SInt(8)], ids=["u3", "s4", "s8"])
def test_mixed_sign_conditional_assignments(mode, typ):
    """Arms of different signedness stay one chain, so the requested topology applies, and values are only wrapped by
    the assigned signal."""
    m = fresh_ir("cond")
    s, a, b = m.input(UInt(2), "s"), m.input(UInt(3), "a"), m.input(SInt(3), "b")
    y, z = m.output(typ, "y"), m.output(typ, "z")

    def assign(out):
        with switch_(s):
            with case_(0):
                out <<= a
            with case_(1):
                out <<= b
            with case_(2):
                out <<= a - 1
            with default():
                out <<= 1

    assign(z)
    if typ.width > 3:                                # narrower signals truncate `a - 1`: not a single chain
        assert len(collect_chain(z._driver)[0]) >= 3
    with selection_topology(mode):
        assign(y)
    sim = Simulator(m)
    for sv, av, bv in itertools.product(range(4), range(8), range(-4, 4)):
        sim.set("s", sv).set("a", av).set("b", bv).eval()
        want = [av, bv, av - 1, 1][sv] % (1 << typ.width)
        assert [sim.get(n) % (1 << typ.width) for n in "yz"] == [want, want]
    assert not diff_sim_vs_verilog(m, "sab", exhaustive(2, 3, 3))[0]
