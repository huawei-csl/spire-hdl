"""Symbolic evaluator (Step 5 of the FSM-encoding-search plan)."""
from __future__ import annotations

import pytest

from spire.optimize.fsm._evaluator import eval_with
from spire.expr import Bool, Const, SInt, UInt, cat, fit_width, mux
from spire.ir import SpireIR
from spire.simulator import Simulator


def test_const_returns_value():
    assert eval_with(Const(7, UInt(8)), {}) == 7
    assert eval_with(Const(0, UInt(1)), {}) == 0


def test_const_width_masked():
    # Out-of-range Const values are rejected at construction, so the evaluator can never see one.
    with pytest.raises(ValueError, match="not representable"):
        Const(0x123, UInt(8))
    assert eval_with(Const(0x23, UInt(8)), {}) == 0x23


def test_op2_add_with_signal_binding():
    m = SpireIR("t", with_clock=False, with_reset=False)
    a = m.input(UInt(8), "a")
    b = m.input(UInt(8), "b")
    expr = a + b
    assert eval_with(expr, [(a, 3), (b, 5)]) == 8


def test_op2_add_wraps_at_width():
    m = SpireIR("t", with_clock=False, with_reset=False)
    a = m.input(UInt(8), "a")
    b = m.input(UInt(8), "b")
    # spire's `+` widens to 9 bits (no wrap at 300); a RAW 8-bit node must wrap.
    assert eval_with(a + b, [(a, 200), (b, 100)]) == 300
    from spire.expr import HDLType, Op2
    assert eval_with(Op2(a, b, "+", HDLType(8, False)), [(a, 200), (b, 100)]) == 44


def test_op2_logical_ops():
    m = SpireIR("t", with_clock=False, with_reset=False)
    a = m.input(UInt(4), "a")
    b = m.input(UInt(4), "b")
    assert eval_with(a & b, [(a, 0b1100), (b, 0b1010)]) == 0b1000
    assert eval_with(a | b, [(a, 0b1100), (b, 0b1010)]) == 0b1110
    assert eval_with(a ^ b, [(a, 0b1100), (b, 0b1010)]) == 0b0110


def test_op2_compare():
    m = SpireIR("t", with_clock=False, with_reset=False)
    a = m.input(UInt(8), "a")
    b = m.input(UInt(8), "b")
    assert eval_with(a == b, [(a, 5), (b, 5)]) == 1
    assert eval_with(a == b, [(a, 5), (b, 6)]) == 0
    assert eval_with(a < b, [(a, 3), (b, 5)]) == 1
    assert eval_with(a < b, [(a, 5), (b, 3)]) == 0


def test_ternary_picks_branch():
    m = SpireIR("t", with_clock=False, with_reset=False)
    sel = m.input(Bool(), "sel")
    a = m.input(UInt(8), "a")
    b = m.input(UInt(8), "b")
    expr = mux(sel, a, b)
    assert eval_with(expr, [(sel, 1), (a, 99), (b, 0)]) == 99
    assert eval_with(expr, [(sel, 0), (a, 99), (b, 0)]) == 0


def test_signal_with_driver_is_followed():
    """If a Signal isn't in env but has a driver, the evaluator follows it."""
    m = SpireIR("t", with_clock=False, with_reset=False)
    a = m.input(UInt(8), "a")
    w = m.wire(UInt(8), "w")
    w <<= a + 1
    # Only bind 'a' — 'w' should be computed from its driver.
    assert eval_with(w, [(a, 7)]) == 8


def test_unbound_signal_raises():
    m = SpireIR("t", with_clock=False, with_reset=False)
    a = m.input(UInt(8), "a")
    with pytest.raises(ValueError, match="no value in env"):
        eval_with(a, [])


def test_nested_mux_chain():
    """A switch_/case_-style nested mux over a 4-state selector."""
    m = SpireIR("t", with_clock=False, with_reset=False)
    sel = m.input(UInt(2), "sel")
    expr = mux(sel == 0, 10,
           mux(sel == 1, 20,
           mux(sel == 2, 30, 40)))
    assert eval_with(expr, [(sel, 0)]) == 10
    assert eval_with(expr, [(sel, 1)]) == 20
    assert eval_with(expr, [(sel, 2)]) == 30
    assert eval_with(expr, [(sel, 3)]) == 40


def test_concat_lsb_first():
    """cat(a, b) places a in lower bits, b in upper."""
    m = SpireIR("t", with_clock=False, with_reset=False)
    a = m.input(UInt(2), "a")
    b = m.input(UInt(2), "b")
    expr = cat(a, b)                          # 4-bit, a is low
    assert eval_with(expr, [(a, 0b01), (b, 0b10)]) == 0b1001
    assert eval_with(expr, [(a, 0b11), (b, 0b00)]) == 0b0011


def test_signed_intermediates_keep_their_value():
    """A difference is signed, so a wider parent, a comparison and a mux must read it as negative."""
    m = SpireIR("t", with_clock=False, with_reset=False)
    a, b = m.input(UInt(3), "a"), m.input(UInt(3), "b")
    exprs = [fit_width(a - b, SInt(8)), (a - b) < 0, (a - b) * 3, mux(a < b, a - b, b), (a - b) >> 1]
    sim = Simulator(m)
    for x in range(8):
        for y in range(8):
            sim.set("a", x).set("b", y).eval()
            assert [eval_with(e, [(a, x), (b, y)]) for e in exprs] == [sim.peek(e) for e in exprs]
