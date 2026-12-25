"""A structured step is traced once into a term; the fold's hardware is that term evaluated over the schedule and its
Lean model is the same term printed, so the two cannot disagree. The placeholder refuses plain-Python decisions, which
tracing would otherwise fix silently for every schedule entry."""
from __future__ import annotations

import pytest

from spire.expr import UInt
from spire.ir import SpireIR
from spire.simulator import Simulator
from spire.design_db.lean.bridge import LeanExportOptions, ir_to_lean, ir_ports
from spire.structured import Fold, IRComposite, apply_at, cons, head, tail
from spire.structured.symbolic import StepError


def compress(r):
    c0, rest = head(r), tail(r)
    x, c0 = head(c0), tail(c0)
    y, c0 = head(c0), tail(c0)
    z, c0 = head(c0), tail(c0)
    return cons(cons(x ^ y ^ z, c0), cons(cons((x & y) | (z & (x ^ y)), head(rest)), tail(rest)))


def mul3(step, sched=(2, 3)):
    """A 3×3 compressor-tree multiplier whose fold applies `step` along `sched`."""
    ir = SpireIR("mul3")
    a, b = ir.input(UInt(3), "a"), ir.input(UInt(3), "b")
    cols = [[a[i] & b[j] for j in range(3) for i in range(3) if i + j == k] for k in range(6)]
    heap = Fold(step, IRComposite(cols), list(sched))
    p = ir.output(UInt(6), "p")
    p <<= heap[:, 0] + heap[:, 1]
    return ir


def translate(ir):
    return ir_to_lean(ir, options=LeanExportOptions(namespace="C", ports=ir_ports(ir)))


def test_hardware_from_the_traced_term_multiplies():
    ir = mul3(lambda H, k: apply_at(H, k, compress))
    assert "applyAt k" in translate(ir)
    sim = Simulator(ir)
    for a in range(8):
        for b in range(8):
            sim.set("a", a); sim.set("b", b); sim.eval()
            assert sim.get("p") == a * b


def flip_positions(position):
    """Invert three selected bits of a six-bit input."""
    ir = SpireIR("flip_positions")
    x = ir.input(UInt(6), "x")
    y = ir.output(UInt(6), "y")

    def step(bits, k):
        return apply_at(bits, position(k), lambda r: cons(~head(r), tail(r)))

    y <<= Fold(step, IRComposite([x[i] for i in range(6)]), [0, 1, 2])
    return ir


@pytest.mark.parametrize("position, mask", [
    (lambda k: k * 2, 0b010101),
    (lambda k: 2 * k + 1, 0b101010),
    (lambda k: k * k, 0b010011),
])
def test_position_products_round_trip(position, mask):
    from spire.design_db.lean.ir_json import decode, encode

    ir = flip_positions(position)
    restored, _ = decode(encode(ir, {}))
    assert " * " in translate(restored)
    assert "*" not in restored.to_verilog()
    sim = Simulator(restored)
    for x in range(64):
        assert sim.set("x", x).eval().get("y") == x ^ mask


@pytest.mark.parametrize("stride", [-1, True, [1]])
def test_position_product_requires_natural_numbers(stride):
    with pytest.raises(StepError, match="natural numbers"):
        flip_positions(lambda k: k * stride)


@pytest.mark.parametrize("step", [
    lambda H, k: apply_at(H, k, compress) if k == 3 else H,         # branch on the index
    lambda H, k: apply_at(H, k, compress) if H else H,              # truth value of the accumulator
    lambda H, k: apply_at(H, len(H) - 4, compress),                 # size of the accumulator
    lambda H, k: apply_at(H, k, lambda r: cons(head(r) and head(tail(r)), tail(r))),   # Python `and` on bits
])
def test_plain_python_decisions_are_refused(step):
    with pytest.raises(TypeError, match="cannot branch on, compare or measure"):
        mul3(step)


def test_state_changed_after_construction_does_not_split_hardware_and_model():
    """The term is fixed when the fold is built: a later change of what the step reads affects neither side."""
    cfg = {"col": None}
    step = lambda H, k: apply_at(H, k if cfg["col"] is None else cfg["col"], compress)
    ir = mul3(step)
    step_def = lambda text: next(block for block in text.split("\ndef ") if block.startswith("stepAt"))
    before = step_def(translate(ir))
    cfg["col"] = 2
    assert step_def(translate(ir)) == before and "applyAt k " in before


def test_schedule_past_the_data_is_an_error():
    with pytest.raises(StepError, match="head of an empty list"):
        mul3(lambda H, k: apply_at(H, k, compress), sched=(2, 3, 3))


def test_legacy_structured_imports_share_the_same_nodes():
    from spire.design_db.lean import structured as legacy
    from spire.design_db.lean.structured.ir import Fold as LegacyFold
    from spire.design_db.lean.structured.symbolic import Term as LegacyTerm
    from spire.structured.symbolic import Term

    assert legacy.Fold is LegacyFold is Fold
    assert legacy.IRComposite is IRComposite and LegacyTerm is Term
    assert "stepAt" in legacy.trace_step(lambda h, k: h)
