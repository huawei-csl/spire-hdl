"""A structured step is traced once into a term; the fold's hardware is that term evaluated over the schedule and its
Lean model is the same term printed, so the two cannot disagree. The placeholder refuses plain-Python decisions, which
tracing would otherwise fix silently for every schedule entry."""
from __future__ import annotations

import pytest

from spire.expr import UInt
from spire.ir import Netlist
from spire.simulator import Simulator
from spire.design_db.lean.bridge import LeanExportOptions, netlist_to_lean, netlist_ports
from spire.design_db.lean.structured import Fold, IRComposite, apply_at, cons, head, tail
from spire.design_db.lean.structured.symbolic import StepError


def compress(r):
    c0, rest = head(r), tail(r)
    x, c0 = head(c0), tail(c0)
    y, c0 = head(c0), tail(c0)
    z, c0 = head(c0), tail(c0)
    return cons(cons(x ^ y ^ z, c0), cons(cons((x & y) | (z & (x ^ y)), head(rest)), tail(rest)))


def mul3(step, sched=(2, 3)):
    """A 3×3 compressor-tree multiplier whose fold applies `step` along `sched`."""
    net = Netlist("mul3", with_clock=False, with_reset=False)
    a, b = net.input(UInt(3), "a"), net.input(UInt(3), "b")
    cols = [[a[i] & b[j] for j in range(3) for i in range(3) if i + j == k] for k in range(6)]
    heap = Fold(step, IRComposite(cols), list(sched))
    p = net.output(UInt(6), "p")
    p <<= heap[:, 0] + heap[:, 1]
    return net


def translate(net):
    return netlist_to_lean(net, options=LeanExportOptions(namespace="C", ports=netlist_ports(net)))


def test_hardware_from_the_traced_term_multiplies():
    net = mul3(lambda H, k: apply_at(H, k, compress))
    assert "applyAt k" in translate(net)
    sim = Simulator(net)
    for a in range(8):
        for b in range(8):
            sim.set("a", a); sim.set("b", b); sim.eval()
            assert sim.get("p") == a * b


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
    net = mul3(step)
    step_def = lambda text: next(block for block in text.split("\ndef ") if block.startswith("stepAt"))
    before = step_def(translate(net))
    cfg["col"] = 2
    assert step_def(translate(net)) == before and "applyAt k " in before


def test_schedule_past_the_data_is_an_error():
    with pytest.raises(StepError, match="head of an empty list"):
        mul3(lambda H, k: apply_at(H, k, compress), sched=(2, 3, 3))
