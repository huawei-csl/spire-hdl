"""Word arithmetic inside traced fold steps: `add(c, mul(a, b), UInt(w))` builds Spire's `+`/`*` fitted to `w` bits
in hardware and prints as `BitVec.ofNat w (c.toNat + a.toNat * b.toNat)` in Lean. Checked against a reference and
against the simulator by `#eval` (needs `lake` on PATH); misuse is refused when the fold is built."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

from spire.design_db.lean.bridge import (LeanExportOptions, interface_to_lean, lake_build, netlist_ports,
                                         netlist_to_lean, write_lean_project)
from spire.design_db.lean.structured import Fold, IRComposite, add, cons, head, mul, sub, tail, zip_with
from spire.design_db.lean.structured.symbolic import StepError
from spire.expr import Const, SInt, UInt
from spire.ir import Netlist
from spire.simulator import Simulator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_lean_bridge import _lean_eval  # noqa: E402

pytestmark = pytest.mark.lean   # needs lake: CI runs `pytest -m "not lean"`; run locally with `pytest -m lean`


def _check_lean(tmp_path, net, module, inputs, outputs, vectors):
    """Simulate `net` on `vectors`, compare with the Lean model's `eval`, return the simulated outputs as unsigned bit
    patterns (Lean reports `toNat`)."""
    ports = netlist_ports(net)
    text = netlist_to_lean(net, options=LeanExportOptions(namespace=module, ports=ports))
    (tmp_path / "Interface.lean").write_text(interface_to_lean(ports))
    (tmp_path / f"{module}.lean").write_text(text)
    write_lean_project(tmp_path, ["Interface", module])
    lake_build(tmp_path, module)
    width = {p["name"]: p["width"] for p in ports}
    sim, got = Simulator(net), []
    for vec in vectors:
        for n, v in vec.items():
            sim.set(n, v)
        sim.eval()
        got.append([sim.get(o) % 2 ** width[o] for o in outputs])
    assert _lean_eval(tmp_path, module, inputs, outputs, vectors) == got
    return text, got


def _mac_step(w, signed=False, minus=False):
    t = (SInt if signed else UInt)(w)

    def step(acc, e):                                     # acc: [s];  e: [a_l, b_l]
        s, a, b = head(acc), head(e), head(tail(e))
        return cons(sub(s, mul(a, b), t) if minus else add(s, mul(a, b), t), [])
    return step


def test_dot_product_fold(tmp_path):
    K = 4
    net = Netlist("dot", with_clock=False, with_reset=False)
    a = [net.input(UInt(8), f"a{l}") for l in range(K)]
    b = [net.input(UInt(8), f"b{l}") for l in range(K)]
    dot = Fold(_mac_step(18), IRComposite([Const(0, UInt(18))]), IRComposite([[a[l], b[l]] for l in range(K)]))
    s = net.output(UInt(18), "s")
    s <<= dot[0]
    rng = random.Random(1)
    vectors = [{f"{x}{l}": rng.randrange(256) for x in "ab" for l in range(K)} for _ in range(20)]
    inputs = {f"{x}{l}": 8 for x in "ab" for l in range(K)}
    text, got = _check_lean(tmp_path, net, "DotCircuit", inputs, ["s"], vectors)
    assert "(BitVec.ofNat 18 (" in text and ".toNat) * (" in text and "addUU" not in text
    assert got == [[sum(v[f"a{l}"] * v[f"b{l}"] for l in range(K)) % 2 ** 18] for v in vectors]


def test_matmul_outer_product_fold(tmp_path):
    N, K, W, OW = 2, 3, 4, 10
    net = Netlist("mm", with_clock=False, with_reset=False)
    A = IRComposite([[net.input(UInt(W), f"a{i}{l}") for l in range(K)] for i in range(N)])
    B = IRComposite([[net.input(UInt(W), f"b{l}{j}") for j in range(N)] for l in range(K)])

    def step(acc, e):                                     # e: (column l of A, row l of B)
        col, row = head(e), head(tail(e))
        return zip_with(lambda acc_row, x: zip_with(lambda c, y: add(c, mul(x, y), UInt(OW)), acc_row, row),
                        acc, col)

    zeros = IRComposite([[Const(0, UInt(OW)) for _ in range(N)] for _ in range(N)])
    Y = Fold(step, zeros, IRComposite([[A[:, l], B[l, :]] for l in range(K)]))
    outs = []
    for i in range(N):
        for j in range(N):
            o = net.output(UInt(OW), f"y{i}{j}")
            o <<= Y[i, j]
            outs.append(f"y{i}{j}")
    rng = random.Random(2)
    names = [f"a{i}{l}" for i in range(N) for l in range(K)] + [f"b{l}{j}" for l in range(K) for j in range(N)]
    vectors = [{n: rng.randrange(2 ** W) for n in names} for _ in range(15)]
    _, got = _check_lean(tmp_path, net, "MatmulCircuit", {n: W for n in names}, outs, vectors)
    for v, row in zip(vectors, got):
        assert row == [sum(v[f"a{i}{l}"] * v[f"b{l}{j}"] for l in range(K)) % 2 ** OW
                       for i in range(N) for j in range(N)]


def test_signed_multiply_subtract_fold(tmp_path):
    K = 3
    net = Netlist("smac", with_clock=False, with_reset=False)
    a = [net.input(SInt(6), f"a{l}") for l in range(K)]
    b = [net.input(SInt(6), f"b{l}") for l in range(K)]
    acc = Fold(_mac_step(14, signed=True, minus=True), IRComposite([Const(0, SInt(14))]),
               IRComposite([[a[l], b[l]] for l in range(K)]))
    s = net.output(SInt(14), "s")
    s <<= acc[0]
    rng = random.Random(3)
    vectors = [{f"{x}{l}": rng.randrange(64) for x in "ab" for l in range(K)} for _ in range(20)]
    text, got = _check_lean(tmp_path, net, "SmacCircuit", {f"{x}{l}": 6 for x in "ab" for l in range(K)}, ["s"],
                            vectors)
    assert "(BitVec.ofInt 14 (" in text and ".toInt) - (" in text and ".toInt) * (" in text
    signed = lambda u, w: u - (1 << w) if u >= 1 << (w - 1) else u
    for v, (out,) in zip(vectors, got):
        assert out == -sum(signed(v[f"a{l}"], 6) * signed(v[f"b{l}"], 6) for l in range(K)) % 2 ** 14


def _pairs(net, w=8, signed=False, K=2):
    t = SInt if signed else UInt
    return IRComposite([[net.input(t(w), f"a{l}"), net.input(t(w), f"b{l}")] for l in range(K)])


def test_misuse_is_refused():
    net = Netlist("t", with_clock=False, with_reset=False)
    over, init = _pairs(net), IRComposite([Const(0, UInt(18))])
    with pytest.raises(TypeError, match="needs its result type"):                # no type on the outermost op
        Fold(lambda acc, e: cons(add(head(acc), mul(head(e), head(tail(e)))), []), init, over)
    with pytest.raises(TypeError, match="SInt result type"):                     # unsigned sub
        Fold(lambda acc, e: cons(sub(head(acc), head(e), UInt(18)), []), init, over)
    with pytest.raises(StepError, match="unsigned result type"):                 # unsized sub under an unsigned add
        Fold(lambda acc, e: cons(add(head(acc), sub(head(e), 1), UInt(18)), []), init, over)
    with pytest.raises(StepError, match="needs signed words"):                   # operands differ from the type
        Fold(lambda acc, e: cons(add(head(acc), head(e), SInt(18)), []), IRComposite([Const(0, SInt(18))]),
             _pairs(Netlist("u", with_clock=False, with_reset=False)))
    with pytest.raises(StepError, match="single bits"):                          # bit operations on words
        Fold(lambda acc, e: cons(head(acc) ^ head(e), []), init, over)
    with pytest.raises(StepError, match="unsigned words"):                       # negative literal under UInt
        Fold(lambda acc, e: cons(add(head(e), -1, UInt(8)), []), IRComposite([Const(0, UInt(8))]),
             _pairs(Netlist("n", with_clock=False, with_reset=False)))
