"""Word arithmetic inside traced fold steps with Spire's own operators: `fit_width(c + a * b, UInt(w))` builds Spire's
`+`/`*` fitted to `w` bits in hardware and prints as `BitVec.ofNat w (c.toNat + a.toNat * b.toNat)` in Lean. Checked
against a reference and against the simulator by `#eval` (needs `lake` on PATH); misuse is refused when the fold is
built."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

from spire.design_db.lean.bridge import (LeanExportOptions, interface_to_lean, lake_build, ir_ports,
                                         ir_to_lean, write_lean_project)
from spire.design_db.lean.structured import Fold, IRComposite, cons, head, tail, zip_with
from spire.expr import Const, SInt, UInt, fit_width
from spire.ir import SpireIR
from spire.simulator import Simulator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_lean_bridge import _lean_eval  # noqa: E402

pytestmark = pytest.mark.lean   # needs lake: CI runs `pytest -m "not lean"`; run locally with `pytest -m lean`


def _check_lean(tmp_path, ir, module, inputs, outputs, vectors):
    """Simulate `ir` on `vectors`, compare with the Lean model's `eval`, return the simulated outputs as unsigned bit
    patterns (Lean reports `toNat`)."""
    ports = ir_ports(ir)
    text = ir_to_lean(ir, options=LeanExportOptions(namespace=module, ports=ports))
    (tmp_path / "Interface.lean").write_text(interface_to_lean(ports))
    (tmp_path / f"{module}.lean").write_text(text)
    write_lean_project(tmp_path, ["Interface", module])
    lake_build(tmp_path, module)
    width = {p["name"]: p["width"] for p in ports}
    sim, got = Simulator(ir), []
    for vec in vectors:
        for n, v in vec.items():
            sim.set(n, v)
        sim.eval()
        got.append([sim.get(o) % 2 ** width[o] for o in outputs])
    assert _lean_eval(tmp_path, module, inputs, outputs, vectors) == got
    return text, got


def test_strided_positions_match_lean(tmp_path):
    from test_structured_trace import flip_positions

    ir = flip_positions(lambda k: 2 * k + 1)
    vectors = [{"x": x} for x in range(64)]
    text, _ = _check_lean(tmp_path, ir, "Strided", {"x": 6}, ["y"], vectors)
    assert "((2 * k) + 1)" in text


def _mac_step(t, minus=False):
    def step(acc, e):                                     # acc: [s];  e: [a_l, b_l]
        s, a, b = head(acc), head(e), head(tail(e))
        return cons(fit_width(s - a * b if minus else s + a * b, t), [])
    return step


def _pairs(ir, w=8, signed=False, K=2):
    t = SInt if signed else UInt
    return IRComposite([[ir.input(t(w), f"a{l}"), ir.input(t(w), f"b{l}")] for l in range(K)])


def test_dot_product_fold(tmp_path):
    K = 4
    ir = SpireIR("dot")
    dot = Fold(_mac_step(UInt(18)), IRComposite([Const(0, UInt(18))]), _pairs(ir, K=K))
    s = ir.output(UInt(18), "s")
    s <<= dot[0]
    rng = random.Random(1)
    vectors = [{f"{x}{l}": rng.randrange(256) for x in "ab" for l in range(K)} for _ in range(20)]
    inputs = {f"{x}{l}": 8 for x in "ab" for l in range(K)}
    text, got = _check_lean(tmp_path, ir, "DotCircuit", inputs, ["s"], vectors)
    assert "(BitVec.ofNat 18 (" in text and ".toNat) * (" in text and "addUU" not in text
    assert got == [[sum(v[f"a{l}"] * v[f"b{l}"] for l in range(K)) % 2 ** 18] for v in vectors]


def test_matmul_outer_product_fold(tmp_path):
    N, K, W, OW = 2, 3, 4, 10
    ir = SpireIR("mm")
    A = IRComposite([[ir.input(UInt(W), f"a{i}{l}") for l in range(K)] for i in range(N)])
    B = IRComposite([[ir.input(UInt(W), f"b{l}{j}") for j in range(N)] for l in range(K)])

    def step(acc, e):                                     # e: (column l of A, row l of B)
        col, row = head(e), head(tail(e))
        return zip_with(lambda acc_row, x: zip_with(lambda c, y: fit_width(c + x * y, UInt(OW)), acc_row, row),
                        acc, col)

    zeros = IRComposite([[Const(0, UInt(OW)) for _ in range(N)] for _ in range(N)])
    Y = Fold(step, zeros, IRComposite([[A[:, l], B[l, :]] for l in range(K)]))
    outs = []
    for i in range(N):
        for j in range(N):
            o = ir.output(UInt(OW), f"y{i}{j}")
            o <<= Y[i, j]
            outs.append(f"y{i}{j}")
    rng = random.Random(2)
    names = [f"a{i}{l}" for i in range(N) for l in range(K)] + [f"b{l}{j}" for l in range(K) for j in range(N)]
    vectors = [{n: rng.randrange(2 ** W) for n in names} for _ in range(15)]
    _, got = _check_lean(tmp_path, ir, "MatmulCircuit", {n: W for n in names}, outs, vectors)
    for v, row in zip(vectors, got):
        assert row == [sum(v[f"a{i}{l}"] * v[f"b{l}{j}"] for l in range(K)) % 2 ** OW
                       for i in range(N) for j in range(N)]


def test_signed_multiply_subtract_fold(tmp_path):
    K = 3
    ir = SpireIR("smac")
    acc = Fold(_mac_step(SInt(14), minus=True), IRComposite([Const(0, SInt(14))]), _pairs(ir, 6, True, K))
    s = ir.output(SInt(14), "s")
    s <<= acc[0]
    rng = random.Random(3)
    vectors = [{f"{x}{l}": rng.randrange(64) for x in "ab" for l in range(K)} for _ in range(20)]
    text, got = _check_lean(tmp_path, ir, "SmacCircuit", {f"{x}{l}": 6 for x in "ab" for l in range(K)}, ["s"],
                            vectors)
    assert "(BitVec.ofInt 14 (" in text and ".toInt) - (" in text and ".toInt) * (" in text
    signed = lambda u, w: u - (1 << w) if u >= 1 << (w - 1) else u
    for v, (out,) in zip(vectors, got):
        assert out == -sum(signed(v[f"a{l}"], 6) * signed(v[f"b{l}"], 6) for l in range(K)) % 2 ** 14


def test_subtracting_unsigned_leaves(tmp_path):
    """The difference of two unsigned leaves is exact, also when negative."""
    ir = SpireIR("ud")
    f = Fold(lambda acc, e: cons(fit_width(head(acc) + (head(e) - head(tail(e))), SInt(12)), []),
             IRComposite([Const(0, SInt(12))]), _pairs(ir, K=2))
    s = ir.output(SInt(12), "s")
    s <<= f[0]
    vectors = [{"a0": 3, "b0": 5, "a1": 0, "b1": 255}, {"a0": 255, "b0": 0, "a1": 7, "b1": 7}]
    _, got = _check_lean(tmp_path, ir, "UdCircuit", {n: 8 for n in ("a0", "b0", "a1", "b1")}, ["s"], vectors)
    assert got == [[-257 % 2 ** 12], [255]]


def test_bitwise_step_on_signed_leaves(tmp_path):
    """`&` and `^` of signed words are signed, so the sum extends their sign."""
    ir = SpireIR("sb")
    f = Fold(lambda acc, e: cons(fit_width(head(acc) + ((head(e) & head(tail(e))) ^ head(e)), SInt(12)), []),
             IRComposite([Const(0, SInt(12))]), _pairs(ir, signed=True, K=2))
    s = ir.output(SInt(12), "s")
    s <<= f[0]
    vectors = [{"a0": 255, "b0": 1, "a1": 0, "b1": 255}, {"a0": 128, "b0": 127, "a1": 5, "b1": 4}]
    _, got = _check_lean(tmp_path, ir, "SbCircuit", {n: 8 for n in ("a0", "b0", "a1", "b1")}, ["s"], vectors)
    assert got == [[-2 % 2 ** 12], [-127 % 2 ** 12]]


def test_shared_subexpression_is_one_gate(tmp_path):
    """`p = a * b` used twice in a step is one multiplier per entry, and the Lean model agrees."""
    ir = SpireIR("sh")

    def step(acc, e):
        p = head(e) * head(tail(e))
        return cons(fit_width(head(acc) + p + p, UInt(18)), [])

    f = Fold(step, IRComposite([Const(0, UInt(18))]), _pairs(ir, K=2))
    s = ir.output(UInt(18), "s")
    s <<= f[0]
    assert ir.to_verilog().count("*") == 2                   # one multiplier per schedule entry
    vectors = [{"a0": 200, "b0": 201, "a1": 3, "b1": 255}, {"a0": 255, "b0": 255, "a1": 255, "b1": 255}]
    _, got = _check_lean(tmp_path, ir, "ShCircuit", {n: 8 for n in ("a0", "b0", "a1", "b1")}, ["s"], vectors)
    assert got == [[2 * (200 * 201 + 3 * 255)], [2 * 2 * 255 * 255 % 2 ** 18]]


def test_misuse_is_refused():
    ir = SpireIR("t")
    over, init = _pairs(ir), IRComposite([Const(0, UInt(18))])
    with pytest.raises(TypeError, match="fit it with fit_width"):               # the sum is 19 bits wide
        Fold(lambda acc, e: cons(head(acc) + head(e) * head(tail(e)), []), init, over)
    with pytest.raises(TypeError, match="signed leaf for an unsigned"):         # a difference is always signed
        Fold(lambda acc, e: cons(fit_width(head(acc) - head(e), UInt(18)), []), init, over)
    with pytest.raises(TypeError, match="not Op2 =="):                          # no comparisons in a step
        Fold(lambda acc, e: cons(fit_width(head(acc) == head(e), UInt(18)), []), init, over)
    with pytest.raises(TypeError, match="Python booleans"):                     # no branching on a leaf
        Fold(lambda acc, e: cons(head(acc), []) if head(e) else acc, init, over)
