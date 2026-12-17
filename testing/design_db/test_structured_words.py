"""Structured IR with word leaves: an `IRComposite` of equal-width words (e.g. built from a Spire `Array` via
`to_nested_list()`) keeps its shape in Lean as `List (BitVec k)`, indexing gives `NDSlice` nodes, and a word list
consumed as a bitvector is packed with `packW`. The Lean model is checked against the simulator by `#eval` (needs
`lake` on PATH)."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

from spire.composite.array import Array
from spire.design_db.lean.bridge import (LeanExportOptions, interface_to_lean, lake_build, netlist_ports,
                                         netlist_to_lean, write_lean_project)
from spire.design_db.lean.structured import IRComposite
from spire.design_db.lean.structured.ir import NDSlice, _lean_type
from spire.expr import Const, UInt
from spire.ir import Netlist
from spire.simulator import Simulator

pytestmark = pytest.mark.lean   # needs lake: CI runs `pytest -m "not lean"`; run locally with `pytest -m lean`
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_lean_bridge import _lean_eval  # noqa: E402


def _words(net, n, w=4):
    return [net.input(UInt(w), f"a{k}") for k in range(n)]


def test_array_to_nested_list():
    net = Netlist("t", with_clock=False, with_reset=False)
    a = _words(net, 4)
    assert Array(a).to_nested_list() == a
    m = Array([Array(a[:2]), Array(a[2:])])
    assert m.to_nested_list() == [a[:2], a[2:]]
    assert len(m.to_list_first_level()) == 2 and all(isinstance(r, Array) for r in m.to_list_first_level())


def test_ircomposite_takes_an_array_directly():
    from spire.composite.fixed_point import FixedPoint, FixedPointType
    net = Netlist("t", with_clock=False, with_reset=False)
    a = _words(net, 4)
    m = Array([Array(a[:2]), Array(a[2:])])
    direct, via_list = IRComposite(m), IRComposite(m.to_nested_list())
    assert direct.depth() == via_list.depth() == 2 and _lean_type(direct) == _lean_type(via_list)
    assert direct.lean(lambda e: e.name) == via_list.lean(lambda e: e.name)
    with pytest.raises(TypeError, match="no list form"):
        IRComposite(Array([FixedPoint(FixedPointType(width_total=8, width_frac=4, signed=False), name="q")]))


def test_word_leaves_are_typed_as_bitvectors():
    net = Netlist("t", with_clock=False, with_reset=False)
    a = _words(net, 4)
    vec = IRComposite(Array(a).to_nested_list())
    assert len(vec) == 4 and vec.typ.width == 16 and _lean_type(vec) == "List (BitVec 4)"
    mat = IRComposite(Array([Array(a[:2]), Array(a[2:])]).to_nested_list())
    assert mat.depth() == 2 and _lean_type(mat) == "List (List (BitVec 4))"


def test_indexing_gives_ndslice_with_word_default():
    net = Netlist("t", with_clock=False, with_reset=False)
    a = _words(net, 3)
    vec = IRComposite(a)
    x = vec[1]
    assert isinstance(x, NDSlice) and x.scalar and x.typ.width == 4 and x.parts[0] is a[1]
    oob = vec[7]                                                          # out of range: the Lean default 0#4
    assert oob.scalar and isinstance(oob.parts[0], Const) and oob.parts[0].typ.width == 4
    row = vec[0:2]
    assert not row.scalar and row.typ.width == 8 and _lean_type(row) == "List (BitVec 4)"


def test_bit_lists_keep_their_lean_form():
    net = Netlist("t", with_clock=False, with_reset=False)
    a = net.input(UInt(3), "a")
    bits = IRComposite([a[0], a[1], a[2]])
    assert _lean_type(bits) == "List Bool"
    assert bits.as_bitvec(lambda e: "t").startswith("pack 3 ")


def test_mixed_leaf_widths_are_refused():
    net = Netlist("t", with_clock=False, with_reset=False)
    a, b = net.input(UInt(4), "a"), net.input(UInt(3), "b")
    with pytest.raises(ValueError, match="different widths"):
        IRComposite([a, b])
    with pytest.raises(ValueError, match="different widths"):
        IRComposite([a, b[0]])


def _word_design():
    """Row slices, a matrix element, a column, an out-of-range read and an adder on list elements."""
    net = Netlist("words", with_clock=False, with_reset=False)
    a = _words(net, 4)
    vec = IRComposite(Array(a).to_nested_list())
    mat = IRComposite(Array([Array(a[:2]), Array(a[2:])]).to_nested_list())     # [[a0, a1], [a2, a3]]
    outs = {
        "row": (UInt(8), vec[1:3]),                                       # a1, a2 packed: a1 in the low bits
        "elem": (UInt(4), mat[1, 0]),                                     # a2
        "col": (UInt(8), mat[:, 1]),                                      # a1, a3
        "oob": (UInt(4), vec[9]),                                         # out of range: 0
        "sum": (UInt(5), vec[0] + vec[3]),                                # word leaves as adder operands
    }
    for name, (t, e) in outs.items():
        o = net.output(t, name)
        o <<= e
    return net


def test_word_lists_in_lean_match_the_simulator(tmp_path):
    net = _word_design()
    ports = netlist_ports(net)
    text = netlist_to_lean(net, options=LeanExportOptions(namespace="WordsCircuit", ports=ports))
    assert "packW 4 8" in text and "getD" in text and "import Structured" in text
    (tmp_path / "Interface.lean").write_text(interface_to_lean(ports))
    (tmp_path / "WordsCircuit.lean").write_text(text)
    write_lean_project(tmp_path, ["Interface", "WordsCircuit"])
    lake_build(tmp_path, "WordsCircuit")
    names = ["row", "elem", "col", "oob", "sum"]
    rng = random.Random(3)
    vectors = [{f"a{k}": rng.randrange(16) for k in range(4)} for _ in range(25)]
    sim = Simulator(net)
    expected = []
    for vec in vectors:
        for n, v in vec.items():
            sim.set(n, v)
        sim.eval()
        got = [sim.get(n) for n in names]
        a = [vec[f"a{k}"] for k in range(4)]
        assert got == [a[1] | a[2] << 4, a[2], a[1] | a[3] << 4, 0, a[0] + a[3]]
        expected.append(got)
    assert _lean_eval(tmp_path, "WordsCircuit", {f"a{k}": 4 for k in range(4)}, names, vectors) == expected
