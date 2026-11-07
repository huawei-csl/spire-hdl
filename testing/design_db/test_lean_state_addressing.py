"""spire.design_db.lean.bridge: `LeanExportOptions.state_addressing` emits `stateBits` and `flipBit` for a sequential
circuit, so that a proposition (e.g. a single-bit upset) can name any bit of any candidate's state. Off by default:
then the translation is exactly what it was. The text checks need no lake; the Lean check is marked `lean`."""
from __future__ import annotations

import random
import re
import subprocess

import pytest

from spire import Component, IORecord, Input, Output, UInt
from spire.design_db.lean.bridge import (LeanExportOptions, find_lake, interface_to_lean, lake_build, netlist_ports,
                                         netlist_to_lean, registers, write_lean_project)
from spire.expr import Register, fit_width

WIDTHS = (3, 1, 8, 5)                                 # registers r0..r3, 17 state bits


class Regs(Component):
    def __init__(self):
        self.io = IORecord(a=Input(UInt(8)), y=Output(UInt(8)))
        self.elaborate()

    def elaborate(self):
        regs = [Register(UInt(w), init=0, name=f"r{k}") for k, w in enumerate(WIDTHS)]
        for r in regs:
            r <<= fit_width(r + self.io.a, r.typ)
        self.io.y <<= fit_width(regs[0] + regs[1] + regs[2] + regs[3], UInt(8))   # every register is live


def _translate(net, **kw) -> str:
    return netlist_to_lean(net, options=LeanExportOptions(namespace="C", ports=netlist_ports(net), **kw))


def test_off_by_default_and_on_adds_only_the_two_definitions():
    net = Regs().to_netlist("regs", with_clock=True, with_reset=True)
    plain, addressed = _translate(net), _translate(net, state_addressing=True)
    assert plain == _translate(net, state_addressing=False)
    assert "stateBits" not in plain and "def flipBit" not in plain
    assert f"def stateBits : Nat := {sum(WIDTHS)}" in addressed
    assert "  if k < 3 then { s with r0 := s.r0 ^^^ BitVec.twoPow 3 k }" in addressed
    assert "  else if k < 17 then { s with r3 := s.r3 ^^^ BitVec.twoPow 5 (k - 12) }" in addressed
    rest = addressed.replace(addressed[addressed.index("/-- Register bits"):addressed.index("def init")], "")
    assert rest == plain                               # nothing else changes: the circuit is the same


def test_combinational_translation_is_unaffected():
    class Comb(Component):
        def __init__(self):
            self.io = IORecord(a=Input(UInt(4)), y=Output(UInt(4)))
            self.elaborate()

        def elaborate(self):
            self.io.y <<= self.io.a
    net = Comb().to_netlist("comb")
    assert _translate(net, state_addressing=True) == _translate(net)


def test_structured_pre_translation_follows_the_slot_flag(tmp_path):
    """A structured design is translated before Verilog emission (`insert._pre_translate`); in a state-addressed slot
    that translation, too, carries `stateBits` and `flipBit`, so it matches the gate's own."""
    import runpy
    from spire.design_db.insert import _materialize_any
    from spire.design_db.keys import normalize
    from spire.design_db.lean.bridge import data_ports
    design = tmp_path / "design.py"
    design.write_text('''
from spire.expr import Register, UInt
from spire.ir import Netlist
from spire.design_db.lean.structured import IRComposite


def build():
    net = Netlist("t", with_clock=True, with_reset=True)
    a = net.input(UInt(4), "a")
    r = Register(UInt(4), init=0, name="r")
    r <<= IRComposite([a[k] ^ r[k] for k in range(4)])
    y = net.output(UInt(4), "y")
    y <<= r
    return net
''')
    ports = data_ports(netlist_ports(normalize(runpy.run_path(str(design))["build"]())), {"clk": "clk", "rst": "rst"})
    plain = _materialize_any(design, tmp_path, ports)[2]._structured_lean
    addressed = _materialize_any(design, tmp_path, ports, state_addressing=True)[2]._structured_lean
    assert "stateBits" not in plain and "def stateBits : Nat := 4" in addressed


@pytest.mark.lean
def test_flipbit_inverts_exactly_the_addressed_bit(tmp_path):
    """`flipBit s k` on random states against a Python model of the layout (declaration order, LSB first)."""
    net = Regs().to_netlist("regs", with_clock=True, with_reset=True)
    names = [r.name for r in registers(net)]
    assert names == [f"r{k}" for k in range(len(WIDTHS))]
    ports = netlist_ports(net)
    (tmp_path / "Interface.lean").write_text(interface_to_lean(ports))
    (tmp_path / "C.lean").write_text(_translate(net, state_addressing=True))
    write_lean_project(tmp_path, ["Interface", "C"])
    lake_build(tmp_path, "C")
    rng = random.Random(3)
    cases = [([rng.randrange(1 << w) for w in WIDTHS], k) for k in range(sum(WIDTHS) + 2) for _ in range(2)]
    lines = ["import C"]
    for vals, k in cases:
        lit = ", ".join(f"r{i} := {v}#{w}" for i, (v, w) in enumerate(zip(vals, WIDTHS)))
        lines.append(f"#eval (fun s : C.State => [{', '.join(f's.r{i}.toNat' for i in range(len(WIDTHS)))}]) "
                     f"(C.flipBit {{ {lit} }} {k})")
    lines.append("#eval C.stateBits")
    (tmp_path / "_Flip.lean").write_text("\n".join(lines) + "\n")
    out = subprocess.run([find_lake(), "env", "lean", "_Flip.lean"], cwd=tmp_path, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    got = [[int(x) for x in re.findall(r"\d+", l)] for l in out.stdout.splitlines() if l.startswith("[")]
    assert len(got) == len(cases)
    for (vals, k), g in zip(cases, got):
        want, lo = list(vals), 0
        for i, w in enumerate(WIDTHS):
            if lo <= k < lo + w:
                want[i] ^= 1 << (k - lo)
            lo += w
        assert g == want, (vals, k, g, want)
    assert out.stdout.splitlines()[-1].strip() == str(sum(WIDTHS))
