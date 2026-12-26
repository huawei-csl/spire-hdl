"""Indexed definitions, including the structured Lean view and proof-gate round trip."""
import json

import pytest

from spire import Component, IORecord, Input, Output, Register, Simulator, SpireIR, UInt
from spire.backends.lean import LeanExportOptions, interface_to_lean, ir_ports, write_lean_project
from spire.design_db.lean import ir_json
from spire.design_db.store import DesignDBError
from spire.structured import Generate


class Cell(Component):
    def __init__(self, reset=None):
        self.io = IORecord(x=Input(UInt(4)), y=Output(UInt(4)))
        self.reset = reset
        self.elaborate()

    def elaborate(self):
        x = self.io.x
        if self.reset is not None:
            r = Register(UInt(4), reset=self.reset)
            r <<= x
            x = r
        self.io.y <<= x


def grid(reset):
    ir = SpireIR("Grid")
    cells = Generate((2, 3), Cell.define(reset))
    for r, c in reversed(list(cells.indices())):
        cell = cells[r, c]
        cell.io.x <<= ir.input(UInt(4), f"x{r}{c}")
        y = ir.output(UInt(4), f"y{r}{c}")
        y <<= cell.io.y
    return ir


def round_trip(ir):
    restored, _ = ir_json.decode(ir_json.encode(ir, {}))
    assert restored.to_lean() == ir.to_lean()
    return restored


def test_grid():
    ir = round_trip(grid(True))
    assert len(ir._instances) == 6 and len(list(ir.definitions())) == 2
    assert ir.to_verilog().count("module ") == 2
    assert "child0 : Fin 2 → Fin 3 → Child0.State" in ir.to_lean()
    sim = Simulator(ir).set("x12", 7).set("x01", 9)
    sim.step()
    assert sim.get("y12") == 7 and sim.get("y01") == 9 and sim.get("y02") == 0


def test_families_are_distinct_and_pruning_preserves_membership():
    d = Cell.define()
    ir = SpireIR("Rows")
    for r in range(2):
        row = Generate(2, d)
        assert row[0] is row[0,] and row[0] is not row[1]
        for c in range(2):
            row[c].io.x <<= r + c
            y = ir.output(UInt(4), f"y{r}{c}")
            y <<= row[c].io.y
    assert round_trip(ir).to_lean().count("Fin 2 → Child0.Inputs") == 2
    y <<= 0
    assert round_trip(ir).to_lean().count("Fin 2 → Child0.Inputs") == 1
    assert len(ir._instances) == 3
    row[0].io.x <<= row[1].io.y
    assert round_trip(ir).to_lean().count("Fin 2 → Child0.Inputs") == 1


def test_invalid_coordinates():
    d = Cell.define()
    for shape in [(), 0, True, (1, -2), (3, 1.5)]:
        with pytest.raises(ValueError):
            Generate(shape, d)
    with pytest.raises(TypeError):
        Generate(1, Cell)
    row = Generate(2, d)
    for i in [-1, 2, (0, 0)]:
        with pytest.raises(IndexError):
            row[i]
    with pytest.raises(TypeError):
        row[Input(UInt(1))]


@pytest.mark.parametrize("shape, members", [([0], []), ([6], [0]), ([2], [1, 1]), ([1], [6]), ([1], [-1])])
def test_invalid_family_json(shape, members):
    data = json.loads(ir_json.encode(grid(False), {}))
    data["definitions"][0]["families"] = [[shape, members]]
    with pytest.raises(DesignDBError):
        ir_json.decode(json.dumps(data))


@pytest.mark.lean
def test_indexed_lean(tmp_path):
    from spire.design_db.lean.bridge import lake_build

    (tmp_path / "Interface.lean").write_text(interface_to_lean(ir_ports(grid(True))))
    roots = ["Interface", "Check"]
    for name, reset in [("Comb", None), ("Seq", True), ("Unknown", False)]:
        ir = round_trip(grid(reset))
        for inline in (False, True):
            module = name + ("Flat" if inline else "")
            roots.append(module)
            source = ir.to_lean(options=LeanExportOptions(module, inline=inline))
            (tmp_path / f"{module}.lean").write_text(source)
    imports = "\n".join(f"import {n}" for n in roots[2:])
    (tmp_path / "Check.lean").write_text(imports + """
open Interface
example (i : Inputs) : Comb.eval i = CombFlat.eval i := by rfl
example (i j : Inputs) : Seq.machine.trace [i,j] = SeqFlat.machine.trace [i,j] := by rfl
example (u : Unknown.Unreset) (i : Inputs) :
    ((Unknown.machineFrom u).trace [i]).head?.map (·.y12) = some (u.child0 1 2).r := by rfl
""")
    write_lean_project(tmp_path, roots)
    lake_build(tmp_path, "Check")
