"""One symbolic wiring block builds the same hardware as the corresponding Python loop."""
import json

import pytest

from spire import ArrayType, Bool, Component, IORecord, Input, Output, Register, Simulator, UInt, Wire
from spire.backends.lean import LeanExportOptions, interface_to_lean, ir_ports, write_lean_project
from spire.composite.array import Array
from spire.control_structures import if_
from spire.design_db.lean import ir_json
from spire.design_db.store import DesignDBError
from spire.structured import GenerateFor

WORD = UInt(4)


class Hop(Component):
    def __init__(self):
        self.io = IORecord(req=Input(WORD), resp=Input(WORD), west=Output(WORD), east=Output(WORD))
        self.elaborate()

    def elaborate(self):
        self.io.west <<= self.io.req
        self.io.east <<= self.io.resp


class Line(Component):
    def __init__(self, n=4, traced=True):
        self.io = IORecord(origin=Input(WORD), reply=Input(WORD), west=Output(WORD), east=Output(WORD))
        self.n, self.traced, self.calls = n, traced, 0
        self.elaborate()

    def elaborate(self):
        hop = Hop.define()
        q = Register(ArrayType(WORD, self.n))
        r = Register(ArrayType(WORD, self.n))
        requests, replies = Array([*q, self.io.origin]), Array([self.io.reply, *r])

        def wire(c):
            self.calls += 1
            router = hop()
            router.io.req <<= requests[c + 1]
            router.io.resp <<= replies[c]
            q[c] <<= router.io.west
            r[c] <<= router.io.east

        if self.traced:
            with GenerateFor(self.n) as c:
                wire(c)
        else:
            for c in range(self.n):
                wire(c)
        self.io.west <<= q[0]
        self.io.east <<= r[self.n - 1]


@pytest.mark.parametrize("n", [1, 4, 7])
def test_line(n):
    line = Line(n)
    ir = line.to_ir()
    assert line.calls == 1 and len(ir._instances) == n
    assert ir.to_verilog() == Line(n, False).to_verilog()
    restored, _ = ir_json.decode(ir_json.encode(ir, {}))
    assert restored.to_lean() == ir.to_lean()
    if n > 1:
        assert "match (r0 + 1)" in ir.to_lean()
    sim = Simulator(restored).set("origin", 8).set("reply", 7)
    for _ in range(n):
        assert (sim.get("west"), sim.get("east")) == (0, 0)
        sim.step()
    assert (sim.get("west"), sim.get("east")) == (8, 7)


class Grid(Component):
    def __init__(self):
        self.io = IORecord(x=Input(ArrayType(WORD, 2, 4)), y=Output(ArrayType(WORD, 2, 3)))
        self.elaborate()

    def elaborate(self):
        hop = Hop.define()
        with GenerateFor(2, 3) as (r, c):
            router = hop()
            router.io.req <<= self.io.x[r, c + 1]
            router.io.resp <<= self.io.x[r, c]
            stage = Register(WORD)
            stage <<= router.io.west ^ router.io.east
            self.io.y[r, c] <<= stage


def test_grid():
    top = Grid()
    ir = top.to_ir()
    assert len(ir._instances) == 6 and len(ir.flatten()._internals_of(("reg",))) == 6
    assert "match r0, (r1 + 1)" in ir.to_lean()
    sim = Simulator(top)
    for r in range(2):
        for c in range(4):
            sim.set(top.io.x[r, c], 4 * r + c)
    sim.step()
    for r in range(2):
        for c in range(3):
            assert sim.get(top.io.y[r, c]) == (4 * r + c) ^ (4 * r + c + 1)


def test_two_families_with_registered_feedback_and_a_broadcast():
    class Tiles(Component):
        def __init__(self):
            self.io = IORecord(x=Input(ArrayType(WORD, 4, 4)), seed=Input(WORD), y=Output(ArrayType(WORD, 4, 4)))
            self.elaborate()

        def elaborate(self):
            cell = Hop.define()
            with GenerateFor(4, 4) as (r, c):
                core, router = cell(), cell()
                req, resp = Register(WORD), Register(WORD)
                core.io.req <<= self.io.x[r, c]
                core.io.resp <<= resp
                router.io.req <<= req
                router.io.resp <<= self.io.seed
                req <<= core.io.west ^ core.io.east
                resp <<= router.io.west ^ router.io.east
                self.io.y[r, c] <<= resp

    top = Tiles()
    ir = top.to_ir()
    assert len(ir._instances) == 32 and len(list(ir.definitions())) == 2
    assert ir.to_lean().count("Fin 4 → Fin 4 → Child0.Inputs") == 4  # two families in both next and out
    sim = Simulator(top).set(top.io.seed, 1).set(top.io.x[3, 2], 7)
    sim.step(2)
    assert sim.get(top.io.y[3, 2]) == 6 and sim.get(top.io.y[2, 3]) == 1


def test_array_assignment_and_errors_are_atomic():
    x, y = Input(ArrayType(WORD, 3)), Wire(ArrayType(WORD, 3))
    with pytest.raises(IndexError):
        with GenerateFor(3) as c:
            y[c] <<= x[c + 1]
    with pytest.raises(ValueError, match="Multiple drivers"):
        with GenerateFor(3) as c:
            y[c % 2] <<= x[c]
    with pytest.raises(ValueError, match="symbolic"):
        with GenerateFor(3) as c:
            y[0] <<= x[c]
    with pytest.raises(TypeError, match="branch"):
        with GenerateFor(3) as c:
            if c:
                y[c] <<= x[c]
    with pytest.raises(TypeError, match="Use <<="):
        with GenerateFor(3) as c:
            y[c] = x[c]
    with pytest.raises(ValueError, match="index expression"):
        with GenerateFor(3) as other:
            y[other] <<= x[c]
    assert all(v._driver is None for v in y)
    with GenerateFor(3) as c:
        y[c] <<= x[(c + 1) % 3]
    assert all(v._driver is x[(k + 1) % 3] for k, v in enumerate(y))


def test_register_holds_value_when_disabled():
    class Bank(Component):
        def __init__(self):
            self.io = IORecord(enable=Input(Bool()), x=Input(WORD), y=Output(ArrayType(WORD, 2)))
            self.elaborate()

        def elaborate(self):
            regs = Register(ArrayType(WORD, 2))
            with GenerateFor(2) as c:
                with if_(self.io.enable):
                    regs[c] <<= self.io.x
                self.io.y[c] <<= regs[c]

    top = Bank()
    sim = Simulator(top).set("enable", 1).set("x", 9)
    sim.step()
    sim.set("enable", 0).set("x", 5).step()
    assert [sim.get(y) for y in top.io.y] == [9, 9]


def test_route_json_rejects_invalid_terms():
    data = json.loads(ir_json.encode(Line().to_ir(), {}))
    parent = data["definitions"][0]
    route = parent["routes"][0]
    parent["nodes"][route[2][0]] = ["term", "var", "r2"]
    with pytest.raises(DesignDBError, match="index expression"):
        ir_json.decode(json.dumps(data))


class Ring(Component):
    class Stage(Component):
        def __init__(self):
            self.io = IORecord(x=Input(WORD), y=Output(WORD))
            self.elaborate()

        def elaborate(self):
            r = Register(WORD)
            r <<= self.io.x
            self.io.y <<= r + 1

    def __init__(self):
        self.io = IORecord(x=Input(WORD), y=Output(WORD))
        self.elaborate()

    def elaborate(self):
        stage = self.Stage.define()
        link = Wire(ArrayType(WORD, 3))
        with GenerateFor(3) as k:
            child = stage()
            child.io.x <<= link[(k + 1) % 3] ^ self.io.x
            link[k] <<= child.io.y
        self.io.y <<= link[0]


def test_registered_ring_keeps_indexed_state():
    ir = Ring().to_ir()
    text = ir.to_lean()
    assert "Fin 3 → Child0.State" in text and "Child0.observe" in text
    assert "Child0" not in ir.to_lean(options=LeanExportOptions(state_addressing=True))
    assert Simulator(ir).step(3).get("y") == 4


@pytest.mark.lean
@pytest.mark.parametrize("component", [Grid, Line, Ring])
def test_wiring_lean(tmp_path, component):
    from spire.design_db.lean.bridge import lake_build
    ir, _ = ir_json.decode(ir_json.encode(component().to_ir(), {}))
    (tmp_path / "Interface.lean").write_text(interface_to_lean(ir_ports(ir)))
    for name in ("Grouped", "Flat"):
        source = ir.to_lean(options=LeanExportOptions(name, inline=name == "Flat"))
        (tmp_path / f"{name}.lean").write_text(source)
    (tmp_path / "Check.lean").write_text("""
import Grouped
import Flat
example (a b c d e : Interface.Inputs) :
    Grouped.machine.trace [a,b,c,d,e] = Flat.machine.trace [a,b,c,d,e] := by rfl
""")
    write_lean_project(tmp_path, ["Interface", "Grouped", "Flat", "Check"])
    lake_build(tmp_path, "Check")
