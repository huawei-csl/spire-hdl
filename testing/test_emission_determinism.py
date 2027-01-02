"""Port-name uniqueness and deterministic emission (names are a pure function of the graph)."""
import pytest

from spire import Component, IORecord, Input, Output
from spire.expr import UInt
from spire.ir import SpireIR


def test_duplicate_port_name_rejected():
    m = SpireIR("dup")
    m.input(UInt(4), "a")
    with pytest.raises(ValueError, match="Duplicate port name"):
        m.input(UInt(4), "a")
    with pytest.raises(ValueError, match="Duplicate port name"):
        m.output(UInt(4), "a")


@pytest.mark.parametrize("name", ["clk", "rst"])
def test_port_name_collision_with_inferred_port_rejected(name):
    m = SpireIR("dup_clk")
    d = m.input(UInt(1), name)
    q = m.output(UInt(1), "q")
    r = m.reg(UInt(1), "r")
    r <<= d
    q <<= r
    with pytest.raises(ValueError, match="Duplicate port name"):
        m.collect_signals()


class _Demo(Component):
    def __init__(self):
        self.io = IORecord(a=Input(UInt(4)), b=Input(UInt(4)), z=Output(UInt(9)))
        self.elaborate()

    def elaborate(self):
        t = (self.io.a - self.io.b) & 0x7
        self.io.z <<= (t + self.io.a) * 2


def test_same_process_reemission_is_byte_identical():
    # No manual cache reset: two fresh builds in one process must emit identical text, including the
    # default module name (the class name) and all auto-generated wire names.
    t1 = _Demo().to_verilog()
    t2 = _Demo().to_verilog()
    assert "module _Demo (" in t1
    assert t1 == t2


def test_child_ports_survive_parent_emission():
    """Emission must be side-effect-free on construction state: emitting a parent whose ports
    collide with an embedded child's must not rename the child's ports for later emissions."""
    class Child(Component):
        def __init__(self):
            self.io = IORecord(a=Input(UInt(4)), y=Output(UInt(4)))
            self.elaborate()

        def elaborate(self):
            self.io.y <<= self.io.a + 1

    class Parent(Component):
        def __init__(self):
            self.io = IORecord(a=Input(UInt(4)), y=Output(UInt(4)))  # collides with the child's
            self.elaborate()

        def elaborate(self):
            self.child = Child()
            self.child.io.a <<= self.io.a
            self.io.y <<= self.child.io.y

    p = Parent()
    before = p.child.to_verilog("child_v")
    p.to_verilog("parent_v")
    after = p.child.to_verilog("child_v")
    assert before == after, "child emission changed because the parent was emitted"


def test_diff_stable_verilog_on_local_edit():
    """Editing one output cone must not renumber anonymous wires in unrelated cones."""
    import difflib
    from spire import Register

    def _build(alt: bool) -> SpireIR:
        m = SpireIR("two_cones")
        a = m.input(UInt(8), "a")
        b = m.input(UInt(8), "b")
        r0 = Register(UInt(8), init=0, name="r0")
        r1 = Register(UInt(8), init=0, name="r1")
        r0 <<= ((a + b) ^ (a & 0xF)) if not alt else (((a + b) + 1) ^ (a & 0xF))
        r1 <<= ((b - a) + (b ^ 0x3)) * 3
        y0 = m.output(UInt(8), "y0")
        y1 = m.output(UInt(8), "y1")
        y0 <<= r0
        y1 <<= r1
        return m

    v0 = _build(False).to_verilog().splitlines()
    v1 = _build(True).to_verilog().splitlines()
    assert [l for l in v0 if "r1 <=" in l] == [l for l in v1 if "r1 <=" in l]
    changed = sum(1 for l in difflib.unified_diff(v0, v1, n=0)
                  if l.startswith(("+", "-")) and not l.startswith(("+++", "---")))
    assert changed <= 14, f"local edit rippled into {changed} changed lines"


def test_ir_diff_reports_minimal_dirty_cone():
    """SpireIR.diff() isolates only the changed register cone and its unchanged frontier."""
    from spire import Register

    def _build(alt: bool) -> SpireIR:
        m = SpireIR("diff_demo")
        a = m.input(UInt(8), "a")
        b = m.input(UInt(8), "b")
        r0 = Register(UInt(8), init=0, name="r0")
        r1 = Register(UInt(8), init=0, name="r1")
        r0 <<= (a + b) if not alt else (a ^ b)
        r1 <<= b + 1
        y0 = m.output(UInt(8), "y0")
        y1 = m.output(UInt(8), "y1")
        y0 <<= r0
        y1 <<= r1
        return m

    assert _build(False).diff(_build(False)).is_empty
    d = _build(False).diff(_build(True))
    assert d.changed_regs == ["r0"]
    assert d.unchanged_regs == ["r1"]
    assert d.changed_outputs == []
    assert set(d.frontier_signals) == {"a", "b"}
