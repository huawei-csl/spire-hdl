"""Shared definitions, independent bindings and consumer-specific lowering."""
import json
import pytest

from spire import (Component, CustomVerilogComponent, IORecord, Input, Output, Register, Simulator, SpireIR,
                   UInt, VerifiedComponent, build_context)
from spire.aiger import AigerExporter
from spire.design_db.keys import golden_and_key
from spire.design_db.lean import ir_json
from spire.design_db.lean.bridge import LeanExportOptions, ir_to_lean
from spire.design_db.store import DesignDBError
from spire.design_db.verify import detect_class
from spire.expr import flat_emit
from spire.sharing import shared_cache


class Inc(Component):
    builds = 0

    def __init__(self, width=4):
        self.width = width
        self.io = IORecord(x=Input(UInt(width)), y=Output(UInt(width)))
        self.elaborate()

    def elaborate(self):
        type(self).builds += 1
        self.io.y <<= self.io.x + 1


class Pair(Component):
    def __init__(self, make=Inc):
        self.make = make
        self.io = IORecord(a=Input(UInt(4)), b=Input(UInt(4)), y=Output(UInt(4)), z=Output(UInt(4)))
        self.elaborate()

    def elaborate(self):
        self.lo = self.make(4)
        self.hi = self.make(width=4)
        self.lo.io.x <<= self.io.a
        self.hi.io.x <<= self.io.b
        self.io.y <<= self.lo.io.y
        self.io.z <<= self.hi.io.y


def test_constructor_reuses_body_and_keeps_wiring_independent():
    Inc.builds = 0
    top = Pair()
    ir = top.to_ir()
    lo, hi = ir._instances
    assert Inc.builds == 1
    assert lo.target is hi.target and lo is not hi
    assert lo.outputs[0]._source_instance is lo
    assert top.hi.width == 4 and isinstance(top.hi, Inc)
    assert lo.inputs[0] is not hi.inputs[0]
    assert lo.target.data_ports("input")[0]._driver is None
    assert len(ir._signals) == 8
    before = top.hi.to_verilog()
    assert ir.to_verilog().count("module Inc (") == 1
    assert ir.to_verilog(inline=True).count("module ") == 1
    flat = ir.flatten()
    assert not flat._instances and all(s._source_instance is None for s in flat._signals)
    assert top.hi.to_verilog() == before
    assert Pair().to_ir()._instances[0].target is not lo.target
    assert Inc.builds == 2
    for m in (ir, flat):
        sim = Simulator(m).set("a", 15).set("b", 4).eval()
        assert sim.peek_outputs() == {"y": 0, "z": 5}
        assert sim.get(top.lo.io.y) == 0
    with pytest.raises(ValueError, match="driver"):
        top.hi.io.y <<= 1


class Tile(Component):
    def __init__(self, width=4):
        self.io = IORecord(x=Input(UInt(width)), y=Output(UInt(width)))
        self.elaborate()

    def elaborate(self):
        a, b = Inc(), Inc()
        a.io.x <<= self.io.x
        b.io.x <<= a.io.y
        self.io.y <<= b.io.y


def test_nested_reuse_reachability_and_regeneration():
    class Top(Pair):
        def elaborate(self):
            super().elaborate()
            unused = Acc()
            unused.io.x <<= self.io.b
            Inc(7)  # unreachable and intentionally unbound
            extra = Inc()
            extra.io.x <<= self.hi.io.y
            self.io.z <<= extra.io.y

    Inc.builds = 0
    top = Top(Tile)
    ir = top.to_ir()
    assert Inc.builds == 2  # one live width and one trial width
    assert len(list(ir.definitions())) == 3
    assert ir.clk is None
    assert ir.analyze().op_nodes == 5
    assert ir.analyze().output_depth == {"y": 2, "z": 3}
    assert Simulator(ir).set("a", 1).set("b", 3).eval().peek_outputs() == {"y": 3, "z": 6}
    top.io.z <<= top.lo.io.y
    ir.collect_signals()
    assert len(ir._instances) == 1


def test_opt_out_propagates_through_enclosing_construction():
    class Unique(Inc, shareable=False):
        pass

    class Wrapper(Tile):
        def elaborate(self):
            a, b = Unique(), Inc()
            a.io.x <<= self.io.x
            b.io.x <<= a.io.y
            self.io.y <<= b.io.y

    lo, hi = Pair(Wrapper).to_ir()._instances
    assert lo.target is not hi.target
    a, b = lo.target._instances
    c, d = hi.target._instances
    assert a.target is c.target and b.target is not d.target


class Acc(Inc):
    def elaborate(self):
        self.total = Register(UInt(self.width), init=1, name="total")
        self.total <<= self.total + self.io.x
        self.io.y <<= self.total


def test_child_only_clock_state_and_probes():
    top = Pair(Acc)
    ir = top.to_ir()
    assert ir.clk is not None and ir.rst is not None
    assert detect_class(ir) == "sequential"
    sim = Simulator(ir).set("a", 2).set("b", 5)
    sim.step()
    assert sim.peek_outputs() == {"y": 3, "z": 6}
    assert sim.peek("u1.total") == 6
    with pytest.raises(ValueError, match="Ambiguous"):
        sim.peek(top.hi.total)
    assert len(sim.regs) == 2
    assert AigerExporter(ir).get_aag() == AigerExporter(ir.flatten()).get_aag()
    assert "hw.module" in ir.to_mlir()


def test_wrapped_children_keep_independent_reset_semantics():
    class Unreset(Inc):
        def elaborate(self):
            r = Register(UInt(self.width), reset=False)
            r <<= self.io.x
            self.io.y <<= r

    class Wrapped(Inc):
        def elaborate(self):
            stage = Component.from_ir(Unreset().to_ir())
            stage.io.x <<= self.io.x
            self.io.y <<= stage.io.y

    class Mixed(Pair):
        def elaborate(self):
            lo, hi = self.make(), Acc()
            lo.io.x <<= self.io.a
            hi.io.x <<= self.io.b
            self.io.y <<= lo.io.y
            self.io.z <<= hi.io.y

    mixed = Mixed(Wrapped).to_ir()
    both = Mixed(Acc).to_ir()
    lo, hi = mixed._instances
    assert lo.target.clk is not None and lo.target.rst is None
    assert hi.target.clk is not None and hi.target.rst is not None
    assert mixed.to_verilog().count(".rst(rst)") == 1
    assert mixed.to_verilog().count(".clk(clk)") == 3
    for ir in (mixed, mixed.flatten(), ir_json.decode(ir_json.encode(mixed, {}))[0]):
        sim = Simulator(ir).set("a", 9).set("b", 2).step()
        assert sim.peek_outputs() == {"y": 9, "z": 3}
        sim.reset()
        assert sim.peek_outputs() == {"y": 9, "z": 1}
        sim.set("a", 7).step()
        assert sim.peek_outputs() == {"y": 7, "z": 1}
        assert ir.to_mlir().count("reset async") == 1
        for inline in (False, True):
            rtl = ir.to_verilog(inline=inline)
            assert rtl.count("always @(posedge clk)") == rtl.count("or posedge rst") == 1
            assert "def machineFrom" in ir_to_lean(ir, options=LeanExportOptions("Mixed", inline=inline))
    assert golden_and_key(mixed)[2] == golden_and_key(mixed.flatten())[2] != golden_and_key(both)[2]
    assert "def machineFrom" not in ir_to_lean(both, options=LeanExportOptions("Both"))


def test_flattening_keeps_probes_without_rewiring_the_parent():
    top = Pair(Acc)
    ir = top.to_ir()
    rtl = ir.to_verilog()
    assert not ir._probes and not ir.for_backend()._probes
    for model in (ir, ir.flatten()):
        sim = Simulator(model).set(top.io.a, 1).set(top.io.b, 4)
        sim.watch(top.lo.io.y + top.hi.io.y, "sum")
        sim.step()
        assert sim.get_watch("sum") == 7
        assert sim.peek("u0.total") == sim.get(top.lo.io.y) == 2
        assert sim.peek("u1.total") == sim.get(top.hi.io.y) == 5
        with pytest.raises(ValueError, match="Ambiguous"):
            sim.peek(top.lo.total)
    assert top.lo.io.y._source_instance is ir._instances[0]
    assert top.lo.io.y._driver is None
    assert ir.to_verilog() == rtl


def test_variant_scope_and_failed_construction_restore():
    class V(Inc, VerifiedComponent):
        def __init__(self):
            self.io = IORecord(x=Input(UInt(4)), y=Output(UInt(4)))
            self.build()

        def model(self):
            self.io.y <<= self.io.x

    class Broken(Inc):
        def elaborate(self):
            super().elaborate()
            raise RuntimeError("trial")

    class Top(Pair):
        def elaborate(self):
            cache = shared_cache()
            v = V()
            with pytest.raises(RuntimeError, match="trial"):
                Broken()
            assert shared_cache() is cache
            with build_context("model"), flat_emit():
                w = V()
            v.io.x <<= self.io.a
            w.io.x <<= self.io.b
            self.io.y <<= v.io.y
            self.io.z <<= w.io.y

    ir = Top().to_ir()
    assert [i.target.variant for i in ir._instances] == ["impl", "model"]
    assert Simulator(ir).set("a", 1).set("b", 2).eval().peek_outputs() == {"y": 2, "z": 2}


def test_import_twice_and_preserve_unbound_formals():
    ir = Inc().to_ir()
    top = SpireIR("top")
    for k in range(2):
        u = Component.from_ir(ir)
        u.io.x <<= k
        y = top.output(UInt(4), f"y{k}")
        y <<= u.io.y
    assert Simulator(top).peek_outputs() == {"y0": 1, "y1": 2}
    assert ir._ports[0]._driver is None
    assert top._instances[0].target is top._instances[1].target


def test_unbound_input_and_partial_model():
    class Bad(Tile):
        def elaborate(self):
            self.io.y <<= Inc().io.y

    with pytest.raises(ValueError, match="Unbound"):
        Bad().to_ir()

    class Partial(Pair, CustomVerilogComponent):
        def elaborate(self):
            self.io.y <<= 0

        def custom_verilog(self):
            return "assign y = 0; assign z = 0;"

    with pytest.raises(ValueError, match="missing outputs.*z"):
        Partial().to_ir()


def test_blackbox_policies_and_custom_boundary():
    class Blackbox(Inc, CustomVerilogComponent):
        def elaborate(self):
            pass

        def custom_verilog(self):
            return "assign y = x;"

    ir = Pair(Blackbox).to_ir()
    assert ir.to_verilog(inline=True).count("assign y = x;") == 1
    assert Simulator(ir).set("a", 7).eval().get("y") == 0
    report = ir.analyze()
    assert report.max_depth is None and report.output_depth == {"y": None, "z": None}
    for action in (ir.to_mlir, lambda: AigerExporter(ir).get_aag()):
        with pytest.raises(NotImplementedError, match="blackbox"):
            action()
    with pytest.raises(NotImplementedError, match="custom_verilog"):
        ir_json.encode(ir, {})


@pytest.mark.parametrize("child", [Tile, Acc])
def test_roundtrip_hierarchy(child):
    ir = Pair(child).to_ir()
    payload = ir_json.encode(ir, {"DEPTH": 3})
    restored, constants = ir_json.decode(payload)
    assert constants == {"DEPTH": 3}
    assert restored._instances[0].target is restored._instances[1].target
    assert restored.to_verilog() == ir.to_verilog()
    assert golden_and_key(ir)[1:] == golden_and_key(restored)[1:] == golden_and_key(ir.flatten())[1:]
    assert ir_to_lean(restored, options=LeanExportOptions("Circuit"))
    invalid = json.loads(payload)
    invalid["definitions"][0]["instances"][0][1] = 0
    with pytest.raises(DesignDBError, match="recursive"):
        ir_json.decode(json.dumps(invalid))


def test_real_prefix_adders_share_within_one_build(monkeypatch):
    from spire.arithmetic.prefix_adders.adders import StageBasedPrefixAdder
    original = StageBasedPrefixAdder.elaborate
    widths = []

    def track(self):
        widths.append(self.aw)
        original(self)

    monkeypatch.setattr(StageBasedPrefixAdder, "elaborate", track)

    class Adders(Component):
        def __init__(self):
            self.io = IORecord(x=Input(UInt(8)), y=Output(UInt(9)), z=Output(UInt(9)))
            self.elaborate()

        def elaborate(self):
            lo = StageBasedPrefixAdder(8, 8)
            hi = StageBasedPrefixAdder(8, 8)
            StageBasedPrefixAdder(7, 8)
            lo.io.a <<= self.io.x
            lo.io.b <<= 1
            hi.io.a <<= lo.io.y
            hi.io.b <<= self.io.x
            self.io.y <<= lo.io.y
            self.io.z <<= hi.io.y

    ir = Adders().to_ir()
    assert widths == [8, 7]
    assert ir._instances[0].target is ir._instances[1].target
    assert Adders().to_verilog() == ir.to_verilog()
    assert widths == [8, 7, 8, 7]
    assert Simulator(ir).set("x", 200).eval().peek_outputs() == {"y": 201, "z": 401}


def test_feedback_checks_real_signal_dependencies():
    class Feedback(Inc):
        child = Acc

        def elaborate(self):
            stage = self.child()
            stage.io.x <<= stage.io.y
            self.io.y <<= stage.io.y

    ir = Feedback().to_ir()
    sim = Simulator(ir)
    assert sim.peek_next("u0.total") == 2
    sim.step(3)
    assert sim.get("y") == 8
    assert ir_to_lean(ir, options=LeanExportOptions("Feedback")) == ir_to_lean(
        ir.flatten(), options=LeanExportOptions("Feedback"))
    Feedback.child = Inc
    with pytest.raises(RuntimeError, match="Combinational cycle"):
        Feedback().to_ir()


def test_unsupported_config_falls_back_and_captures_are_rejected():
    class Configured(Inc):
        def __init__(self, config):
            self.config = config
            super().__init__()

    mutable = object()
    lo, hi = Pair(lambda width: Configured(mutable)).to_ir()._instances
    assert lo.target is not hi.target

    class Capture(Inc):
        def elaborate(self):
            self.io.y <<= outer

    outer = Input(UInt(4), name="outside")
    with pytest.raises(ValueError, match="foreign signal"):
        Pair(Capture)


def test_parent_must_use_child_ports_for_wiring():
    class Parent(Inc):
        def elaborate(self):
            stage = Acc()
            stage.io.x <<= self.io.x
            self.io.y <<= stage.total

    with pytest.raises(ValueError, match="foreign signal 'total'"):
        Parent().to_ir()
    with pytest.raises(ValueError, match="foreign signal 'total'"):
        Pair(Parent)


def test_two_rams_share_rtl_and_keep_independent_stores():
    from spire.primitives.primitive_ram import RamPrimitive

    class Rams(Pair):
        def elaborate(self):
            for data, output in [(self.io.a, self.io.y), (self.io.b, self.io.z)]:
                ram = RamPrimitive(UInt(4), 4)
                ram.io.w0_addr <<= 2
                ram.io.w0_en <<= 1
                ram.io.w0_data <<= data
                ram.io.r0_addr <<= 2
                output <<= ram.io.r0_data

    ir = Rams().to_ir()
    assert ir.to_verilog().count("module RamPrimitive ") == 1
    sim = Simulator(ir).set("a", 4).set("b", 11)
    sim.step()
    assert sim.peek_outputs() == {"y": 4, "z": 11}
    assert sim.get_mem("u0.ram")[2] == 4
    assert sim.get_mem("u1.ram")[2] == 11


def test_standalone_occurrence_handles_survive_lowering():
    for child in (Pair().lo, Pair(Tile).hi, Component.from_ir(Inc().to_ir())):
        for top in (child, child.to_ir().flatten()):
            sim = Simulator(top).set(child.io.x, 4).eval()
            assert sim.get(child.io.y) == (6 if isinstance(child, Tile) else 5)


@pytest.mark.lean
def test_lean_hierarchy_agrees_with_flat_evaluation_and_trace(tmp_path):
    from spire.design_db.lean.bridge import interface_to_lean, ir_ports, lake_build, write_lean_project

    from spire.design_db.lean.structured import Fold, IRComposite, cons, head
    from spire.expr import fit_width

    class Folding(Inc):
        def elaborate(self):
            def step(acc, k):
                return cons(fit_width(head(acc) + 1, UInt(4)), [])

            self.io.y <<= Fold(step, IRComposite([self.io.x]), [0, 1])[0]

    class Unreset(Inc):
        def elaborate(self):
            r = Register(UInt(4), name="r", reset=False)
            r <<= self.io.x
            self.io.y <<= r

    roots = ["Interface", "Check"]
    (tmp_path / "Interface.lean").write_text(interface_to_lean(ir_ports(Pair().to_ir())))
    for child in (Tile, Acc, Unreset, Folding):
        ir, _ = ir_json.decode(ir_json.encode(Pair(child).to_ir(), {}))
        for inline in (False, True):
            name = child.__name__ + ("Flat" if inline else "Hier")
            roots.append(name)
            text = ir_to_lean(ir, options=LeanExportOptions(name, inline=inline))
            (tmp_path / f"{name}.lean").write_text(text)
    imports = "\n".join(f"import {name}" for name in roots[2:])
    (tmp_path / "Check.lean").write_text(imports + """
open Interface
example (i : Inputs) : TileFlat.eval i = TileHier.eval i := by rfl
example (i : Inputs) : FoldingFlat.eval i = FoldingHier.eval i := by rfl
example (a b : Inputs) : AccFlat.machine.trace [a,b] = AccHier.machine.trace [a,b] := by rfl
example (a b : BitVec 4) (i : Inputs) :
    (UnresetHier.machineFrom ⟨⟨a⟩, ⟨b⟩⟩).trace [i] =
    (UnresetFlat.machineFrom ⟨a, b⟩).trace [i] := by rfl
""")
    write_lean_project(tmp_path, roots)
    lake_build(tmp_path, "Check")


def test_round_trip_rejects_reused_pins_and_invalid_drivers():
    data = json.loads(ir_json.encode(Pair().to_ir(), {}))
    parent, child = data["definitions"]
    lo, hi = parent["instances"]
    hi[2], saved = lo[2], hi[2]
    with pytest.raises(DesignDBError, match="invalid instance pin"):
        ir_json.decode(json.dumps(data))
    hi[2] = saved
    child["nodes"][child["ports"][1]][7] = None
    with pytest.raises(DesignDBError, match="undriven signal"):
        ir_json.decode(json.dumps(data))


def test_occurrence_skips_new_and_rebinds_port_aliases():
    calls = []

    class Tagged(Inc):
        __slots__ = ("tag", "result")

        def __new__(cls, *, tag):
            calls.append(tag)
            return super().__new__(cls)

        def __init__(self, *, tag):
            super().__init__()
            self.tag = tag
            self.result = self.io.y
            self.operand = self.io.x

    top = Pair(lambda width: Tagged(tag=width))
    assert calls == [4]
    assert top.hi.tag == 4
    assert top.lo.result is top.lo.io.y and top.hi.result is top.hi.io.y
    assert top.lo.operand is top.lo.io.x and top.hi.operand is top.hi.io.x


def test_unused_output_of_live_occurrence_is_probeable():
    class Half(Inc):
        def elaborate(self):
            stage = Pair(Acc)
            stage.io.a <<= self.io.x
            stage.io.b <<= 2
            self.io.y <<= stage.io.y

    ir = Half().to_ir()
    flat = ir.flatten()
    flat.collect_signals()
    assert len(flat._internals_of(("reg",))) == 1
    for model in (ir, flat):
        sim = Simulator(model).set("x", 1)
        sim.step()
        assert sim.get("y") == 2
        assert sim.peek("u0.z") == sim.peek("u0.u1.total") == 3


@pytest.mark.lean
def test_shared_adder_proof_and_binding_change(tmp_path):
    from spire.arithmetic.prefix_adders.adders import StageBasedPrefixAdder
    from spire.design_db.lean.bridge import interface_to_lean, ir_ports, lake_build, write_lean_project

    class Lanes(Component):
        def __init__(self):
            self.io = IORecord(**{f"{p}{k}": Output(UInt(9)) if p == "y" else Input(UInt(8))
                                  for k in range(8) for p in ("a", "b", "y")})
            self.elaborate()

        def elaborate(self):
            for k in range(8):
                u = StageBasedPrefixAdder(8, 8)
                u.io.a <<= getattr(self.io, f"a{k}")
                u.io.b <<= getattr(self.io, f"b{k}")
                y = getattr(self.io, f"y{k}")
                y <<= u.io.y

    top = Lanes()
    ir = top.to_ir()
    (tmp_path / "Interface.lean").write_text(interface_to_lean(ir_ports(ir)))
    for name in ("Flat", "Hier", "Changed"):
        if name == "Changed":
            ir._instances[0].inputs[1] <<= top.io.b1
        model = ir_to_lean(ir, options=LeanExportOptions(name, inline=name == "Flat"))
        (tmp_path / f"{name}.lean").write_text(model)
    fields = ",\n".join(f"  y{k} := addUU 9 i.a{k} i.b{k}" for k in range(8))
    (tmp_path / "Check.lean").write_text("""
import Std.Tactic.BVDecide
import Flat
import Hier
import Changed
open SpireSemantics Interface
set_option maxHeartbeats 0
set_option maxRecDepth 100000
example (i : Inputs) : Hier.eval i = Flat.eval i := by rfl

theorem add8 (i : Hier.Child0.Inputs) :
    (Hier.Child0.eval i).y = addUU 9 i.a i.b := by
  unfold Hier.Child0.eval
  spire_unfold
  bv_decide

def spec (i : Inputs) : Outputs := {
""" + fields + """
}
example (i : Inputs) : Hier.eval i = spec i := by
  simp only [Hier.eval, add8, spec]

example : ∃ i : Inputs, (Changed.eval i).y0 ≠ (spec i).y0 := by
  exact ⟨⟨0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0⟩, by decide⟩
""")
    write_lean_project(tmp_path, ["Interface", "Hier", "Flat", "Changed", "Check"])
    lake_build(tmp_path, "Check")


def test_custom_body_excludes_model_only_children_and_checks_required_pins():
    class Model(Tile, CustomVerilogComponent):
        requires_clock = True

        def custom_verilog(self):
            return "assign y = x + 4'd2;"

    top = Pair(Model)
    assert Simulator(top).set("a", 2).set("b", 9).eval().peek_outputs() == {"y": 4, "z": 11}
    text = top.to_verilog()
    assert text.count("module ") == 2 and "module Inc " not in text
    assert text.count(".clk(clk)") == 2
    assert "rst" not in text


def test_direct_ir_drops_disconnected_logic_on_each_collection():
    ir = SpireIR("Direct")
    x = ir.input(UInt(4), "x")
    y = ir.output(UInt(4), "y")
    r = ir.reg(UInt(4), "r", init=0)
    w = ir.wire(UInt(4), "w")
    r <<= x
    w <<= r
    y <<= w
    ir.collect_signals()
    assert {s.name for s in ir._signals} == {"clk", "rst", "x", "y", "w", "r"}

    y <<= 0
    ir.collect_signals()
    assert ir._signals == ir._ports
    assert ir.clk is None and ir.rst is None and not Simulator(ir).regs
    assert "posedge" not in ir.to_verilog()
    assert "roots" not in json.loads(ir_json.encode(ir, {}))


def test_custom_required_ports_survive_standalone_and_nested_emission():
    from spire.primitives import FIFOPrimitive, RamPrimitive, RomPrimitive

    ram = RamPrimitive(UInt(4), 4).to_ir()
    assert ram.clk is not None and ram.rst is None
    rom = RomPrimitive(UInt(4), 4, [0, 1, 2, 3]).to_ir()
    assert rom.clk is None and rom.rst is None
    fifo = FIFOPrimitive(UInt(4), 4).to_ir()
    assert fifo.clk is not None and fifo.rst is not None

    class Opaque(Inc, CustomVerilogComponent):
        requires_reset = True

        def elaborate(self):
            pass

        def custom_verilog(self):
            return "assign y = rst ? 0 : x;"

    assert Opaque().to_ir().clk is not None
    top = Pair(Opaque)
    for inline in (False, True):
        assert top.to_verilog(inline=inline).count(".rst(rst)") == 2
