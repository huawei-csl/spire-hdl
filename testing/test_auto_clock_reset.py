"""Infer clock and reset inputs from the reachable hardware."""

import pytest

from spire import Component, IORecord, ImportedComponent, Input, Output, SpireIR, UInt, Bool
from spire.expr import Register, reset_shared_cache
from spire.primitives import FIFOPrimitive, RomPrimitive
from spire.simulator import Simulator


class _Adder(Component):
    def __init__(self):
        self.io = IORecord(a=Input(UInt(8)), b=Input(UInt(8)), y=Output(UInt(9)))
        self.elaborate()

    def elaborate(self):
        self.io.y <<= self.io.a + self.io.b


class _Acc(Component):
    def __init__(self):
        self.io = IORecord(a=Input(UInt(8)), y=Output(UInt(16)))
        self.elaborate()

    def elaborate(self):
        acc = Register(UInt(16), init=0, name="acc")
        acc <<= acc + self.io.a
        self.io.y <<= acc


class _FifoTop(Component):
    def __init__(self):
        self.io = IORecord(push=Input(Bool()), pop=Input(Bool()), din=Input(UInt(8)),
                           dout=Output(UInt(8)), full=Output(Bool()), empty=Output(Bool()))
        self.elaborate()

    def elaborate(self):
        fifo = FIFOPrimitive(UInt(8), depth=4)
        fifo.io.push <<= self.io.push
        fifo.io.pop <<= self.io.pop
        fifo.io.din <<= self.io.din
        self.io.dout <<= fifo.io.dout
        self.io.full <<= fifo.io.full
        self.io.empty <<= fifo.io.empty


class _AsyncRomTop(Component):
    def __init__(self):
        self.io = IORecord(addr=Input(UInt(2)), dout=Output(UInt(8)))
        self.elaborate()

    def elaborate(self):
        rom = RomPrimitive(UInt(8), depth=4, init=[10, 20, 30, 40], registered_read=False)
        rom.io.read_addr <<= self.io.addr
        self.io.dout <<= rom.io.read_data


def _port_names(m):
    return [p.name for p in m._ports]


def test_spire_ir_round_trip_preserves_ports_and_logic():
    adder = _Adder()
    ir = adder.to_ir("add")
    assert isinstance(ir, SpireIR)
    wrapped = Component.from_ir(ir)
    shell = ImportedComponent(IORecord(a=Input(UInt(8)), b=Input(UInt(8)), y=Output(UInt(9))))
    assert shell.load_ir(ir) is shell
    for component in (wrapped, shell):
        assert component.io.a is not adder.io.a
        assert component.io.y is not adder.io.y
        assert component.io.y._source_instance.target is ir
        sim = Simulator(component)
        sim.set("a", 255).set("b", 1)
        sim.eval()
        assert sim.peek("y") == 256


def test_wrapped_ir_preserves_inferred_ports():
    for ir in (_Acc().to_ir(), _Adder().to_ir()):
        view = Component.from_ir(ir).to_ir()
        assert _port_names(view) == _port_names(ir)
        assert view.clk is ir.clk and view.rst is ir.rst


def test_combinational_design_gets_no_clock_or_reset():
    reset_shared_cache()
    m = _Adder().to_ir("add")
    assert m.clk is None and m.rst is None
    assert _port_names(m) == ["a", "b", "y"]
    v = _Adder().to_verilog("add")
    assert " clk" not in v and " rst" not in v and "always @" not in v


def test_registered_design_gets_clock_and_reset_ahead_of_data_ports():
    reset_shared_cache()
    m = _Acc().to_ir("acc")
    assert m.clk is not None and m.rst is not None
    assert _port_names(m) == ["clk", "rst", "a", "y"]
    assert m.clk is m._signals[0] and m.rst is m._signals[1]
    assert "posedge clk or posedge rst" in m.to_verilog()


def test_write_port_memory_is_clocked_async_rom_is_not():
    reset_shared_cache()
    fifo = _FifoTop().to_ir("fifo_top")
    assert fifo.clk is not None and fifo.rst is not None
    assert "posedge clk" in _FifoTop().to_verilog("fifo_top")
    reset_shared_cache()
    rom = _AsyncRomTop().to_ir("rom_top")
    assert rom.clk is None and rom.rst is None


def test_to_aag_and_analyze_and_simulator_accept_registered_component_flagless():
    reset_shared_cache()
    assert _Acc().to_aag("acc")[0].startswith("aag ")
    _Acc().analyze("acc")
    sim = Simulator(_Acc())
    assert sim.m.clk is not None and sim.m.rst is not None


def test_direct_ir_reinfers_framework_ports_on_rewiring():
    ir = SpireIR("Direct")
    x = ir.input(UInt(4), "x")
    y = ir.output(UInt(4), "y")
    plain = ir.reg(UInt(4), "clk", reset=False)
    acc = ir.reg(UInt(4), "rst", init=1)
    plain <<= x
    acc <<= plain
    y <<= acc
    ir.collect_signals()
    assert _port_names(ir) == ["clk", "rst", "x", "y"]
    assert len({s.name for s in ir._signals}) == len(ir._signals)
    y <<= plain
    ir.collect_signals()
    assert _port_names(ir) == ["clk", "x", "y"]
    y <<= x
    ir.collect_signals()
    assert _port_names(ir) == ["x", "y"]
    with pytest.raises(ValueError, match="reset=False"):
        ir.reg(UInt(4), "invalid", init=1, reset=False)
