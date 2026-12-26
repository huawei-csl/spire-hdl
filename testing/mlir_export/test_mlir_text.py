"""`to_mlir()` without CIRCT: the emitted text, and the designs it rejects."""
from __future__ import annotations

import re

import pytest

from spire import Component, Input, IORecord, Output, SInt, UInt
from spire.component import CustomVerilogComponent
from spire.expr import Bool, Register, Wire, mux, reset_shared_cache
from spire.ir import SpireIR
from spire.primitives import MemoryPrimitive, RamPrimitive, RomPrimitive


class Accumulator(Component):
    def __init__(self):
        self.io = IORecord(en=Input(Bool()), d=Input(SInt(4)), total=Output(SInt(8)))
        self.elaborate()

    def elaborate(self):
        acc = Register(SInt(8), init=-1)
        acc <<= mux(self.io.en, acc + self.io.d, acc)
        self.io.total <<= acc


@pytest.fixture(autouse=True)
def _clean_cache():
    reset_shared_cache()


def test_accumulator_text():
    assert Accumulator().to_ir("acc_top").to_mlir() == """\
hw.module @acc_top(in %clk: i1, in %rst: i1, in %en: i1, in %d: i4, out total: i8) {
  %0 = seq.to_clock %clk
  %1 = hw.constant 255 : i8
  %2 = comb.extract %acc from 7 : (i8) -> i1
  %3 = comb.concat %2, %acc : i1, i8
  %4 = comb.extract %d from 3 : (i4) -> i1
  %5 = comb.replicate %4 : (i1) -> i5
  %6 = comb.concat %5, %d : i5, i4
  %7 = comb.add %3, %6 : i9
  %8 = comb.extract %acc from 7 : (i8) -> i1
  %9 = comb.concat %8, %acc : i1, i8
  %10 = comb.mux %en, %7, %9 : i9
  %11 = comb.extract %10 from 0 : (i9) -> i8
  %acc = seq.firreg %11 clock %0 reset async %rst, %1 : i8
  hw.output %acc : i8
}
"""


def test_emission_is_repeatable_and_leaves_the_design_alone():
    ir = Accumulator().to_ir("dut")
    verilog = Accumulator().to_verilog("dut")
    text = ir.to_mlir()
    assert ir.to_mlir() == text
    assert ir.to_verilog() == verilog


def test_shared_modules_and_inline_export():
    from testing.test_hierarchy import Acc, Pair

    ir = Pair(Acc.define()).to_ir("Acc")  # the top and its child have the same requested name
    text = ir.to_mlir()
    assert text.count("hw.module ") == 2 and text.count("seq.firreg ") == 1
    assert 'hw.instance "u0" @Acc_1(clk: %clk: i1, rst: %rst: i1, x: %a: i4) -> (y: i4)' in text
    assert 'hw.instance "u1" @Acc_1(clk: %clk: i1, rst: %rst: i1, x: %b: i4) -> (y: i4)' in text
    flat = ir.to_mlir(inline=True)
    assert flat == ir.flatten().to_mlir()
    assert "hw.instance" not in flat and flat.count("seq.firreg ") == 2
    assert ir.to_mlir() == text and ir._instances[0].target.name == "Acc"


def test_nested_modules_use_distinct_names_per_definition():
    from testing.test_hierarchy import Pair, Tile

    text = Pair(Tile.define()).to_ir().to_mlir()
    assert text.count("hw.module ") == 3 and text.count("hw.instance ") == 4
    # Each inline Tile creates its own Inc definition, each used twice.
    text = Pair(Tile).to_ir().to_mlir()
    assert text.count(" @Inc(") == text.count(" @Inc_1(") == 3


def test_combinational_design_has_no_clock():
    m = SpireIR("comb_only")
    a = m.input(UInt(4), "a")
    y = m.output(UInt(4), "y")
    y <<= a
    assert m.to_mlir() == "hw.module @comb_only(in %a: i4, out y: i4) {\n  hw.output %a : i4\n}\n"


def test_very_wide_constant():
    m = SpireIR("wide")
    y = m.output(UInt(20000), "y")
    y <<= (1 << 19999) + 1   # more digits than Python converts to decimal
    assert f"hw.constant {hex((1 << 19999) + 1)} : i20000" in m.to_mlir()


@pytest.mark.parametrize("make,expected,absent", [
    (lambda: RamPrimitive(UInt(8), 4), r"seq\.firmem 0, 1, undefined, undefined : <4 x 8>", "comb.icmp"),
    (lambda: RamPrimitive(UInt(8), 4, mask_chunks=2), r"seq\.firmem 0, 1, undefined, undefined : <4 x 8, mask 2>",
     "comb.icmp"),
    (lambda: RamPrimitive(UInt(8), 2, init=[3, 4]), r"%\S+\.1 = seq\.firreg %\d+ clock %0 preset 4 : i8", "firmem"),
    (lambda: MemoryPrimitive(UInt(8), 4, with_reset_arm=True), r"%\S+\.3 = seq\.firreg %\d+ clock %0 : i8", "firmem"),
    # highest index first; the word past the end reads as 0, as in the simulator
    (lambda: RomPrimitive(UInt(8), 1, [7]), r"hw\.aggregate_constant \[0 : i8, 7 : i8\] : !hw\.array<2xi8>", "seq."),
], ids=["ram", "ram_masked", "ram_init", "reset_arm", "rom"])
def test_memory_forms(make, expected, absent):
    text = make().to_ir("dut").to_mlir()
    assert re.search(expected, text), text
    assert absent not in text


# ------------------------------------------------------------- rejected designs

@pytest.mark.parametrize("ports", [{"y": Output(UInt(8))}, {}], ids=["output", "no_output"])
def test_blackbox_is_rejected(ports):
    class Blackbox(CustomVerilogComponent):
        def __init__(self):
            self.io = IORecord(a=Input(UInt(8)), **ports)
            self.elaborate()

        def elaborate(self):
            pass

        def custom_verilog(self):
            return ""

    with pytest.raises(NotImplementedError, match="blackbox"):
        Blackbox().to_ir("dut").to_mlir()


def _ir_with_output(driver):
    m = SpireIR("dut")
    y = m.output(UInt(4), "y")
    if driver is not None:
        y <<= driver
    return m


def test_undriven_signals_are_rejected():
    with pytest.raises(ValueError, match="'y' .* has no driver"):
        _ir_with_output(None).to_mlir()
    with pytest.raises(ValueError, match="'w' .* has no driver"):
        _ir_with_output(Wire(UInt(4), name="w")).to_mlir()


def test_combinational_loop_is_rejected():
    w = Wire(UInt(4), name="w")
    w <<= ~w
    with pytest.raises(RuntimeError, match="Combinational loop"):
        _ir_with_output(w).to_mlir()
