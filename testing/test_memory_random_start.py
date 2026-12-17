"""Memory storage has no reset: without `init=`, simulation with SPIRE_RANDOM_INIT defined (the Design DB gate's
testbench builds) starts the array and the registered-read register with random values, as `Register(..., reset=False)`
does. Synthesis never defines it."""
from __future__ import annotations

import shutil

import pytest

from spire import Component, IORecord, Input, Output, UInt
from spire.expr import Const
from spire.primitives import MemoryPrimitive


class Peek(Component):
    """A memory that is never written: a read shows its start value."""

    def __init__(self, registered=False, init=None):
        self.io = IORecord(a=Input(UInt(2)), y=Output(UInt(40)))
        self._registered, self._init = registered, init
        self.elaborate()

    def elaborate(self):
        m = MemoryPrimitive(UInt(40), depth=4, registered_read=self._registered, init=self._init, name="m")
        m.io.write_addr <<= self.io.a; m.io.write_data <<= Const(0, UInt(40)); m.io.write_enable <<= Const(0, UInt(1))
        m.io.read_addr <<= self.io.a
        if self._registered:
            m.io.read_enable <<= Const(1, UInt(1))
        self.io.y <<= m.io.read_data


def peek(**kw):
    return Peek(**kw).to_netlist("peek", with_clock=True, with_reset=True).to_verilog()


def test_random_start_of_the_array_and_the_read_register():
    v = peek(registered=True)
    assert "`ifdef SPIRE_RANDOM_INIT" in v
    assert "for (m__i = 0; m__i < 4; m__i = m__i + 1) m[m__i] = {$urandom, $urandom};" in v
    assert "    m__rd0 = {$urandom, $urandom};" in v


def test_an_initialized_memory_keeps_its_init():
    assert "SPIRE_RANDOM_INIT" not in peek(init=[1, 2, 3, 4])


TB = """module tb;
  logic clk = 0, rst = 1;
  logic [1:0] a = 2;
  wire [39:0] y;
  peek dut (.clk(clk), .rst(rst), .a(a), .y(y));
  always #5 clk = ~clk;
  initial begin
    @(negedge clk); rst = 0; @(negedge clk);
    $display("TB_CYCLES total=1");
    $display("TB_SUMMARY total=1 errors=%0d", y == 40'd0 ? 1 : 0);
    if (y != 40'd0) $display("PASS"); else $display("FAIL");
    $finish;
  end
endmodule
"""


@pytest.mark.skipif(shutil.which("verilator") is None, reason="needs verilator")
@pytest.mark.parametrize("registered", [False, True])
def test_the_gate_testbench_starts_memories_random(tmp_path, registered):
    from spire.design_db.verify_sim import run_contract_tb
    (tmp_path / "tb").mkdir()
    (tmp_path / "tb" / "tb.sv").write_text(TB); (tmp_path / "tb" / "vectors.dat").write_text("0\n")
    (tmp_path / "design.v").write_text(peek(registered=registered))
    assert run_contract_tb(tmp_path / "tb", tmp_path / "design.v", tmp_path / "run")["pass"]   # not the zero start
