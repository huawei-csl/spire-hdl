"""`Register(..., reset=False)`: a register the framework reset does not touch. Verilog puts it in a clock-only block
(random start under SPIRE_RANDOM_INIT), the simulator starts it random and leaves it alone on reset, AIGER writes an
uninitialized latch, and the Lean bridge gives the start state a parameter `u : Unreset` that the statement
quantifies. A golden must reset every register."""
from __future__ import annotations

import shutil

import pytest

from spire import Bool, Component, IORecord, Input, Output, Register, Simulator, UInt
from spire.aiger import AigerExporter
from spire.design_db.lean.bridge import LeanExportOptions, has_no_reset, netlist_to_lean, quantify_no_reset
from spire.design_db.verify_lean import golden_lean_capture
from spire.expr import mux


class Hold(Component):
    """`cnt` resets to 1 and counts; `data` has no reset: it loads `d` while `load` is high, else holds."""

    def __init__(self):
        self.io = IORecord(d=Input(UInt(40)), load=Input(Bool()), q=Output(UInt(4)), y=Output(UInt(40)))
        self.elaborate()

    def elaborate(self):
        cnt = Register(UInt(4), init=1, name="cnt"); data = Register(UInt(40), name="data", reset=False)
        cnt <<= cnt + 1
        data <<= mux(self.io.load, self.io.d, data)
        self.io.q <<= cnt; self.io.y <<= data


def hold():
    return Hold().to_netlist("hold", with_clock=True, with_reset=True)


def test_a_register_without_reset_takes_no_init():
    assert Register(UInt(8), name="r", reset=False)._no_reset and not Register(UInt(8), name="s")._no_reset
    with pytest.raises(ValueError, match="reset=False"):
        Register(UInt(8), init=1, name="t", reset=False)


def test_verilog_clock_only_block_and_random_start_for_simulation():
    v = hold().to_verilog()
    reset_block = v.split("always @(posedge clk or posedge rst) begin")[1].split("\n  end\n")[0]
    assert "cnt <= 4'd1;" in reset_block and "data" not in reset_block
    assert "  always @(posedge clk) begin\n    data <= sig_1;\n  end\n" in v
    assert "`ifdef SPIRE_RANDOM_INIT" in v and "    data = {$urandom, $urandom};" in v   # 40 bits: two draws
    assert v.count("always @(posedge clk) begin") == 1


def test_simulator_random_start_untouched_by_reset_loads_while_reset_held():
    a, b, c = (Simulator(hold(), seed=s) for s in (0, 0, 1))
    assert a.get("data") == b.get("data") != c.get("data")                            # seeded start
    assert a.get("cnt") == 1
    start = a.get("data")
    a.set("cnt", 9).reset(True)
    assert a.get("cnt") == 1 and a.get("data") == start                                # reset leaves it alone
    a.set("load", 1).set("d", 77).eval(); a.step()                                     # reset still held
    assert a.get("cnt") == 1 and a.get("data") == 77                                   # the flop still loads


def latch_lines(netlist) -> list:
    aag = AigerExporter(netlist).get_aag()
    _, _, n_in, n_latch, _, _ = aag[0].split()
    return aag[1 + int(n_in):1 + int(n_in) + int(n_latch)]


def test_aiger_writes_uninitialized_latches_without_the_reset_mux():
    latches = latch_lines(hold())
    plain = [l.split() for l in latches if len(l.split()) == 2]
    uninit = [l.split() for l in latches if len(l.split()) == 3]
    assert len(plain) == 4 and len(uninit) == 40 and all(q == r for q, _, r in uninit)


def test_lean_start_state_takes_the_registers_without_reset():
    text = netlist_to_lean(hold(), options=LeanExportOptions(namespace="C"))
    assert "structure Unreset where\n  data : BitVec 40" in text
    assert "def initFrom (u : Unreset) : State :=\n  {\n    cnt := BitVec.ofNat 4 1,\n    data := u.data\n  }" in text
    assert "def machineFrom (u : Unreset) : Machine Inputs Outputs State := ⟨initFrom u, next, out⟩" in text
    assert "def init " not in text and "def machine " not in text
    assert has_no_reset(hold())
    assert quantify_no_reset("Spec.Correct 12 C.machine", "C") == "∀ u : C.Unreset, Spec.Correct 12 (C.machineFrom u)"
    assert quantify_no_reset("Spec.Correct C.machine C.stateBits C.flipBit", "C") == \
        "∀ u : C.Unreset, Spec.Correct (C.machineFrom u) C.stateBits C.flipBit"
    with pytest.raises(ValueError, match="does not name"):
        quantify_no_reset("Spec.Correct C.eval", "C")


def test_without_the_flag_nothing_changes():
    class Count(Component):
        def __init__(self):
            self.io = IORecord(q=Output(UInt(4)))
            self.elaborate()

        def elaborate(self):
            cnt = Register(UInt(4), init=1, name="cnt")
            cnt <<= cnt + 1
            self.io.q <<= cnt
    n = Count().to_netlist("count", with_clock=True, with_reset=True)
    assert not has_no_reset(n) and "SPIRE_RANDOM_INIT" not in n.to_verilog()
    assert "def machine : Machine Inputs Outputs State := ⟨init, next, out⟩" in \
        netlist_to_lean(n, options=LeanExportOptions(namespace="C"))
    assert [len(l.split()) for l in latch_lines(n)] == [2] * 4


def test_a_golden_must_reset_every_register():
    assert golden_lean_capture(hold(), ports=[]) is None


TB = """module tb;
  logic clk = 0, rst = 1, load = 0;
  logic [39:0] d = 0;
  wire [3:0] q;
  wire [39:0] y;
  hold dut (.clk(clk), .rst(rst), .d(d), .load(load), .q(q), .y(y));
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
def test_the_gate_testbench_starts_them_random(tmp_path):
    from spire.design_db.verify_sim import run_contract_tb
    (tmp_path / "tb").mkdir()
    (tmp_path / "tb" / "tb.sv").write_text(TB); (tmp_path / "tb" / "vectors.dat").write_text("0\n")
    (tmp_path / "design.v").write_text(hold().to_verilog())
    assert run_contract_tb(tmp_path / "tb", tmp_path / "design.v", tmp_path / "run")["pass"]   # not the zero start
