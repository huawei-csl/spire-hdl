"""The gate's `transistors` system (spire.helpers heavy flow): every register bit counts, at a fixed 16 transistors.
yosys `stat -tech cmos` prices only a plain flip-flop ($_DFF_P_, 16) and prints `N+` for the others (with a reset or
an enable), and the flow kept only N: in step 10 of the contract slot plan an agent traded logic for registers for
free. Needs yosys (pyosys), no lake."""
from __future__ import annotations

from spire.helpers import TRANSISTORS_PER_REGISTER_BIT, extract_yosys_heavy_metrics_from_verilog

FLOPS = """\
module top(input clk, input rst, input en, input [3:0] d,
           output reg [3:0] q0, output reg [3:0] q1, output reg [3:0] q2, output reg [3:0] q3);
  always @(posedge clk) q0 <= d;                                        // plain: yosys prices it itself
  always @(posedge clk or posedge rst) if (rst) q1 <= 0; else q1 <= d;  // asynchronous reset: yosys has no price
  always @(posedge clk) if (en) q2 <= d;                                // enable: no price either
  always @(posedge clk) if (rst) q3 <= 0; else q3 <= d;                 // synchronous reset: no price either
endmodule
"""

HIERARCHY = """\
module sub(input clk, input rst, input [3:0] d, output reg [3:0] q);
  always @(posedge clk or posedge rst) if (rst) q <= 0; else q <= d ^ 4'h5;
endmodule
module top(input clk, input rst, input en, input [3:0] d, output [3:0] a, output [3:0] b, output reg [3:0] c);
  sub u0(clk, rst, d, a);
  sub u1(clk, rst, ~d, b);
  always @(posedge clk) if (en) c <= d;
endmodule
"""


def test_every_register_bit_counts_the_same():
    m = extract_yosys_heavy_metrics_from_verilog(FLOPS.splitlines())
    assert TRANSISTORS_PER_REGISTER_BIT == 16                            # yosys' own price of a plain flip-flop
    assert m["register_bits"] == 16 and m["logic_transistors"] == 0
    assert m["estimated_num_transistors"] == 16 * 16                     # was 64: only the plain ones


def test_registers_in_submodules_count_per_instance():
    m = extract_yosys_heavy_metrics_from_verilog(HIERARCHY.splitlines())
    assert m["register_bits"] == 2 * 4 + 4
    assert m["logic_transistors"] == 8 * 2                     # 8 inverters (~d; d ^ 5 in each sub), 2 transistors each
    assert m["estimated_num_transistors"] == m["logic_transistors"] + 12 * TRANSISTORS_PER_REGISTER_BIT


def test_a_combinational_design_is_unchanged():
    m = extract_yosys_heavy_metrics_from_verilog(
        ["module top(input [7:0] a, input [7:0] b, output [8:0] y);", "  assign y = a + b;", "endmodule"])
    assert m["register_bits"] == 0 and m["estimated_num_transistors"] == m["logic_transistors"] > 0
