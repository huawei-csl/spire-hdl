"""Shared by the contract-slot tests (Lean and simulation arm): the clocked MAC of lean_matmul_helper as a
benchmark task, its testbench in the rtlscout contract, a python check, and design files."""
from __future__ import annotations

import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The slot's testbench, in the rtlscout contract (TB_CYCLES, TB_RUNSTATS, TB_SUMMARY, PASS): per run, reset, accumulate
# for K cycles, clear, and check y = 0 in the cycle after the clear; a run takes K + 2 cycles, K = 4 + run (ENV = 1,
# the frozen default) or 8 + run (ENV = 2). STRICT = 1 also checks that one product after the clear lands in y one
# cycle later: the golden does, the retimed MAC (product registered first) does not, and the contract allows both.
TB = """module tb #(parameter int ENV = 1, parameter int STRICT = 0, parameter int RUNS = 4);
  logic clk = 0, rst = 1, en = 0, clear = 0;
  logic signed [7:0] a = 0, b = 0;
  wire signed [23:0] y;
  mac dut (.clk(clk), .rst(rst), .a(a), .b(b), .en(en), .clear(clear), .y(y));
  always #5 clk = ~clk;
  int total = 0, errors = 0, checks = 0, longest = 0;
  initial begin
    for (int r = 0; r < RUNS; r++) begin
      int k, c;
      k = (ENV == 2 ? 8 : 4) + r; c = 0;
      rst = 1; @(negedge clk); rst = 0;
      for (int j = 0; j < k; j++) begin a = 8'(j + 1); b = 8'(r + 2); en = 1; @(negedge clk); c++; end
      en = 0; clear = 1; @(negedge clk); c++;
      clear = 0; checks++; if (y !== 24'sd0) errors++;
      if (STRICT != 0) begin
        a = 8'sd3; b = 8'sd5; en = 1; @(negedge clk); en = 0;
        checks++; if (y !== 24'sd15) errors++;
      end
      @(negedge clk); c++;
      total += c; if (c > longest) longest = c;
    end
    $display("TB_CYCLES total=%0d", total);
    $display("TB_RUNSTATS runs=%0d mean=%0.2f max=%0d", RUNS, real'(total) / RUNS, longest);
    $display("TB_SUMMARY total=%0d errors=%0d", checks, errors);
    if (errors == 0) $display("PASS"); else $display("FAIL");
    $finish;
  end
endmodule
"""

COPIED = {'description.md': '# mac_clear\n\nClear empties the accumulator.\n', 'tb.sv': TB, 'vectors.dat': '0 1\n'}


def design_text(name: str, constants: str = '') -> str:
    """A design file for one MAC variant, its module named `mac` as the testbench expects."""
    return (f'import sys\nsys.path.insert(0, {str(HERE)!r})\nfrom lean_matmul_helper import mac_components\n'
            f'{constants}def build():\n    net = mac_components()[{name!r}]()\n    net.name = "mac"\n    return net\n')


# A python check (the simulation arm's sim.python_checks): the design in Spire's simulator, `--runs=K` times
# accumulate, clear, and y must be 0 in the next cycle; prints TB_CLEAR … and PASS, or FAIL.
CHECK_CLEAR = '''import importlib.util
import sys
from spire import Simulator

spec = importlib.util.spec_from_file_location("candidate", sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
runs = next((int(a.split("=")[1]) for a in sys.argv[2:] if a.startswith("--runs=")), 3)
sim = Simulator(mod.build())
sim.reset(True); sim.reset(False)
errors = 0
for k in range(runs):
    sim.set("a", 3).set("b", 5).set("en", 1).set("clear", 0).eval(); sim.step()
    sim.set("en", 0).set("clear", 1).eval(); sim.step()
    sim.set("clear", 0).eval()
    errors += sim.get("y", signed=True) != 0
print(f"TB_CLEAR runs={runs} errors={errors}")
print("PASS" if errors == 0 else "FAIL")
'''

# A faulty MAC: it ignores clear, so the testbench and the python check fail it.
NO_CLEAR = '''from spire import Bool, Component, IORecord, Input, Output, Register, SInt
from spire.expr import mux


class NoClear(Component):
    def __init__(self):
        self.io = IORecord(a=Input(SInt(8)), b=Input(SInt(8)), en=Input(Bool()), clear=Input(Bool()),
                           y=Output(SInt(24)))
        self.elaborate()

    def elaborate(self):
        acc = Register(SInt(24), init=0, name="acc")
        acc <<= mux(self.io.en, acc + self.io.a * self.io.b, acc)
        self.io.y <<= acc


def build():
    return NoClear().to_netlist("mac", with_clock=True, with_reset=True)
'''

# The golden MAC with a copy of its accumulator: y reads both, and they differ only after a register upset. Synthesis
# merges the two registers, so the copy and the comparison count only in a slot with keep_registers.
SHADOW = '''from spire import Bool, Component, IORecord, Input, Output, Register, SInt
from spire.expr import mux


class Shadow(Component):
    def __init__(self):
        self.io = IORecord(a=Input(SInt(8)), b=Input(SInt(8)), en=Input(Bool()), clear=Input(Bool()),
                           y=Output(SInt(24)))
        self.elaborate()

    def elaborate(self):
        acc = Register(SInt(24), init=0, name="acc"); copy = Register(SInt(24), init=0, name="acc_copy")
        nxt = mux(self.io.clear, 0, mux(self.io.en, acc + self.io.a * self.io.b, acc))
        acc <<= nxt; copy <<= nxt
        self.io.y <<= mux(acc == copy, acc, 0)


def build():
    return Shadow().to_netlist("mac", with_clock=True, with_reset=True)
'''


ASAP7 = {'name': 'area', 'technology': 'asap7', 'target_delay': 500}           # an `rtlscout_metric`


def fake_rtlscout(monkeypatch) -> dict:
    """RTLScout's `measure_design`, replaced: it returns the readings the test sets and records its arguments."""
    state = {'values': {'area': 30.0, 'delay': 300.0}, 'calls': []}

    def measure_design(design_v, **setting):
        state['calls'].append(setting)
        return dict(state['values']), {'target_delay': setting.get('target_delay')}
    module = types.ModuleType('rtlscout.design_db_score'); module.measure_design = measure_design
    monkeypatch.setitem(sys.modules, 'rtlscout', types.ModuleType('rtlscout'))
    monkeypatch.setitem(sys.modules, 'rtlscout.design_db_score', module)
    return state
