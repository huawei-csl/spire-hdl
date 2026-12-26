"""Replay every input and compare every output of the emitted Verilog on the Spire trace."""
from pathlib import Path
from subprocess import run

from spire.backends.lean import ir_ports


def compare(ir, samples):
    ports = ir_ports(ir)
    inputs, outputs = ([p for p in ports if p["dir"] == d] for d in ("input", "output"))
    ni, no = (sum(p["width"] for p in group) for group in (inputs, outputs))

    def bits(ports, values):
        return "".join(format(values[p["name"]], f'0{p["width"]}b') for p in ports)

    def connect(ports, bus, top):
        for p in ports:
            start = top - p["width"]
            yield f'.{p["name"]}({bus}[{top - 1}:{start}])'
            top = start

    vectors = [bits(inputs, i) + bits(outputs, o) for i, o in samples]
    Path("build/trace.mem").write_text("\n".join(vectors) + "\n")
    pins = ",\n    ".join([*connect(inputs, "stim", ni), *connect(outputs, "obs", no)])
    Path("build/Replay.sv").write_text(f"""module Replay;
  reg clk = 0, rst = 0;
  reg [{ni + no - 1}:0] vectors[0:{len(samples) - 1}];
  reg [{ni - 1}:0] stim;
  reg [{no - 1}:0] expected;
  wire [{no - 1}:0] obs;
  Mesh dut (.clk(clk), .rst(rst),
    {pins});
  initial begin
    $readmemb("build/trace.mem", vectors);
    #1 rst = 1; #1 clk = 1; #1 clk = 0; #1 rst = 0;
    for (integer t = 0; t < {len(samples)}; t++) begin
      {{stim, expected}} = vectors[t];
      #1;
      if (obs !== expected) $fatal(1, "cycle %d: RTL %h, Spire %h", t, obs, expected);
      #1 clk = 1; #1 clk = 0;
    end
    $display("PASS Verilog, {len(outputs)} outputs, {len(samples)} cycles");
    $finish;
  end
endmodule
""")
    run(["iverilog", "-g2012", "-s", "Replay", "-o", "build/replay.vvp", "build/Mesh.v", "build/Replay.sv"], check=True)
    run(["vvp", "build/replay.vvp"], check=True)
