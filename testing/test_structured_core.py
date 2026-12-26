"""Structured hardware is usable independently of the Lean backend and Design DB."""
import subprocess
import sys


def test_structured_hardware_in_a_fresh_interpreter():
    subprocess.run([sys.executable, "-c", """
import sys
from spire import Simulator, SpireIR, UInt
from spire.structured import Fold, IRComposite, apply_at, cons, head, tail

ir = SpireIR("Stride")
x = ir.input(UInt(4), "x")
y = ir.output(UInt(4), "y")
def step(bits, k):
    return apply_at(bits, 2 * k, lambda r: cons(~head(r), tail(r)))

y <<= Fold(step, IRComposite([x[i] for i in range(4)]), [0, 1])
assert Simulator(ir).set("x", 3).get("y") == 6
assert "module Stride" in ir.to_verilog()
assert "spire.design_db" not in sys.modules
assert "spire.backends.lean" not in sys.modules
"""], check=True)
