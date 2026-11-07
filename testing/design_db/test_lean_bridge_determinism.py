"""spire.design_db.lean.bridge: the translation is the same text in every process. The let-sharing walk used to
iterate a set of `id()`s (memory addresses), so the `let` order and the `w`, `w_2`, ... names changed from run to run
(same meaning, different file). Needs no lake: runs in CI."""
from __future__ import annotations

import subprocess
import sys

DESIGN = '''
from spire import Component, IORecord, Input, Output, UInt
from spire.expr import Register, fit_width
from spire.design_db.lean.bridge import LeanExportOptions, netlist_ports, netlist_to_lean


class Shared(Component):
    """Six registers; each register's next value uses two of six shared terms, so `next` binds six lets."""
    def __init__(self):
        self.io = IORecord(a=Input(UInt(8)), b=Input(UInt(8)), y=Output(UInt(8)))
        self.elaborate()

    def elaborate(self):
        regs = [Register(UInt(8), init=0, name=f"r{k}") for k in range(6)]
        terms = [fit_width((self.io.a ^ r) + self.io.b, UInt(8)) for r in regs]
        for k, r in enumerate(regs):
            r <<= fit_width(terms[k] + terms[(k + 1) % 6], UInt(8))
        self.io.y <<= regs[0]


net = Shared().to_netlist("shared", with_clock=True, with_reset=True)
print(netlist_to_lean(net, options=LeanExportOptions(namespace="C", ports=netlist_ports(net))), end="")
'''


def _translate() -> str:
    return subprocess.run([sys.executable, "-c", DESIGN], capture_output=True, text=True, check=True).stdout


def test_translation_is_identical_across_processes():
    runs = [_translate() for _ in range(4)]
    assert runs[0].count("  let ") >= 6, "the design must bind several shared nodes to exercise the let order"
    assert all(r == runs[0] for r in runs[1:])
