"""spire.design_db.lean.bridge: the translation is the same text in every process. The let-sharing walk used to
iterate a set of `id()`s (memory addresses), so the `let` order and the `w`, `w_2`, ... names changed from run to run
(same meaning, different file). Needs no lake: runs in CI."""
from __future__ import annotations

import subprocess
import sys

DESIGN = '''
from spire import Component, IORecord, Input, Output, UInt
from spire.expr import Register, fit_width
from spire.design_db.lean.bridge import LeanExportOptions, ir_ports, ir_to_lean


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


ir = Shared().to_ir("shared")
print(ir_to_lean(ir, options=LeanExportOptions(namespace="C", ports=ir_ports(ir))), end="")
'''


def _translate() -> str:
    return subprocess.run([sys.executable, "-c", DESIGN], capture_output=True, text=True, check=True).stdout


def test_translation_is_identical_across_processes():
    runs = [_translate() for _ in range(4)]
    assert runs[0].count("  let ") >= 6, "the design must bind several shared nodes to exercise the let order"
    assert all(r == runs[0] for r in runs[1:])


def test_inlined_folds_have_distinct_stable_names_without_mutation():
    import re
    from spire import Component, SpireIR, UInt
    from spire.design_db.lean.bridge import LeanExportOptions, ir_to_lean
    from spire.design_db.lean.structured import Fold, IRComposite
    from spire.design_db.lean.structured.ir import iter_structured

    child = SpireIR("Column")
    x = child.input(UInt(4), "x")
    y = child.output(UInt(2), "y")
    rows = IRComposite([[x[0], x[1]], [x[2], x[3]]])
    y <<= Fold(lambda h, k: h, rows, [0])[:, 0]

    ir = SpireIR("Pair")
    column = Component.from_ir(child).definition
    lo, hi = column(), column()
    lo.io.x <<= ir.input(UInt(4), "a")
    hi.io.x <<= ir.input(UInt(4), "b")
    out = ir.output(UInt(2), "y")
    out <<= lo.io.y ^ hi.io.y
    flat = ir.flatten()
    folds = [f for f in iter_structured(flat._ports) if isinstance(f, Fold)]
    assert len(folds) == 2 and folds[0].uid == folds[1].uid
    before = [(f.uid, set(vars(f))) for f in folds]
    options = LeanExportOptions("Pair")
    text = ir_to_lean(flat, options=options)
    assert len(set(re.findall(r"^def fold(\d+) ", text, re.M))) == 2
    assert ir_to_lean(flat, options=options) == text
    assert ir_to_lean(ir, options=LeanExportOptions("Pair", inline=True)) == text
    assert [(f.uid, set(vars(f))) for f in folds] == before
