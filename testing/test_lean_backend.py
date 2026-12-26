"""Standalone Lean export, including generation on machines without the toolchain."""
import os
import subprocess
import sys

import pytest

from spire import Component, SpireIR, UInt
from spire.backends.lean import LeanExportOptions, export_project
from spire.structured import Fold, IRComposite, Scan


def test_source_and_project_need_neither_lake_nor_database(tmp_path):
    subprocess.run([sys.executable, "-c", """
import sys
from spire import SpireIR, UInt
from spire.backends.lean import export_project
ir = SpireIR("Increment")
x = ir.input(UInt(4), "x")
y = ir.output(UInt(4), "y")
y <<= x + 1
out = export_project(ir, sys.argv[1])
assert (out / "Circuit.lean").read_text() == ir.to_lean()
assert "spire.design_db" not in sys.modules
""", str(tmp_path)], check=True, env={**os.environ, "PATH": ""})
    assert {p.name for p in tmp_path.iterdir()} == {
        "Interface.lean", "Circuit.lean", "Structured.lean", "SpireSemantics.lean",
        "lean-toolchain", "lakefile.lean",
    }


def test_source_options_and_legacy_api():
    from spire.design_db.lean import bridge

    ir = SpireIR("Wrapper")
    x = ir.input(UInt(4), "x")
    y = ir.output(UInt(4), "y")
    y <<= x
    options = LeanExportOptions(namespace="Alternate")
    assert bridge.LeanExportOptions is LeanExportOptions
    assert bridge.ir_to_lean(ir, options=options) == ir.to_lean(options=options)
    assert "namespace Alternate" in ir.to_lean(options=options)
    assert "namespace Circuit" in ir.to_lean()


@pytest.mark.parametrize("source", ["register", "instance output"])
def test_structured_slice_reports_unavailable_source(source):
    ir = SpireIR("Select")
    x = ir.input(UInt(4), "x")
    y = ir.output(UInt(4), "y")
    if source == "register":
        unused = ir.reg(UInt(4), "saved", reset=False)
        unused <<= x
    else:
        child = SpireIR("Child")
        out = child.output(UInt(4), "saved")
        out <<= child.input(UInt(4), "data")
        stage = Component.from_ir(child)
        stage.io.data <<= x
        unused = stage.io.saved
    y <<= IRComposite([x, unused])[0]
    with pytest.raises(ValueError, match=rf"{source} 'saved'.*flat=True"):
        ir.to_lean()
    assert "def eval" in ir.to_lean(options=LeanExportOptions(flat=True))


@pytest.mark.lean
def test_parent_fold_feeds_earlier_child_fold(tmp_path):
    child = SpireIR("Child")
    x = child.input(UInt(4), "x")
    y = child.output(UInt(4), "y")
    inner = Fold(lambda h, k: h, IRComposite([x]), [0])
    y <<= inner[0]

    parent = SpireIR("Parent")
    stage = Component.from_ir(child)
    outer = Fold(lambda h, k: h, IRComposite([parent.input(UInt(4), "x")]), [0])
    stage.io.x <<= outer[0]
    result = parent.output(UInt(4), "y")
    result <<= stage.io.y

    project = export_project(parent, tmp_path)
    source = (project / "Circuit.lean").read_text()
    assert source.index(f"def fold{outer.uid} ") < source.index(f"def init{inner.uid} ")
    subprocess.run(["lake", "build"], cwd=project, check=True)


@pytest.mark.lean
def test_standalone_scan_project(tmp_path):
    from spire.structured import apply_at, cons, head, tail

    ir = SpireIR("Flip")
    x = ir.input(UInt(4), "x")
    y = ir.output(UInt(4), "y")
    bits = IRComposite([x[i] for i in range(4)])

    def step(acc, k):
        return apply_at(acc, k, lambda r: cons(~head(r), tail(r)))

    y <<= Scan(step, bits, [0, 2])[2]
    assert "scanl" in ir.to_lean()
    assert "import Structured" not in ir.to_lean(options=LeanExportOptions(flat=True))
    project = export_project(ir, tmp_path)
    subprocess.run(["lake", "build"], cwd=project, check=True)
    (project / "Example.lean").write_text(
        "import Circuit\nexample : (Circuit.eval { x := 3 }).y = 6 := by decide\n")
    subprocess.run(["lake", "env", "lean", "Example.lean"], cwd=project, check=True)
