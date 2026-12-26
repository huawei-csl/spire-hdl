"""Formal check of `SpireIR.to_mlir()` against Spire's Verilog.

    gate:  to_mlir()                      -> firtool -> Verilog -> yosys
    gold:  to_verilog() -> circt-verilog  -> firtool -> Verilog -> yosys

Designs with memories take a shorter gold path, `to_verilog() -> yosys`: circt-verilog 1.166.1 does not import a RAM
with initial contents, and turns others into array registers that cannot be exported to Verilog that Yosys reads.

Two proofs are available. `check_equivalent(steps=n)` unrolls n clock cycles from equal start states, with all inputs,
including reset, free in every cycle; an X in the gold design matches anything. An out-of-range read is not always X:
Yosys may return some word instead (word 0 for depth 1), so a ROM that does not fill its address range can fail there.
`check_equivalent(induction=True)` pairs the registers by name and proves that designs in equal states stay equal. The
unrolled check then covers the start: it compares outputs, so a wrong start value must reach one within `steps` cycles.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from spire._eda_tools import yosys_argv
from spire.ir import SpireIR

needs_circt = pytest.mark.skipif(not (shutil.which("firtool") and shutil.which("circt-verilog")),
                                 reason="needs firtool and circt-verilog (CIRCT release binaries) on PATH")

# Yosys reads neither automatic variables nor all packed-array expressions.
_FIRTOOL = ["firtool", "--format=mlir", "--disable-all-randomization", "--strip-debug-info",
            "--lowering-options=disallowLocalVariables,disallowPackedArrays"]


def _run(argv, cwd: Path) -> None:
    res = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, f"{Path(argv[0]).name} failed:\n{(res.stdout + res.stderr)[-4000:]}"


def check_equivalent(ir: SpireIR, tmp_path: Path, **options) -> None:
    ir.name = "gate"
    mlir = ir.to_mlir()   # before to_verilog(), which adds wires to the design
    ir.name = "gold"
    check_mlir_against_verilog(mlir, ir.to_verilog(), tmp_path, **options)


def check_mlir_against_verilog(gate_mlir: str, gold_verilog: str, tmp_path: Path, *, steps: int = 1,
                               induction: bool = False, memories: bool = False) -> None:
    (tmp_path / "gate.mlir").write_text(gate_mlir)
    (tmp_path / "gold.v").write_text(gold_verilog)
    _run([*_FIRTOOL, "gate.mlir", "-o", "gate.sv"], tmp_path)
    if not memories:
        _run(["circt-verilog", "gold.v", "-o", "gold.mlir"], tmp_path)
        _run([*_FIRTOOL, "gold.mlir", "-o", "gold.sv"], tmp_path)
    # Child modules can have identical names on the two sides. Resolve each hierarchy in isolation.
    read = ["read_verilog -sv gate.sv", "hierarchy -check -top gate", "proc", "flatten", "design -stash mlir",
            f"read_verilog -sv gold.{'v' if memories else 'sv'}", "hierarchy -check -top gold", "proc", "flatten",
            "design -copy-from mlir gate", "memory -nomap", "memory_map", "async2sync", "opt_clean"]
    prove = ["miter -equiv -ignore_gold_x -make_assert -flatten gold gate miter", "hierarchy -top miter", "opt",
             f"sat -verify -prove-asserts -enable_undef -set-def-inputs -seq {steps} -set-init-zero miter"]
    if induction:
        # CIRCT temporaries, including those under flattened instance paths, can differ between designs.
        induct = ["rename -hide w:casez_tmp* w:_GEN* w:*.casez_tmp* w:*._GEN*",
                  "equiv_make gold gate equiv", "hierarchy -top equiv",
                  "opt -fast", "equiv_simple", f"equiv_induct -seq {steps}", "equiv_status -assert"]
        _run(yosys_argv(read + induct), tmp_path)
    _run(yosys_argv(read + prove), tmp_path)
