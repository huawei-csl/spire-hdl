"""Design DB proof statements, Lake execution and theorem checks."""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Preserve imports used by existing designs and proof scripts.
from spire.backends.lean import (InterfaceMismatch, LeanExportOptions, collect_signed_arith_shapes, has_no_reset,
                                 interface_to_lean, ir_ports, ir_to_lean, ir_to_lean_file, is_sequential,
                                 registers, validate_supported as _reject_custom_verilog, write_lean_project)
from spire.backends.lean.emitter import SEMANTICS_MODULE, STRUCTURED_MODULE, Port, lean_ident, lean_type_comment
from spire.backends.lean.project import LEAN_TOOLCHAIN, SEMANTICS_FILE, STRUCTURED_LEAN

# (width, signed) per port name
Interface = Dict[str, Tuple[int, bool]]


def data_ports(ports: Sequence[Port], clock: Optional[Dict[str, Optional[str]]]) -> List[Port]:
    """Drop the clock/reset entries of a design_db `spec.json` port list (`spec["clock"]`)."""
    names = {n for n in (clock or {}).values() if n}
    return [p for p in ports if p['name'] not in names]


RESERVED_MODULES = {SEMANTICS_MODULE, STRUCTURED_MODULE, 'Interface', 'Spec', 'GoldenCircuit', 'GoldenCircuitProof'}
FINAL_THEOREM = 'implements'


def default_spec_lean(*, sequential: bool = False, interface_module: str = 'Interface',
                      golden_module: str = 'GoldenCircuit') -> str:
    """The canonical target of every Lean slot: behave like the golden — on every input (combinational) or
    on every input sequence (sequential, trace equivalence). Never changes."""
    body = (f"def Correct {{σ : Type}} (m : SpireSemantics.Machine Inputs Outputs σ) : Prop :=\n"
            f"  ∀ tr : List Inputs, m.trace tr = {golden_module}.machine.trace tr" if sequential else
            f"def Correct (eval : Inputs → Outputs) : Prop := ∀ i, eval i = {golden_module}.eval i")
    return f"""-- GENERATED at freeze; the slot's canonical spec. Never edited: every stored proof targets it.
import {interface_module}
import {golden_module}
open {interface_module}
namespace Spec
{body}
end Spec
"""


def final_statement(circuit_module: str, *, sequential: bool, spec_module: str = 'Spec') -> str:
    """What a design proof must prove."""
    return f"{spec_module}.Correct {circuit_module}.{'machine' if sequential else 'eval'}"


def quantify_no_reset(statement: str, circuit_module: str) -> str:
    """The statement for a design with registers without reset: it must hold for every start value `u` of those
    registers, so `<C>.machine` becomes `(<C>.machineFrom u)` under `∀ u : <C>.Unreset`."""
    pattern = rf'\b{re.escape(circuit_module)}\.machine\b'
    if not re.search(pattern, statement):
        raise ValueError(f'statement {statement!r} does not name {circuit_module}.machine')
    return (f'∀ u : {circuit_module}.Unreset, '
            + re.sub(pattern, lambda _: f'({circuit_module}.machineFrom u)', statement))


def layer_statement(name: str, *, sequential: bool, spec_module: str = 'Spec', interface_module: str = 'Interface') -> str:
    """What a spec layer proof must prove."""
    if sequential:
        return (f"∀ {{σ : Type}} (m : SpireSemantics.Machine {interface_module}.Inputs {interface_module}.Outputs σ), "
                f"{name}.Correct m ↔ {spec_module}.Correct m")
    return f"∀ e, {name}.Correct e ↔ {spec_module}.Correct e"


def design_modules(hash10: str) -> Tuple[str, str]:
    """(circuit module, proof module) of a design, from its structural-hash prefix."""
    return f'D{hash10}_Circuit', f'D{hash10}_Proof'


def lean_imports(text: str) -> List[str]:
    return [m.group(1) for m in re.finditer(r'^import\s+(\S+)', text, re.M)]


class LakeNotFoundError(RuntimeError):
    """`lake` is not on PATH, so generated proofs cannot be checked."""


class LeanBuildError(RuntimeError):
    """`lake build` (or a check file) reported errors."""


class ProofCheckError(RuntimeError):
    """A proof compiled but does not establish the spec, or relies on disallowed axioms."""


def find_lake() -> str:
    lake = shutil.which('lake')
    if lake is None:
        raise LakeNotFoundError(
            '`lake` (the Lean 4 build tool) is not on PATH, so the generated proofs cannot be '
            'checked. Install elan (https://github.com/leanprover/elan) and make sure '
            '~/.elan/bin (or $ELAN_HOME/bin) is on PATH.')
    return lake


def _run_lake(lean_dir: Path, *args: str, sandbox: bool, timeout: float):
    if sandbox:
        from spire.design_db.lean.proof_check import sandboxed_lake
        return sandboxed_lake(lean_dir, *args, timeout=timeout)
    return subprocess.run([find_lake(), *args], cwd=lean_dir, capture_output=True, text=True, timeout=timeout)


def lake_build(lean_dir: Path, *targets: str, timeout: float = 900, sandbox: bool = False) -> str:
    """Run `lake build [targets]` in lean_dir. Raises LakeNotFoundError / LeanBuildError; returns the log."""
    proc = _run_lake(lean_dir, 'build', *targets, sandbox=sandbox, timeout=timeout)
    log = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise LeanBuildError(f'lake build failed in {lean_dir} (exit {proc.returncode}):\n{log}')
    return log


# --------------------------------------------------------------------------------------
# Proof checker: the proof file is the only editable one, so after `lake build` we verify
# that its final theorem still has the spec's type and uses only allowed axioms.
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TheoremCheck:
    module: str          # proof module to import, e.g. BalancedMmacProof
    theorem: str         # fully qualified, e.g. BalancedMmacProof.implements_mmac
    expected_type: str   # e.g. MmacSpec.Correct BalancedMmacCircuit.eval


BASE_AXIOMS = {'propext', 'Classical.choice', 'Quot.sound'}
# Statement head of the per-declaration axiom `bv_decide` introduces when it trusts the native LRAT
# checker. Axioms are admitted by their *type*, never by their name: names are author-controlled
# (a forged `axiom x._native.bv_decide.ax_1_1 : False` must be rejected).
BV_DECIDE_CERT_HEAD = 'Std.Tactic.BVDecide.Reflect.verifyBVExpr'

_AX_LINE = re.compile(r'AXIOM (?P<thm>\S+) (?P<name>\S+) \| module=(?P<module>\S+) \| type=(?P<type>.*)$')

# One report per theorem; every line is tagged with the theorem so no block splitting is needed.
_AXIOM_REPORT = (
    "open Lean Meta in\n"
    "run_meta do\n"
    "  let env ← getEnv\n"
    "  let axs ← collectAxioms ``{thm}\n"
    "  for ax in axs do\n"
    "    let modName := match env.getModuleIdxFor? ax with\n"
    "      | some i => toString env.header.moduleNames[i.toNat]!\n"
    "      | none => \"<current file>\"\n"
    "    let ty := (env.find? ax).get!.type\n"
    "    logInfo m!\"AXIOM {thm} {{ax}} | module={{modName}} | type={{ty}}\"\n")


def _allowed_axiom(name: str, module: str, typ: str, check: TheoremCheck) -> bool:
    """Lean's three base axioms, plus bv_decide certificates identified by their statement — wherever
    they occur, including in the final theorem (whole-design SAT is legitimate; the lake budget bounds it)."""
    return name in BASE_AXIOMS or typ.startswith(BV_DECIDE_CERT_HEAD)


def check_theorems(lean_dir: Path, checks: Sequence[TheoremCheck], *, timeout: float = 300,
                   sandbox: bool = False) -> Dict[str, List[str]]:
    """Type-check each theorem against its expected statement and audit its axioms.

    Returns {theorem: [axioms]}. Raises ProofCheckError if a theorem does not have the expected type
    (e.g. the statement was weakened) or depends on sorry / a disallowed axiom. Axioms are judged by
    their *statement* (with their origin module reported), never by their name.
    """
    L = ['-- GENERATED scratch file; deleted after the check.', 'import Lean']
    L += [f'import {c.module}' for c in checks]
    for c in checks:
        L.append(f'example : {c.expected_type} := {c.theorem}')
        L.append(_AXIOM_REPORT.format(thm=c.theorem))
    scratch = Path(lean_dir) / '_CheckProofs.lean'
    scratch.write_text('\n'.join(L) + '\n')
    try:
        proc = _run_lake(lean_dir, 'env', 'lean', scratch.name, sandbox=sandbox, timeout=timeout)
    finally:
        scratch.unlink(missing_ok=True)
    log = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise ProofCheckError('a proof does not establish its spec statement:\n' + log)
    found: Dict[str, List[Tuple[str, str, str]]] = {c.theorem: [] for c in checks}
    for line in log.splitlines():
        m = _AX_LINE.search(line)
        if m and m.group('thm') in found:
            found[m.group('thm')].append((m.group('name'), m.group('module'), m.group('type').strip()))
    axioms: Dict[str, List[str]] = {}
    for c in checks:
        rep = found[c.theorem]
        if not rep and 'AXIOM' not in log:
            raise ProofCheckError(f'no axiom report for {c.theorem}:\n{log}')
        axioms[c.theorem] = [n for n, _, _ in rep]
        bad = [f'{n} : {t[:50]} (declared in {mod})' for n, mod, t in rep if not _allowed_axiom(n, mod, t, c)]
        if bad:
            raise ProofCheckError(f'{c.theorem} depends on disallowed axioms {bad} '
                                  '(sorry, custom axiom, or SAT on the whole design)')
    return axioms
