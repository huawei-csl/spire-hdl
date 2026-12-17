"""Lean tier: a slot's canonical spec is equivalence to its golden; designs and spec layers are
admitted with kernel-checked proofs. The package never writes a proof.

Freeze (`set-verification --lean`): generate Interface / GoldenCircuit / Spec from the golden model
captured at registration, compile once, write verification.json. No author, no proof.

Contract freeze (`set-verification --lean --from FOLDER`): the spec is not equivalence but a task plus a
constraint, written by a human in the folder's `Spec.lean`. The folder's starting point becomes the golden, and
the folder's `GoldenCircuitProof.lean` must prove `GoldenCircuitProof.implements` against the golden as
translated here. The slot keeps it for later proofs and explicit checks of the golden. The folder also fixes the
statement's shape, e.g. `Spec.Correct <WORST_CYCLES> <Circuit>.machine`: `<Circuit>` is the candidate's circuit
module, `<NAME>` a whole-number constant its design.py declares (the bound it claims and is charged for).
After a passing proof the gate also runs the slot's testbench (`tb.sv`, copied from the folder): its frozen
defaults give the cycles the cost uses, and the folder's checks (e.g. C2's adversary within `<WORST_CYCLES>`) must
hold; a proven design that fails it is rejected as TestbenchDisagrees.
A folder may say that its starting point does not meet the contract (`starting_point_admitted: false`): the freeze
then builds the spec and the starting point's lemma file, checks no final theorem, records the starting point as not
admitted, and the slot starts without a design.

Spec layer (`add-spec NAME Spec.lean SpecProof.lean`): a nicer formulation `NAME.Correct`, admitted with
`NAME.equiv : ∀ e, NAME.Correct e ↔ Spec.Correct e`. Append-only; earlier proofs stay valid because
`Spec.Correct` never changes.

Gate (`insert --proof`): the candidate becomes `D<hash>_Circuit.lean`; the submitted `D<hash>_Proof.lean`
must prove `implements : Spec.Correct D<hash>_Circuit.eval` (`.machine` for sequential slots: trace equivalence). It may import any layer and any admitted
design (delta proofs).

New Lean slots default to checking golden and submitted proofs against an independent reference export.
Older slots retain their original toolchain and in-process theorem check.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from spire.design_db.lean.proof_check import BuildSandbox, LeanBuild
from spire.design_db.store import DesignDB, DesignDBError, now_ts
from spire.design_db.verify import (VERIFICATION_SCHEMA, ProofFailed, ProofRejected, SpecRejected, TestbenchDisagrees,
                                    VerificationFailed, is_contract, read_verification)

DEFAULT_LAKE_BUDGET_S = 600.0
FROZEN = ("SpireSemantics.lean", "Structured.lean", "Interface.lean", "GoldenCircuit.lean", "Spec.lean")
GOLDEN_PROOF = "GoldenCircuitProof"                    # contract slots: the starting point's proof, in lean/
COMPILED = "build"                                     # in lean/: the frozen files as compiled at freeze
CONTRACT_FILES = ("description.md", "tb.sv", "vectors.dat")   # contract slots: copied from the folder to the slot
_NAME = re.compile(r"^[A-Z][A-Za-z0-9_]*$")
_STATEMENT = re.compile(r"Spec\.Correct(?: (?:<Circuit>\.[A-Za-z_][A-Za-z0-9_]*|<[A-Z][A-Z0-9_]*>))+")
_PLACEHOLDER = re.compile(r"<Circuit>|<([A-Z][A-Z0-9_]*)>")
# Where a message of a lake or Lean log starts: `error: …` (lake), `F.lean:3:4: error: …` (lean), a progress line
_LOG_MESSAGE = re.compile(r"(?:(?P<lake>error|warning|info|trace): |\S+\.lean:\d+:\d+: (?P<lean>error|warning|info)\b"
                          r"|[✖⚠✔ℹ] \[\d+/\d+\]|Some required targets)")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _text(src: Any) -> str:
    return str(src) if "\n" in str(src) else Path(src).read_text()


def _sequential(spec: Dict[str, Any]) -> bool:
    return spec.get("class") == "sequential"


def _slot(d: DesignDB, spec_key: str) -> tuple:
    spec = d.read_json(d.slot_dir(spec_key) / "spec.json", None)
    if spec is None:
        raise DesignDBError(f"unknown slot {spec_key[:12]}… — register it first")
    return d.slot_dir(spec_key), spec


def _publish(dst: Path, files: Dict[str, str | bytes]) -> None:
    """Write files read-only; a directory is replaced atomically."""
    dst.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (dst / name).parent.mkdir(parents=True, exist_ok=True)
        (dst / name).write_bytes(content) if isinstance(content, bytes) else (dst / name).write_text(content)
        (dst / name).chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def _project(workdir: Path, files: Dict[str, str], compiled: Optional[Path] = None,
             toolchain: Optional[str] = None) -> Path:
    """Write a Lake project. `compiled`: a slot's `lean/build`, the frozen files as compiled at freeze. A new project
    starts with a copy of it, and Lake compiles no module again whose source and imports are the frozen ones.
    `toolchain`: the Lean version, default the package's; a slot passes the one it was frozen on."""
    from spire.design_db.lean.bridge import write_lean_project
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    write_lean_project(workdir, [n[:-5] for n in files if n.endswith(".lean")], toolchain=toolchain)
    for name, text in files.items():
        (workdir / name).write_text(text)
    build = workdir / ".lake" / "build"
    if compiled is not None and compiled.is_dir() and not build.exists():
        shutil.copytree(compiled, build, copy_function=shutil.copyfile)   # the contents, not the read-only mode
    return workdir


def _compiled(work: Path) -> Dict[str, bytes]:
    """What Lake built in a project (`.lake/build`: per module the .olean, .ilean, .c and trace files), by path."""
    build = work / ".lake" / "build"
    return {str(p.relative_to(build)): p.read_bytes() for p in sorted(build.rglob("*")) if p.is_file()}


def lean_errors(text: str, limit: int = 6000, each: int = 1500) -> str:
    """The error messages of a lake or Lean log, first ones first, without the warnings and the build's progress
    lines, which (e.g. from a copied proof) would otherwise push the first errors out of a shortened message. Keeps
    the text before the log's first message (the caller's header); each message is cut at `each` characters, the
    whole at `limit`, saying how many are left out. The log's last 2 000 characters if it has no error message."""
    head, errors, cur, started = [], [], None, False
    for line in text.splitlines():
        m = _LOG_MESSAGE.match(line)
        if m:
            started = True
            cur = [] if "error" in (m.group("lake"), m.group("lean")) else None
            if cur is not None:
                errors.append(cur)
        if cur is not None:
            cur.append(line)
        elif not started:
            head.append(line)
    if not errors:
        return text[-2000:]
    out, size = head[:], 0
    for i, msg in enumerate(errors):
        msg = "\n".join(msg).rstrip()
        msg = msg if len(msg) <= each else msg[:each] + " …"
        if i and size + len(msg) > limit:
            out.append(f"… {len(errors) - i} more error messages left out")
            break
        out.append(msg); size += len(msg) + 1
    return "\n".join(out)


def _build(workdir: Path, target: str | Sequence[str], budget_s: float, err, what: str, *, sandbox=False) -> str:
    from spire.design_db.lean.bridge import LeanBuildError, lake_build
    try:
        return lake_build(workdir, *([target] if isinstance(target, str) else target), timeout=budget_s, sandbox=sandbox)
    except LeanBuildError as exc:
        raise err(f"{what}:\n{lean_errors(str(exc))}") from None
    except subprocess.TimeoutExpired:
        raise err(f"{what}: lake build exceeded {budget_s:g} s") from None


def _check(workdir: Path, module: str, theorem: str, expected: str, err, *, sandbox=False) -> Dict[str, Any]:
    from spire.design_db.lean.bridge import ProofCheckError, TheoremCheck, check_theorems
    try:
        return check_theorems(workdir, [TheoremCheck(module=module, theorem=theorem, expected_type=expected)],
                              sandbox=sandbox)
    except ProofCheckError as exc:
        raise err(lean_errors(str(exc))) from None


def _validate_proof_check(value: str) -> str:
    if value not in ("strict", "basic"):
        raise DesignDBError(f"lean.proof_check must be strict or basic, got {value!r}")
    return value


def proof_check(verification: Dict[str, Any]) -> str:
    """Read both the current policy and records from before proof_check was introduced."""
    if "proof_check" in verification:
        policy = _validate_proof_check(verification["proof_check"])
        version = re.search(r"v(\d+)\.(\d+)", verification.get("toolchain") or "")
        if policy == "strict" and version and tuple(map(int, version.groups())) < (4, 35):
            raise DesignDBError("strict checking requires Lean 4.35 or newer, use basic for this older slot")
        return policy
    legacy = verification.get("judge", "none")
    if legacy not in ("export+kernel", "none"):
        raise DesignDBError(f"unknown legacy proof check: {legacy!r}")
    return "strict" if legacy == "export+kernel" else "basic"


# --- contract statements -------------------------------------------------------------------------

def check_statement_shape(shape: str) -> str:
    """A contract slot's statement shape: `Spec.Correct` applied to `<Circuit>.<name>` (a definition of the candidate's
    generated circuit module, at least one) and `<NAME>` (a whole-number constant declared in the candidate's
    design.py)."""
    if not _STATEMENT.fullmatch(shape) or "<Circuit>." not in shape:
        raise DesignDBError(f"statement shape {shape!r}: expected `Spec.Correct` followed by `<Circuit>.<name>` and "
                            "`<NAME>` arguments, e.g. 'Spec.Correct <WORST_CYCLES> <Circuit>.machine'")
    return shape


def shape_constants(shape: str) -> List[str]:
    """The `<NAME>` constants a statement shape names, in order, each once."""
    return list(dict.fromkeys(m.group(1) for m in _PLACEHOLDER.finditer(shape) if m.group(1)))


def fill_statement(shape: str, circuit_mod: str, constants: Dict[str, int]) -> str:
    """The statement one candidate must prove: `<Circuit>` → its circuit module, `<NAME>` → its declared value."""
    missing = [n for n in shape_constants(shape) if n not in constants]
    if missing:
        raise VerificationFailed(f"design.py must declare {', '.join(f'{n} = <whole number ≥ 0>' for n in missing)}: "
                                 f"the slot's statement {shape!r} names it")
    return _PLACEHOLDER.sub(lambda m: circuit_mod if m.group(1) is None else str(constants[m.group(1)]), shape)


def _shape_values(shape: str, statement: str) -> Dict[str, int]:
    """The constants that a concrete statement about `GoldenCircuit` fills into `shape`; DesignDBError if it does not
    have that shape."""
    pattern, pos, seen = [], 0, set()
    for m in _PLACEHOLDER.finditer(shape):
        pattern.append(re.escape(shape[pos:m.start()]))
        name = m.group(1)
        pattern.append("GoldenCircuit" if name is None else f"(?P={name})" if name in seen else f"(?P<{name}>[0-9]+)")
        seen.add(name); pos = m.end()
    pattern.append(re.escape(shape[pos:]))
    match = re.fullmatch("".join(pattern), statement)
    if match is None:
        raise DesignDBError(f"the starting point's statement {statement!r} does not have the slot's shape {shape!r}")
    return {n: int(match.group(n)) for n in shape_constants(shape)}


# --- registration capture + freeze -------------------------------------------------------------

def golden_lean_capture(netlist, ports, clock: Optional[Dict[str, Any]] = None, *,
                        state_addressing: bool = False) -> Optional[Dict[str, Any]]:
    """Called by register_slot: the golden's Lean circuit model, or None when the translator does not
    cover it (the slot then cannot be Lean-gated). Clock/reset ports are not part of the model.
    `state_addressing` adds `stateBits` / `flipBit` (a contract freeze whose folder asks for them)."""
    from spire.design_db.lean.bridge import (InterfaceMismatch, LeanExportOptions, collect_signed_arith_shapes, data_ports,
                                             has_no_reset, is_sequential, netlist_to_lean)
    if has_no_reset(netlist):              # a golden defines the reset state: every register of it must reset
        return None
    try:
        circuit = netlist_to_lean(netlist, options=LeanExportOptions(namespace="GoldenCircuit", source_name="golden",
                                                                     ports=data_ports(ports, clock),
                                                                     state_addressing=state_addressing))
    except (NotImplementedError, InterfaceMismatch, ValueError):
        return None
    return {"circuit": circuit, "sequential": is_sequential(netlist),
            "shapes": [list(s) for s in sorted(collect_signed_arith_shapes(netlist))]}


def _sat_proof_text(circuit_mod: str, proof_mod: str, statement: str, *, solver_s: int) -> str:
    """The fixed whole-design `bv_decide` proof for `lean-sat` slots — SAT-as-CEC, no engineering.
    The gate generates this itself; agents supply no proof. Solver-timeout and heartbeat lifts are
    baked in (the tactic defaults are 10 s / 200k, far below any gate budget)."""
    from spire.design_db.lean.bridge import FINAL_THEOREM
    return (f"import {circuit_mod}\nimport GoldenCircuit\nimport Spec\nimport Std.Tactic\n"
            f"set_option maxHeartbeats 0\nset_option maxRecDepth 100000\nopen SpireSemantics Interface\nnamespace {proof_mod}\n"
            f"theorem {FINAL_THEOREM} : {statement} := by\n  intro i\n"
            f"  apply Outputs.ext <;> (simp only [{circuit_mod}.eval, GoldenCircuit.eval]; "
            f"spire_unfold; bv_decide (config := {{ timeout := {solver_s} }}))\n"
            f"end {proof_mod}\n")


def freeze_lean_verification(spec_key: str, *, author: Optional[str] = None,
                             lake_budget_s: float = DEFAULT_LAKE_BUDGET_S, dry_run: bool = False,
                             keep_dir: Optional[Path] = None, auto: bool = False,
                             settings: Optional[Dict[str, Any]] = None, proof_check: Optional[str] = None,
                             db: Optional[str | Path] = None) -> Dict[str, Any]:
    """Freeze the Lean oracle: Spec = equivalence to the golden. Compiles the four frozen files once;
    writes nothing on failure or with `dry_run`; `keep_dir` keeps the project. `auto` freezes a
    `lean-sat` slot: the gate proves each candidate with a fixed whole-design `bv_decide` template
    (SAT-as-CEC), so no proof is authored or accepted — combinational slots only. `settings`: the slot's cost
    settings. Submitted proofs use strict checking by default."""
    from spire.design_db.lean.bridge import (LEAN_TOOLCHAIN, SEMANTICS_FILE, STRUCTURED_LEAN, data_ports, default_spec_lean,
                                             interface_to_lean)
    d = DesignDB.open(db)
    slot, spec = _slot(d, spec_key)
    if auto and _sequential(spec):
        raise DesignDBError("lean-sat (whole-design bv_decide) applies to combinational slots only")
    if auto and proof_check is not None:
        raise DesignDBError("proof_check only applies to submitted Lean proofs")
    policy = {} if auto else {"proof_check": _validate_proof_check("strict" if proof_check is None else proof_check)}
    golden = d.read_json(slot / "golden_lean.json", None)
    if golden is None:
        raise DesignDBError("the golden was not translatable to Lean at registration — this slot cannot be Lean-gated")
    from spire.design_db.verify_sim import golden_settings_entries
    entries = golden_settings_entries(d, spec_key, settings)
    files = {"SpireSemantics.lean": SEMANTICS_FILE.read_text(), "Structured.lean": STRUCTURED_LEAN.read_text(),
             "Interface.lean": interface_to_lean(data_ports(spec["ports"], spec.get("clock"))),
             "GoldenCircuit.lean": golden["circuit"], "Spec.lean": default_spec_lean(sequential=_sequential(spec))}
    with tempfile.TemporaryDirectory(prefix="spire_ddb_frz_") as td:
        work = _project(Path(keep_dir) if keep_dir is not None else Path(td) / "lean", files)
        _build(work, ("Spec", "Structured"), lake_budget_s, DesignDBError, "frozen Lean files do not compile")
        compiled = {} if dry_run else _compiled(work)
    verification = {"schema": VERIFICATION_SCHEMA, "method": "lean-sat" if auto else "lean", "spec": "golden",
                    **entries, **policy,
                    "lake_budget_s": float(lake_budget_s), "toolchain": LEAN_TOOLCHAIN,
                    "spec_sha": _sha(files["Spec.lean"]), "interface_sha": _sha(files["Interface.lean"]),
                    "semantics_sha": _sha(files["SpireSemantics.lean"]), "structured_sha": _sha(files["Structured.lean"]),
                    "author": author, "frozen": now_ts()}
    if dry_run:
        return {**verification, "dry_run": True}
    tmp, final = slot / "lean.tmp", slot / "lean"
    shutil.rmtree(tmp, ignore_errors=True)
    _publish(tmp, files)
    (tmp / "specs").mkdir()
    _publish(tmp / COMPILED, compiled)
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    d.write_json(slot / "verification.json", verification)
    return verification


def read_contract_folder(folder: str | Path) -> Dict[str, Any]:
    """The parts of a benchmark folder that a contract freeze reads, and nothing else:

    - `metadata.json`: `lean.dir` (the folder of the slot's Lean files), `lean.state_addressing` (optional, default
      false: add `stateBits` / `flipBit` to the circuits), `lean.statement` (optional, the shape of every
      candidate's statement, default `Spec.Correct <Circuit>.machine`, `.eval` if combinational) and
      `lean.starting_point_proof.theorem` (`"GoldenCircuitProof.implements : <statement>"`) and
      `lean.testbench_checks` (optional: extra testbench runs, `{"name", "args": ["-G<param>=<int>", …],
      "max_cycles": <int> | "<NAME>"}`, the longest run held to the limit; without max_cycles the run must pass) and
      `lean.objective` (optional: the slot's cost, one of select.CYCLE_OBJECTIVES; `warp`, `wacp` and `swacp` need
      `<WORST_CYCLES>` in the statement) and `lean.objective_constants` (with `swacp`: the constants of the system
      the design is a part of) and `lean.delay_limit` (optional: a design whose delay is above it is
      rejected) and `lean.keep_registers` (optional, default false: the slot's metrics count every register of a
      design as written, duplicated ones too, see `spire.helpers.KEEP_REGISTERS_PASSES`) and `lean.proof_check`
      (strict by default, or basic); `slot_params` (optional,
      top level: the slot's parameters, part of its key) and `rtlscout_metric` (optional, top level: area and delay
      are measured by an RTLScout cost, `verify_sim.slot_rtlscout_metric`) and `starting_point_admitted` (optional,
      top level, default true; false: the starting point does not meet the contract, `lean.starting_point_proof`
      names no theorem, and `GoldenCircuitProof.lean` holds lemmas about the starting point without `implements`);
    - `<lean.dir>/Spec.lean` (defines `Spec.Correct`) and `<lean.dir>/GoldenCircuitProof.lean`;
    - `context/starting_point.py`, whose `build()` is the golden;
    - `description.md`, `tb.sv`, `vectors.dat`, copied into the slot.

    The folder's own `GoldenCircuit.lean` and `Interface.lean` are not read: the freeze translates the golden
    itself, and the proof has to build against that translation."""
    from spire.design_db.lean.bridge import FINAL_THEOREM
    from spire.design_db.verify_sim import (folder_cost_settings, folder_slot_params, folder_starting_point_admitted,
                                            testbench_checks)
    folder = Path(folder).resolve()
    meta_path = folder / "metadata.json"
    if not meta_path.exists():
        raise DesignDBError(f"{folder}: no metadata.json — not a benchmark folder")
    meta = json.loads(meta_path.read_text())
    lean = meta.get("lean") or {}
    if not lean.get("dir"):
        raise DesignDBError(f"{meta_path}: lean.dir is missing (the folder of the slot's Lean files)")
    admitted = folder_starting_point_admitted(meta, meta_path)
    theorem = (lean.get("starting_point_proof") or {}).get("theorem", "")
    name, sep, statement = theorem.partition(" : ")
    if not admitted and theorem:
        raise DesignDBError(f"{meta_path}: starting_point_admitted is false, so lean.starting_point_proof.theorem must "
                            f"be absent, got {theorem!r} (a starting point that proves the statement is an admitted "
                            "one)")
    if admitted and (not sep or name.strip() != f"{GOLDEN_PROOF}.{FINAL_THEOREM}" or not statement.strip()):
        raise DesignDBError(f"{meta_path}: lean.starting_point_proof.theorem must read "
                            f"'{GOLDEN_PROOF}.{FINAL_THEOREM} : <statement>', got {theorem!r}")
    paths = {"Spec.lean": folder / lean["dir"] / "Spec.lean",
             f"{GOLDEN_PROOF}.lean": folder / lean["dir"] / f"{GOLDEN_PROOF}.lean",
             "starting_point.py": folder / "context" / "starting_point.py",
             **{n: folder / n for n in CONTRACT_FILES}}
    missing = [str(p.relative_to(folder)) for p in paths.values() if not p.exists()]
    if missing:
        raise DesignDBError(f"{folder}: missing {', '.join(missing)}")
    shape = lean.get("statement")
    return {"folder": folder, "statement": statement.strip() if admitted else None,
            "starting_point_admitted": admitted, "state_addressing": bool(lean.get("state_addressing")),
            "proof_check": _validate_proof_check(lean.get("proof_check", "strict")),
            "shape": check_statement_shape(shape) if shape is not None else None,
            "checks": testbench_checks(lean.get("testbench_checks") or [], meta_path),
            **folder_cost_settings(meta, "lean", meta_path),
            "slot_params": folder_slot_params(meta, meta_path),
            "paths": paths, "metadata_sha": _sha(meta_path.read_text())}


def contract_testbench(d: DesignDB, spec_key: str, design_v: Path, workdir: Path, *, declared: Dict[str, int],
                       err=TestbenchDisagrees,
                       what: str = "the proven design (proof and testbench disagree)") -> Optional[Dict[str, Any]]:
    """The gate's testbench stage, after a passing proof (and for the golden at seeding): None for every slot that
    is not a contract slot; else `run_testbench` against the slot's tb.sv and frozen checks. A failure here means the
    proof and the testbench disagree (TestbenchDisagrees). The workspace hand-out runs it before any proof, with
    `err` VerificationFailed."""
    from spire.design_db.verify_sim import run_testbench
    slot = d.slot_dir(spec_key)
    verification = read_verification(d, spec_key, {})
    if not is_contract(verification) or not (slot / "tb.sv").exists():
        return None
    return run_testbench(slot, design_v, workdir, checks=verification.get("testbench_checks") or [],
                         declared=declared, err=err, what=what)


def _handout_testbench(d: DesignDB, spec_key: str, design_v: Optional[Path], declared: Dict[str, int],
                       todo: str) -> str:
    """The workspace hand-out of a contract slot also runs the slot's testbench on the design: seconds, against the
    minutes of a proof attempt, and a design that fails it cannot be admitted. Returns the hand-out's message: the
    testbench's failure first, or `todo` with the testbench's numbers."""
    if design_v is None:
        return todo
    with tempfile.TemporaryDirectory(prefix="spire_ddb_tb_") as td:
        try:
            block = contract_testbench(d, spec_key, design_v, Path(td), declared=declared, err=VerificationFailed,
                                       what="the design")
        except VerificationFailed as exc:
            return f"{exc}\nFix the design before writing a proof ({todo})"
    if block is None:
        return todo
    checks = "".join(f"; check {n}: longest run {c['cycles_max']}"
                     + ("" if c["limit"] is None else f" (limit {c['limit']})") for n, c in block["checks"].items())
    return (f"{todo}\nThe testbench passes: mean {block['cycles_mean']} cycles per run, "
            f"longest {block['cycles_max']}{checks}")


def _verify_proof(work: Path, files: Dict[str, str], circuit_mod: str, proof_mod: str,
                  statement: str, policy: str, budget_s: float, toolchain: Optional[str],
                  sandbox: BuildSandbox) -> Dict[str, Any]:
    """Check the golden proof or a submitted proof. The challenge never includes the proof module."""
    from spire.design_db.lean.bridge import FINAL_THEOREM
    theorem = f"{proof_mod}.{FINAL_THEOREM}"
    if policy == "strict":
        from spire.design_db.lean.proof_check import CheckError, check_proof
        challenge = {n: files[n] for n in (*FROZEN, f"{circuit_mod}.lean")}
        try:
            return check_proof(solution=work, solution_module=proof_mod, theorem=theorem, statement=statement,
                               circuit_module=circuit_mod, challenge_files=challenge,
                               workdir=work / "_check", build_budget_s=budget_s, toolchain=toolchain,
                               sandbox=sandbox)
        except CheckError as exc:
            if exc.kind == "build":
                raise ProofFailed(f"proof does not check:\n{lean_errors(str(exc))}") from None
            if exc.kind == "reject":
                raise ProofRejected(str(exc)) from None
            raise DesignDBError(f"strict proof check unavailable: {exc}") from None
    return LeanBuild("basic_proof", proof_mod, budget_s, theorem, statement).run(work, sandbox=sandbox)


def freeze_lean_contract(folder: str | Path, *, author: Optional[str] = None,
                         lake_budget_s: float = DEFAULT_LAKE_BUDGET_S, dry_run: bool = False,
                         keep_dir: Optional[Path] = None, db: Optional[str | Path] = None) -> Dict[str, Any]:
    """Register and freeze a contract slot from a benchmark folder (see `read_contract_folder` for what is read).
    The starting point becomes the golden; the folder's `Spec.lean` is the spec; its `GoldenCircuitProof.lean`
    must prove the metadata's statement against the golden as translated here, with only allowed axioms, and the
    golden must keep the folder's delay limit if it has one. Everything is checked before anything is written: on
    failure, or with `dry_run`, the DB is unchanged. Returns the verification record plus `spec_key`; the caller seeds
    the golden (its evidence: the proof's axioms).

    With the folder's `starting_point_admitted: false` the starting point is not judged. `Spec.lean` and
    `GoldenCircuitProof.lean` (its lemmas, importable by later proofs) must still compile against the golden as
    translated here; no final theorem is checked and no `GoldenCircuitProof.json` is written, so the gate has no
    evidence for the golden and refuses it (`golden_evidence`). Its delay and its testbench runs are measured and
    recorded (`starting_point` in the record), not held to the limits. The caller does not seed it."""
    from spire.design_db.insert import _elaborate_python, check_delay_limit
    from spire.design_db.keys import golden_and_key
    from spire.design_db.select import CYCLE_OBJECTIVES, MEAN_CYCLE_OBJECTIVES
    from spire.design_db.lean.bridge import (FINAL_THEOREM, LEAN_TOOLCHAIN, SEMANTICS_FILE, STRUCTURED_LEAN, data_ports,
                                             interface_to_lean)
    from spire.design_db.store import register_slot
    src = read_contract_folder(folder)
    with tempfile.TemporaryDirectory(prefix="spire_ddb_ctr_") as td:
        _v, info = _elaborate_python(src["paths"]["starting_point.py"], Path(td))
    net = info["netlist"]
    golden_verilog, ports, key = golden_and_key(net, src["slot_params"])
    d = DesignDB.open(db)
    existing = read_verification(d, key)
    if existing is not None and existing.get("method", "cec") != "cec":
        raise DesignDBError(f"slot {key[:12]}… already has a frozen verification (immutable)")
    clk, rst = getattr(net, "clk", None), getattr(net, "rst", None)
    clock = {"clk": clk.name if clk is not None else None, "rst": rst.name if rst is not None else None}
    capture = golden_lean_capture(net, ports, clock, state_addressing=src["state_addressing"])
    if capture is None:
        raise DesignDBError("the starting point is not translatable to Lean — this slot cannot be Lean-gated")
    shape = src["shape"] or f"Spec.Correct <Circuit>.{'machine' if capture['sequential'] else 'eval'}"
    admitted = src["starting_point_admitted"]
    # the constants a design declares: the starting point's values (e.g. its WORST_CYCLES), or only their names
    declared = _shape_values(shape, src["statement"]) if admitted else dict.fromkeys(shape_constants(shape))
    unknown = [c["max_cycles"] for c in src["checks"]
               if isinstance(c.get("max_cycles"), str) and c["max_cycles"][1:-1] not in declared]
    if unknown:
        raise DesignDBError(f"lean.testbench_checks limits {unknown} are not constants of the statement {shape!r}")
    worst = src["objective"] in CYCLE_OBJECTIVES and src["objective"] not in MEAN_CYCLE_OBJECTIVES
    if worst and "WORST_CYCLES" not in declared:
        raise DesignDBError(f"lean.objective {src['objective']!r} needs the worst-case cycles a design proves: "
                            f"<WORST_CYCLES> in the statement, got {shape!r}")
    text = {n: p.read_text() for n, p in src["paths"].items()}
    files = {"SpireSemantics.lean": SEMANTICS_FILE.read_text(), "Structured.lean": STRUCTURED_LEAN.read_text(),
             "Interface.lean": interface_to_lean(data_ports(ports, clock)), "GoldenCircuit.lean": capture["circuit"],
             "Spec.lean": text["Spec.lean"], f"{GOLDEN_PROOF}.lean": text[f"{GOLDEN_PROOF}.lean"]}
    theorem = f"{GOLDEN_PROOF}.{FINAL_THEOREM}"
    with tempfile.TemporaryDirectory(prefix="spire_ddb_frz_") as td:
        golden_v = Path(td) / "golden.v"; golden_v.write_text(golden_verilog)
        delay = check_delay_limit(src, golden_v, Path(td), err=DesignDBError, what="the starting point",
                                  enforce=admitted)
        work = _project(Path(keep_dir) if keep_dir is not None else Path(td) / "lean", files)
        if admitted:
            try:
                verdict = _verify_proof(work, files, "GoldenCircuit", GOLDEN_PROOF, src["statement"],
                                        src["proof_check"], lake_budget_s, LEAN_TOOLCHAIN, sandbox=False)
            except VerificationFailed as exc:
                raise DesignDBError(f"starting point proof: {exc}") from None
            log, axioms = verdict["log"], verdict["axioms"]
        else:
            axioms = None
            log = _build(work, ("Spec", "Structured", GOLDEN_PROOF), lake_budget_s, DesignDBError,
                         "the spec or the starting point's lemma file does not compile")
        compiled = {} if dry_run else _compiled(work)
        from spire.design_db.verify_sim import observe_testbench, run_testbench, settings_entries
        if admitted:
            run_testbench(src["folder"], golden_v, Path(td), checks=src["checks"], declared=declared,
                          err=DesignDBError, what="the starting point", budget_s=None)
        else:
            observed = observe_testbench(src["folder"], golden_v, Path(td), checks=src["checks"])
    verification = {"schema": VERIFICATION_SCHEMA, "method": "lean", "spec": "contract",
                    "proof_check": src["proof_check"],
                    **({} if admitted else {"starting_point": {"admitted": False, "delay": delay,
                                                               "testbench": observed}}),
                    "lake_budget_s": float(lake_budget_s), "toolchain": LEAN_TOOLCHAIN,
                    "spec_sha": _sha(files["Spec.lean"]), "interface_sha": _sha(files["Interface.lean"]),
                    "semantics_sha": _sha(files["SpireSemantics.lean"]),
                    "structured_sha": _sha(files["Structured.lean"]),
                    "golden_proof_sha": _sha(files[f"{GOLDEN_PROOF}.lean"]),
                    "statement": shape, "state_addressing": src["state_addressing"],
                    "testbench_checks": src["checks"], **settings_entries(src),
                    **({"slot_params": src["slot_params"]} if src["slot_params"] else {}),
                    "source": {"folder": str(src["folder"]), "metadata_sha": src["metadata_sha"],
                               "files_sha": {n: _sha(text[n]) for n in CONTRACT_FILES}},
                    "author": author, "frozen": now_ts()}
    if dry_run:
        return {**verification, "spec_key": key, "dry_run": True, "log": log}
    register_slot(net, db=db, params=src["slot_params"])
    slot = d.slot_dir(key)
    d.write_json(slot / "golden_lean.json", capture)              # the golden as frozen (with stateBits if asked)
    record = {"theorem": theorem, "statement": src["statement"], "declared": declared,
              "axioms": axioms, "proof_check": src["proof_check"],
              "author": author, "admitted": verification["frozen"]}
    tmp, final = slot / "lean.tmp", slot / "lean"
    shutil.rmtree(tmp, ignore_errors=True)
    # the record of the starting point's proof is the gate's evidence for the golden: none when it is not admitted
    _publish(tmp, {**files, **({f"{GOLDEN_PROOF}.json": json.dumps(record, indent=2, sort_keys=True) + "\n"}
                               if admitted else {})})
    (tmp / "specs").mkdir()
    _publish(tmp / COMPILED, compiled)
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    for n in CONTRACT_FILES:
        (slot / n).unlink(missing_ok=True)
    _publish(slot, {n: text[n] for n in CONTRACT_FILES})
    if not (slot / "starting_point.py").exists():                 # seed_original stores it as the golden's source
        d.atomic_write_text(slot / "starting_point.py", text["starting_point.py"])
    d.write_json(slot / "verification.json", verification)
    return {**verification, "spec_key": key}


# --- context: everything a proof may import ------------------------------------------------------

def _frozen_files(lean: Path) -> Dict[str, str]:
    if not all((lean / n).exists() for n in FROZEN):
        raise DesignDBError("slot has no frozen Lean oracle — run set-verification --lean first")
    files = {n: (lean / n).read_text() for n in FROZEN}
    if (lean / f"{GOLDEN_PROOF}.lean").exists():                 # contract slots: the starting point's lemmas
        files[f"{GOLDEN_PROOF}.lean"] = (lean / f"{GOLDEN_PROOF}.lean").read_text()
    return files


def _context(d: DesignDB, spec_key: str) -> Dict[str, str]:
    """Frozen files + admitted spec layers + admitted designs' circuit/proof modules."""
    lean = d.slot_dir(spec_key) / "lean"
    files = _frozen_files(lean)
    for p in sorted((lean / "specs").glob("*.lean")):
        files[p.name] = p.read_text()
    for p in sorted((lean / "modules").glob("*.lean")):          # admitted library modules (add_lean_module)
        files[p.name] = p.read_text()
    for p in sorted((d.slot_dir(spec_key) / "designs").glob("*/lean/D*_*.lean")):
        files[p.name] = p.read_text()
    return files


def spec_layers(d: DesignDB, spec_key: str) -> List[str]:
    return sorted(p.stem for p in (d.slot_dir(spec_key) / "lean" / "specs").glob("*.json"))


def lean_modules(d: DesignDB, spec_key: str) -> List[str]:
    return sorted(p.stem for p in (d.slot_dir(spec_key) / "lean" / "modules").glob("*.json"))


# --- spec layers ---------------------------------------------------------------------------------

def add_spec(spec_key: str, name: str, spec_lean: Any, proof_lean: Any, *, author: Optional[str] = None,
             lake_budget_s: float = DEFAULT_LAKE_BUDGET_S, dry_run: bool = False, keep_dir: Optional[Path] = None,
             db: Optional[str | Path] = None) -> Dict[str, Any]:
    """Admit a spec layer `name`: `<name>.lean` defines `<name>.Correct`, `<name>Proof.lean` proves
    `<name>.equiv : ∀ e, <name>.Correct e ↔ Spec.Correct e`. Raises SpecRejected; append-only."""
    from spire.design_db.lean.bridge import RESERVED_MODULES, lean_imports
    d = DesignDB.open(db)
    slot, _spec = _slot(d, spec_key)
    ctx = _context(d, spec_key)
    if not _NAME.match(name) or name in RESERVED_MODULES or name.endswith("Proof") or re.match(r"^D[0-9a-f]{10}_", name):
        raise DesignDBError(f"invalid spec layer name {name!r} (capitalised identifier, not reserved)")
    if name in spec_layers(d, spec_key):
        raise DesignDBError(f"spec layer {name!r} already exists (layers are append-only)")
    from spire.design_db.lean.bridge import layer_statement
    files = {f"{name}.lean": _text(spec_lean), f"{name}Proof.lean": _text(proof_lean)}
    expected = layer_statement(name, sequential=_sequential(_spec))
    with tempfile.TemporaryDirectory(prefix="spire_ddb_spec_") as td:
        work = _project(Path(keep_dir) if keep_dir is not None else Path(td) / "lean", {**ctx, **files},
                        slot / "lean" / COMPILED, toolchain=read_verification(d, spec_key, {}).get("toolchain"))
        log = _build(work, f"{name}Proof", lake_budget_s, SpecRejected, f"spec layer {name}: equiv proof does not build")
        axioms = _check(work, f"{name}Proof", f"{name}.equiv", expected, SpecRejected)
    record = {"name": name, "author": author, "admitted": now_ts(), "statement": expected, "axioms": axioms,
              "depends_on": lean_imports(files[f"{name}Proof.lean"])}
    if dry_run:
        return {**record, "dry_run": True, "log": log}
    _publish(slot / "lean" / "specs", {**files, f"{name}.json": json.dumps(record, indent=2, sort_keys=True) + "\n"})
    return record


# --- gate ----------------------------------------------------------------------------------------

def _candidate_circuit(netlist, spec, circuit_mod, hash10, addressed) -> str:
    """Translate a submitted netlist, using the structured model captured before Verilog emission when available."""
    from spire.design_db.lean.bridge import (InterfaceMismatch, LeanExportOptions, data_ports, is_sequential,
                                             netlist_to_lean, rename_pre_translation)
    pre = getattr(netlist, "_structured_lean", None)   # translated before Verilog emission (insert._pre_translate)
    try:
        circuit = rename_pre_translation(pre, circuit_mod, hash10) if pre is not None else \
            netlist_to_lean(netlist, options=LeanExportOptions(namespace=circuit_mod, source_name=hash10,
                                                               ports=data_ports(spec["ports"], spec.get("clock")),
                                                               state_addressing=addressed))
    except (NotImplementedError, InterfaceMismatch, ValueError) as exc:
        raise VerificationFailed(f"design not translatable to Lean: {exc}") from None
    if is_sequential(netlist) != _sequential(spec):
        raise VerificationFailed("candidate and slot differ in being sequential (registers) vs combinational")
    return circuit


def run_lean_gate(spec_key: str, netlist, proof: Any, workdir: Path, *, hash10: str, budget_s: float,
                  auto: bool = False, sandbox: Optional[BuildSandbox] = None, constants: Optional[Dict[str, int]] = None,
                  db: Optional[str | Path] = None, design_v: Optional[Path] = None,
                  recheck_golden: bool = True) -> Dict[str, Any]:
    """Check the frozen golden or a freshly translated candidate against the slot's specification.
    Only the golden can enter without a netlist. Ordinary seeding reuses its freeze record.
    A candidate without a proof gets a workspace and a diagnostic naming the required theorem."""
    from spire.design_db.insert import _is_golden
    from spire.design_db.lean.bridge import (FINAL_THEOREM, design_modules, final_statement, has_no_reset,
                                             lean_imports, quantify_no_reset)
    d = DesignDB.open(db)
    slot_dir, spec = _slot(d, spec_key)
    verification = read_verification(d, spec_key, {})
    lean = slot_dir / "lean"
    if netlist is None:
        if design_v is None or not _is_golden(d, spec_key, design_v, netlist):
            raise VerificationFailed("Lean-gated slots accept spire-native designs only "
                                     "(.py defining build(), Component or Netlist)")
        evidence = golden_evidence(d, spec_key)
        if not is_contract(verification) or not recheck_golden:
            return evidence
        circuit_mod, proof_mod = "GoldenCircuit", GOLDEN_PROOF
        declared = evidence["declared"]
        statement = fill_statement(verification["statement"], circuit_mod, declared)
        if statement != evidence["statement"]:
            raise VerificationFailed("starting point statement differs from the frozen contract")
        project_files = _frozen_files(lean)
        if f"{proof_mod}.lean" not in project_files:
            raise DesignDBError(f"missing frozen {proof_mod}.lean")
        evidence["proof"] = f"slot lean/{proof_mod}.lean"
        compiled = None  # Rebuild the frozen sources without the objects saved at freeze.
    else:
        circuit_mod, proof_mod = design_modules(hash10)
        circuit = _candidate_circuit(netlist, spec, circuit_mod, hash10, bool(verification.get("state_addressing")))
        shape = verification.get("statement")
        statement = fill_statement(shape, circuit_mod, constants or {}) if shape else \
            final_statement(circuit_mod, sequential=_sequential(spec))
        if has_no_reset(netlist):
            statement = quantify_no_reset(statement, circuit_mod)
        declared = {n: constants[n] for n in shape_constants(shape)} if shape else None
        if auto:
            if proof is not None:
                raise VerificationFailed("lean-sat slots verify automatically (whole-design bv_decide); do not pass a proof")
            proof = _sat_proof_text(circuit_mod, proof_mod, statement, solver_s=max(10, int(budget_s) - 60))
        files = {f"{circuit_mod}.lean": circuit}
        if proof is not None:
            files[f"{proof_mod}.lean"] = _text(proof)
        project_files = {**_context(d, spec_key), **files}
        evidence = {"files": files, "depends_on": lean_imports(files[f"{proof_mod}.lean"]) if proof is not None else []}
        compiled = lean / COMPILED

    tc = verification.get("toolchain")
    work = _project(workdir, project_files, compiled, toolchain=tc)
    if netlist is not None and proof is None:
        _build(work, circuit_mod, budget_s, VerificationFailed, "design not translatable to Lean")
        todo = (f"no proof given; workspace written to {workdir} — write {proof_mod}.lean with "
                f"`theorem {FINAL_THEOREM} : {statement}` (layers: {spec_layers(d, spec_key) or 'none'})")
        raise VerificationFailed(_handout_testbench(d, spec_key, design_v, declared or {}, todo))

    policy = "basic" if auto else proof_check(verification)
    if sandbox is None:
        sandbox = policy == "strict"
    verdict = _verify_proof(work, project_files, circuit_mod, proof_mod, statement, policy, budget_s, tc, sandbox)
    return {**evidence, "axioms": verdict["axioms"], "log": verdict["log"], "statement": statement,
            "declared": declared, "proof_check": policy, "proof_sandbox": bool(sandbox)}


# --- library modules -----------------------------------------------------------------------------

def add_lean_module(spec_key: str, module_lean: Any, *, author: Optional[str] = None, sandbox: BuildSandbox = False,
               lake_budget_s: float = DEFAULT_LAKE_BUDGET_S, dry_run: bool = False, keep_dir: Optional[Path] = None,
               db: Optional[str | Path] = None) -> Dict[str, Any]:
    """Admit a library module `<Name>.lean` into the slot so any later proof may `import <Name>` — e.g. a
    skill's lemma library. It must build against the frozen context and states nothing about the slot
    itself: whatever it contributes is caught by the final theorem's axiom audit. Append-only; every
    workspace and every re-gate includes it."""
    from spire.design_db.lean.bridge import RESERVED_MODULES, lean_imports
    d = DesignDB.open(db)
    slot, _spec = _slot(d, spec_key)
    ctx = _context(d, spec_key)
    path = Path(module_lean); name = path.stem
    if not _NAME.match(name) or name in RESERVED_MODULES or name.endswith("Proof") or re.match(r"^D[0-9a-f]{10}_", name):
        raise DesignDBError(f"invalid module name {name!r} (capitalised identifier, not reserved)")
    if name in lean_modules(d, spec_key) or name in spec_layers(d, spec_key):
        raise DesignDBError(f"module {name!r} already exists (modules are append-only)")
    files = {f"{name}.lean": _text(path)}
    with tempfile.TemporaryDirectory(prefix="spire_ddb_mod_") as td:
        work = _project(Path(keep_dir) if keep_dir is not None else Path(td) / "lean", {**ctx, **files},
                        slot / "lean" / COMPILED, toolchain=read_verification(d, spec_key, {}).get("toolchain"))
        log = LeanBuild("library_module", name, lake_budget_s).run(work, sandbox=sandbox)["log"]
    record = {"name": name, "author": author, "admitted": now_ts(), "depends_on": lean_imports(files[f"{name}.lean"])}
    if dry_run:
        return {**record, "dry_run": True, "log": log}
    _publish(slot / "lean" / "modules", {**files, f"{name}.json": json.dumps(record, indent=2, sort_keys=True) + "\n"})
    return record


def golden_evidence(d: Optional[DesignDB] = None, spec_key: Optional[str] = None) -> Dict[str, Any]:
    """The golden's evidence when it is seeded; either way the seeded design stores no proof file. An equivalence
    slot's golden satisfies Spec by definition. A contract slot's golden was proved at freeze
    (`lean/GoldenCircuitProof.json`): its axioms are the evidence. A contract slot without that record has no
    evidence for its golden (a starting point frozen as not admitted, or a slot whose record is missing): the
    golden is refused, since a contract is not met by definition."""
    record = d.read_json(d.slot_dir(spec_key) / "lean" / f"{GOLDEN_PROOF}.json", None) if d is not None else None
    if record is None and d is not None and is_contract(read_verification(d, spec_key)):
        raise VerificationFailed("the slot's starting point was not proved against the contract when the slot was "
                                 f"frozen (no lean/{GOLDEN_PROOF}.json): it is not an admitted design. Insert a "
                                 "design with its own proof of the statement")
    if record is None:
        return {"files": {}, "axioms": {}, "log": "golden: Spec.Correct holds by definition\n", "depends_on": []}
    return {"files": {}, "axioms": record["axioms"], "log": f"golden: {record['theorem']} checked at freeze\n",
            "depends_on": [GOLDEN_PROOF], "proof": f"slot lean/{GOLDEN_PROOF}.lean (checked at freeze)",
            "statement": record["statement"], "declared": record.get("declared", {})}
