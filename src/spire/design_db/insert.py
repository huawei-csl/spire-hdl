"""The insert gate — the design DB's trust boundary.

A design enters ``designs/`` only through :func:`insert_design`, which (1) runs the slot's
**frozen verification** (Tier-0 CEC in S1) and rejects failures, (2) dedups by AAG structural
hash, (3) stamps intrinsic metrics (AIG nodes/depth) + a heavy-pipeline Yosys transistor count,
and (4) records provenance. Untrusted producers propose; this gate disposes.

Heavy spire imports (pyosys/aigverse via ``spire.helpers`` / ``spire.aig``) are deferred into the
function body so ``import spire.design_db`` stays dependency-light.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from spire.design_db.lean.proof_check import BuildSandbox
from spire.design_db.store import DesignDB, DesignDBError, now_ts
from spire.design_db.verify import (METHODS, SPECS, CECInapplicable, SlotUnverified, VerificationError,
                                    VerificationFailed, cec_check, is_contract, read_verification,
                                    starting_point_admitted)


@dataclass
class InsertResult:
    design_id: str
    deduped: bool
    metrics: Dict[str, Any] = field(default_factory=dict)


def _materialize(design: Any, tdir: Path) -> Path:
    """Accept a spire ``Component``/``Netlist``, a Verilog file path, or raw Verilog text; return a
    Verilog file inside ``tdir``. (Python design *files* go through ``_elaborate_python`` first —
    see ``_materialize_any``.)"""
    if hasattr(design, "_ports") or hasattr(design, "to_netlist"):   # a spire design — lower it
        from spire.design_db.keys import normalize
        text = normalize(design).to_verilog()
        target = tdir / "candidate.v"
        target.write_text(text if text.endswith("\n") else text + "\n")
        return target
    if isinstance(design, Path) or (isinstance(design, str) and "\n" not in design):
        src = Path(design)
        if not src.exists():
            raise DesignDBError(f"design file not found: {src}")
        target = tdir / ("candidate" + (src.suffix or ".v"))
        shutil.copyfile(src, target)
        return target
    text = str(design)
    target = tdir / "candidate.v"
    target.write_text(text if text.endswith("\n") else text + "\n")
    return target


def _local_import_closure(entry: Path) -> Dict[str, Path]:
    """The design's own helper modules: the transitive imports of ``entry`` whose files live beside
    it (under the entry's directory) — the only location importable when the stored source is
    re-executed, since the loader puts exactly that directory on ``sys.path``. Stdlib and installed
    packages (spire included) resolve elsewhere and are never vendored. Returns
    ``{entry-relative path: file}``, bounded at 64 files — so vendoring under ``source/`` preserves
    the layout verbatim and consumers can re-stage with a plain copy."""
    import ast
    import importlib.util
    entry = entry.resolve()

    def _imported_names(f: Path) -> set:
        names = set()
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Import):
                names.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
        return names

    def _local_file(name: str) -> Optional[Path]:
        try:
            origin = getattr(importlib.util.find_spec(name), "origin", None)
        except (ImportError, ValueError):
            return None
        if not origin or not origin.endswith(".py"):
            return None
        p = Path(origin).resolve()
        is_local = p.is_relative_to(entry.parent) and "site-packages" not in p.parts and p != entry
        return p if is_local else None

    closure: Dict[str, Path] = {}
    queue = [entry]
    sys.path.insert(0, str(entry.parent))                # names resolve as the design imports them
    try:
        while queue and len(closure) < 64:
            for name in sorted(_imported_names(queue.pop())):
                p = _local_file(name)
                if p and str(p.relative_to(entry.parent)) not in closure:
                    closure[str(p.relative_to(entry.parent))] = p
                    queue.append(p)
    finally:
        sys.path.remove(str(entry.parent))
    return closure


def shadows_installed_module(name: str, beside: Optional[Path] = None) -> bool:
    """Whether a design's helper module `name` carries the name of a standard-library or installed module. Such a
    helper resolves only by accident of load order, so a design with one is refused: at insert, while its author can
    still rename the file, and by a promoting judge. Probed with the name out of `sys.modules` and without `beside`
    (the design's directory) on the path: neither the helper itself nor an earlier design's helper of that name, loaded
    in this process, reads as installed."""
    import importlib.util
    if name in sys.stdlib_module_names:
        return True
    here = Path(beside).resolve() if beside is not None else None
    loaded, path = sys.modules.pop(name, None), sys.path[:]
    try:
        if here is not None:
            sys.path[:] = [p for p in path if Path(p or ".").resolve() != here]
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False
    finally:
        sys.path[:] = path
        if loaded is not None:
            sys.modules[name] = loaded


@contextmanager
def staged_python_source(entry: Path, tmp: Path):
    """Restore design.py and its helpers, isolating imports from earlier designs in this process."""
    design = entry / "design.py"
    if not design.is_file():
        raise DesignDBError(f"missing Python source for {entry.name}")
    src_root = (entry / "source").resolve()
    record = entry / "provenance.json"
    prov = json.loads(record.read_text()) if record.is_file() else {}
    rels = (prov.get("python_source") or {}).get("local_modules", [])
    staged = tmp / "design"
    staged.mkdir(parents=True)
    names = set()
    for r in rels:
        rp = Path(r)
        if rp.is_absolute() or ".." in rp.parts or not (src_root / rp).resolve().is_relative_to(src_root):
            raise DesignDBError(f"candidate helper module escapes its source store: {r!r}")
        if not (src_root / rp).is_file():
            raise DesignDBError(f"missing helper module {r!r} for {entry.name}")
        name = rp.parts[0].removesuffix(".py")
        if shadows_installed_module(name):
            raise DesignDBError(f"candidate helper module {name!r} shadows an installed module")
        names.add(name)
        dest = staged / rp
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((src_root / r).read_bytes())
    (staged / "design.py").write_bytes(design.read_bytes())
    # A helper with the same name may already have been imported from a different design.
    prior = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    try:
        yield staged / "design.py"
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(prior)


def _pre_translate(net, ports, state_addressing: bool = False) -> None:
    """Lean slots: translate a structured design to Lean *before* Verilog emission and keep the text on the netlist
    for `run_lean_gate`. Emission runs a structural CSE that merges identical slices across folds (a constant second-
    row bit of one heap for another's), value-preserving for Verilog but leaving a model that no longer mirrors the
    design's structure. A translation error is left for the gate to report. `state_addressing`: the slot's flag, as in
    the gate's own translation."""
    if ports is None:
        return
    from spire.design_db.lean.bridge import PRE_NAMESPACE, PRE_SOURCE, LeanExportOptions, _all_exprs, netlist_to_lean
    from spire.design_db.lean.structured.ir import IRComposite
    if not any(isinstance(e, IRComposite) for e in _all_exprs(net)):
        return
    try:
        net._structured_lean = netlist_to_lean(net, options=LeanExportOptions(namespace=PRE_NAMESPACE,
                                                                             source_name=PRE_SOURCE, ports=ports,
                                                                             state_addressing=state_addressing))
    except Exception:
        pass


def _build_python(py: Path) -> tuple:
    """Execute build() and collect the contract constants in the same process."""
    import runpy
    py = Path(py).resolve()
    if not py.exists():
        raise DesignDBError(f"design file not found: {py}")
    entry_dir = str(py.parent)
    sys.path.insert(0, entry_dir)                    # local helper imports resolve from the entry
    try:
        try:
            ns = runpy.run_path(str(py))
        except DesignDBError:
            raise
        except Exception as exc:
            raise DesignDBError(f"python design failed to execute: "
                                f"{type(exc).__name__}: {exc}") from exc
        build = ns.get("build")
        if not callable(build):
            raise DesignDBError(f"{py.name} must define build() -> Component/Netlist")
        try:
            module = build()
        except Exception as exc:
            raise DesignDBError(f"build() failed: {type(exc).__name__}: {exc}") from exc
    finally:
        sys.path.remove(entry_dir)
    from spire.design_db.keys import normalize
    return normalize(module), _declared_constants(ns)


@dataclass
class Elaboration:
    """An isolated worker's netlist, paired with source files staged by the caller."""
    netlist: Any
    constants: Dict[str, int]
    entry: Path
    closure: Dict[str, Path]
    sandbox: str


def _elaborate_python(design: Path | Elaboration, tdir: Path, lean_ports=None, state_addressing=False) -> tuple:
    if isinstance(design, Elaboration):
        net, constants = design.netlist, design.constants
        py, closure = design.entry, design.closure
    else:
        py = design.resolve()
        net, constants = _build_python(py)
        closure = _local_import_closure(py)
    _pre_translate(net, lean_ports, state_addressing)
    text = net.to_verilog()
    target = tdir / "candidate.v"
    target.write_text(text if text.endswith("\n") else text + "\n")
    return target, {"entry": py, "closure": closure, "constants": constants, "netlist": net}


def _declared_constants(ns: Dict[str, Any]) -> Dict[str, int]:
    """A design file's module-level whole-number constants in UPPER_CASE (e.g. `WORST_CYCLES = 640`): the values a
    contract slot's statement may name (`<WORST_CYCLES>`)."""
    return {k: v for k, v in ns.items()
            if re.fullmatch(r"[A-Z][A-Z0-9_]*", k) and isinstance(v, int) and not isinstance(v, bool) and v >= 0}


def _is_golden(d: DesignDB, spec_key: str, design_v: Path, netlist: Any) -> bool:
    """The slot's own golden.v (seeding), as opposed to a candidate."""
    return netlist is None and design_v.read_text() == (d.slot_dir(spec_key) / "golden.v").read_text()


def _design_key(d: DesignDB, spec_key: str, verification: Dict[str, Any], struct_hash: str, *, golden: bool,
                constants: Optional[Dict[str, int]]) -> str:
    """A design's identity: dedup key, design-id suffix and `D<hash>` Lean module names. Its structure — plus, in a
    contract slot whose statement names constants (C2's WORST_CYCLES), the values it claims for them: the same circuit
    with another bound is another claim, gated and stored on its own. Everywhere else the structure alone, as before.
    The golden claims what its proof at freeze established; a missing value keys as null and the gate rejects it."""
    from spire.design_db.verify_lean import GOLDEN_PROOF, shape_constants
    names = shape_constants(verification["statement"]) if verification.get("statement") else []
    if not names:
        return struct_hash
    values = (d.read_json(d.slot_dir(spec_key) / "lean" / f"{GOLDEN_PROOF}.json", {}).get("declared", {}) if golden
              else constants or {})
    claim = json.dumps({n: values.get(n) for n in names}, sort_keys=True)
    return hashlib.sha256(f"{struct_hash}\n{claim}".encode("utf-8")).hexdigest()


def _materialize_any(design: Any, tdir: Path, lean_ports=None, state_addressing: bool = False) -> tuple:
    """``_materialize`` + the python-design dispatch: a ``.py`` path is elaborated (build() →
    Verilog) and its source travels with the result. Returns ``(verilog_path, python_src|None,
    netlist|None)`` — the netlist is kept for spire-native inputs (the Lean tier needs it). ``lean_ports``
    (a Lean slot's port list) asks for the structured Lean model before emission, see `_pre_translate`."""
    if isinstance(design, Elaboration) or (isinstance(design, (str, Path)) and "\n" not in str(design)
                                           and str(design).endswith(".py")):
        src = design if isinstance(design, Elaboration) else Path(design)
        target, info = _elaborate_python(src, tdir, lean_ports, state_addressing)
        for rel in sorted(info["closure"]):              # the helper modules beside the design, see the function
            name = Path(rel).parts[0].removesuffix(".py")
            if shadows_installed_module(name, info["entry"].parent):
                raise DesignDBError(f"helper module {rel!r} has the name of a standard or installed Python module "
                                    f"({name!r}): rename the file and its import, e.g. to {name}_lib")
        return target, info, info.pop("netlist")
    net = None
    if hasattr(design, "_ports") or hasattr(design, "to_netlist"):
        from spire.design_db.keys import normalize
        net = normalize(design)
        _pre_translate(net, lean_ports, state_addressing)
    return _materialize(design, tdir), None, net


def _lean_ports(spec: Dict[str, Any], method: Optional[str]):
    """The slot's data ports when the gate is a Lean tier (`_pre_translate` needs them), else None."""
    if method not in ("lean", "lean-sat"):
        return None
    from spire.design_db.lean.bridge import data_ports
    return data_ports(spec.get("ports", []), spec.get("clock"))


def _candidate_aag(design_v: Path, workdir: Path, keep_registers: bool = False) -> List[str]:
    """Convert a candidate to AAG **out of process** (dedup hash / ports / metrics). `keep_registers` (a contract
    slot's setting): no register of the design as written is merged or removed, so a duplicated register and the logic
    comparing the copies are in the AIG, and a design with them is not a duplicate of the one without.

    Never in-process pyosys: a pyosys ``log_error`` (e.g. ``write_aiger`` on an async-reset FF)
    hard-exits the host process — unacceptable for a gate fed arbitrary input. ``run_yosys``
    uses the ``yosys`` binary when present, else pyosys inside a child interpreter (plain-pip
    CI) — either way a failure is a clean rejection. ``async2sync`` legalizes async-reset FFs
    into AIGER-expressible sync form first.
    """
    from spire.design_db._yosys import run_yosys
    from spire.helpers import KEEP_REGISTERS_PASSES
    out = workdir / "candidate.aag"
    cmds = [
        f"read_verilog -sv {design_v.resolve()}",
        "hierarchy -auto-top",
        "proc",
        *(KEEP_REGISTERS_PASSES if keep_registers else ()),
        "synth -flatten",
        "async2sync",
        "dffunmap",
        "clean",
        "aigmap",
        f"write_aiger -ascii -symbols -no-startoffset {out}",
    ]
    proc = run_yosys(cmds, workdir, timeout_s=300)
    if proc.returncode != 0 or not out.exists():
        tail = (proc.stdout + proc.stderr)[-600:]
        raise VerificationFailed(f"candidate could not be converted to an AIG:\n{tail}")
    return out.read_text().splitlines()


def _aag_port_names(aag_lines: List[str]) -> Dict[str, set]:
    """Base port names from the AAG symbol table (``i<n> a[3]`` → ``a``)."""
    import re
    head = aag_lines[0].split()
    n_in, n_latch, n_out, n_and = (int(x) for x in head[2:6])
    names: Dict[str, set] = {"input": set(), "output": set()}
    for line in aag_lines[1 + n_in + n_latch + n_out + n_and:]:
        if line == "c":
            break
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or not parts[0] or parts[0][0] not in "io":
            continue
        base = re.sub(r"\[\d+\]$", "", parts[1].strip())
        names["input" if parts[0][0] == "i" else "output"].add(base)
    return names


def _check_ports(aag_lines: List[str], ports: List[Dict[str, Any]]) -> None:
    """The candidate's interface must match the slot's port spec (clear error beats an abc mystery)."""
    got = _aag_port_names(aag_lines)
    want = {"input": {p["name"] for p in ports if p["dir"] == "input"},
            "output": {p["name"] for p in ports if p["dir"] == "output"}}
    if got != want:
        raise VerificationFailed(
            f"port mismatch vs the slot spec — candidate inputs={sorted(got['input'])} "
            f"outputs={sorted(got['output'])}, expected inputs={sorted(want['input'])} "
            f"outputs={sorted(want['output'])}")


def _aag_stats(aag_lines: List[str]) -> Dict[str, int]:
    """Intrinsic metrics straight from AAG lines: node count (A), latch count (L), and AND-depth
    (inputs/latches/consts are depth 0; AAG definitions are topologically ordered)."""
    head = aag_lines[0].split()
    _m, n_in, n_latch, n_out, n_and = (int(x) for x in head[1:6])
    start = 1 + n_in + n_latch + n_out
    depth: Dict[int, int] = {}
    max_depth = 0
    for line in aag_lines[start:start + n_and]:
        parts = line.split()
        if len(parts) != 3:
            continue
        lhs, a, b = (int(p) for p in parts)
        d = 1 + max(depth.get(a // 2, 0), depth.get(b // 2, 0))
        depth[lhs // 2] = d
        max_depth = max(max_depth, d)
    return {"aig_nodes": n_and, "aig_depth": max_depth, "aig_latches": n_latch}


def _technology_block(settings: Dict[str, Any], design_v: Path, err: type = VerificationFailed,
                      what: str = "the design") -> Dict[str, Any]:
    """A contract slot's `rtlscout_metric` (`verify_sim.slot_rtlscout_metric`): the design measured by that RTLScout
    cost, as `{<system>: block}` for its metrics; `{}` in a slot without the setting. The slot's cost and its delay
    limit are in that system, so a design the cost cannot measure is rejected. The slot's `keep_registers` goes to
    the cost too, so this system counts a duplicated register like the built-in ones; a cost that cannot keep them
    fails here, at the freeze. The one place in which Spire imports RTLScout
    (`rtlscout.design_db_score.measure_design`, the measurement of `db-score`)."""
    setting = settings.get("rtlscout_metric")
    if not setting:
        return {}
    from spire.design_db.annotate import measurement_block, rtlscout_system
    try:
        from rtlscout.design_db_score import measure_design
    except ImportError as exc:
        raise DesignDBError(f"the slot measures its designs with RTLScout (rtlscout_metric {setting}), which cannot "
                            f"be imported here: {exc}") from exc
    kept = {"keep_registers": True} if settings.get("keep_registers") else {}
    try:
        values, raw = measure_design(design_v, **setting, **kept)
    except Exception as exc:
        raise err(f"{what} could not be measured with the slot's rtlscout_metric {setting}: {exc}") from exc
    missing = [axis for axis in ("area", "delay") if axis not in values]
    if missing:
        raise err(f"the slot's rtlscout_metric {setting} reports no {' and no '.join(missing)} for {what}")
    return {rtlscout_system(setting): measurement_block(values, raw)}


def gate_delay(aag_lines: List[str], tech: Optional[Dict[str, Any]] = None) -> float:
    """The delay the gate measures for a design, the `delay` axis of the slot's measurement systems: the depth of
    the design's AIG, the logic levels on its longest path between registers and ports; in a slot with an
    `rtlscout_metric` the delay of that measurement (`tech`, the design's `_technology_block`)."""
    from spire.design_db.select import metric_value
    for system in tech or {}:
        return metric_value(tech, "delay", system)
    return _aag_stats(aag_lines)["aig_depth"]


def _within_delay_limit(limit: Optional[float], aag_lines: List[str], tech: Optional[Dict[str, Any]] = None,
                        err: type = VerificationFailed, what: str = "the design") -> None:
    """A contract slot's `delay_limit`: a design whose delay is above it is rejected, whatever else it does."""
    if limit is not None and gate_delay(aag_lines, tech) > limit:
        kind = f"the delay of the slot's `{next(iter(tech))}` measurement" if tech else \
            "the logic levels of its longest path"
        raise err(f"{what} has delay {gate_delay(aag_lines, tech)}, above the slot's delay limit {limit} (delay: "
                  f"{kind}, as `spire db cost` reports it); the slot rejects it whatever its cost")


def check_delay_limit(settings: Dict[str, Any], design_v: Path, workdir: Path, *, err: type, what: str,
                      enforce: bool = True) -> Optional[float]:
    """The delay limit at a contract freeze (`settings`: the folder's, as read): the starting point has to keep it
    like every later design. With an `rtlscout_metric` the starting point is measured with or without a limit: a
    slot whose measurement does not run where it is frozen is refused before anything is written. `enforce=False`
    (a starting point that is not admitted, `starting_point_admitted: false`): measured, not held to the limit.
    Returns the delay measured, None when the folder has neither a limit nor an `rtlscout_metric`."""
    tech = _technology_block(settings, design_v, err, what)
    if settings.get("delay_limit") is None:
        return gate_delay([], tech) if tech else None
    work = workdir / "delay_limit"; work.mkdir()
    aag_lines = _candidate_aag(design_v, work, bool(settings.get("keep_registers")))
    if enforce:
        _within_delay_limit(settings["delay_limit"], aag_lines, tech, err, what)
    return gate_delay(aag_lines, tech)


def _resolve_verification(d: DesignDB, spec_key: str, spec: Dict[str, Any],
                          budget_s: Optional[float]) -> tuple:
    """(verification dict, method, budget) for a slot's frozen oracle — or raise. Shared by the
    gate (``insert_design``) and the advisory check (``check_design``) so both apply exactly the
    same oracle."""
    verification = read_verification(d, spec_key)
    if verification is None:
        raise SlotUnverified(
            "slot has no verification set — choose one first: "
            "spire db set-verification --slot <key> [--cec | --auto | --stimulus <file> | --lean-spec <file>]")
    method, kind = verification.get("method"), verification.get("spec")
    if method not in METHODS:
        raise DesignDBError(f"verification method {method!r} is not supported")
    if kind not in SPECS or (kind == "contract" and method not in ("lean", "sim")):
        raise DesignDBError(f"verification spec {kind!r} is not supported with method {method!r}")
    if method == "cec" and spec.get("class") == "sequential":
        raise CECInapplicable("CEC is inapplicable to sequential slots (no register mapping)")
    if budget_s is not None:
        budget = float(budget_s)
    elif method == "cec":
        budget = float(verification.get("budget_s", 120.0))
    elif method in ("lean", "lean-sat"):
        budget = float(verification.get("lake_budget_s", 600.0))
    else:
        budget = float(verification.get("sim_budget_s", 300.0))
    return verification, method, budget


def _run_gate(d: DesignDB, spec_key: str, method: str, design_v: Path, tdir: Path,
              budget: float, db: Optional[str | Path], *, netlist: Any = None,
              proof: Any = None, lean_workdir: Optional[Path] = None,
              hash10: str = "", constants: Optional[Dict[str, int]] = None,
              design_py: Optional[Path] = None, contract: bool = False, recheck_golden: bool = False,
              sandbox: Optional[BuildSandbox] = None) -> Optional[Dict[str, Any]]:
    """Run the frozen oracle against one candidate (raises on anything but PASS). The Lean tier
    returns its evidence (circuit, proof, axioms, log, imports, statement) for storage with the design; the
    Lean project lives in `lean_workdir` (kept) or a temp dir. `constants`: the design file's declared values.
    `contract`: the slot's spec is a contract. Method `sim` then returns its testbench block and the observed worst
    case; `design_py` is the design file its python checks run."""
    if method == "cec":
        cec_check(design_v, d.slot_dir(spec_key) / "golden.v", tdir / "cec", budget_s=budget)
    elif method in ("lean", "lean-sat"):
        from spire.design_db.verify_lean import run_lean_gate
        auto = method == "lean-sat"
        if netlist is not None and not auto and proof is None and lean_workdir is None:
            raise VerificationFailed("Lean-gated slot: a proof is required (insert --proof <file>; "
                                     "`verify --workspace <dir>` writes the workspace to start from)")
        evidence = run_lean_gate(spec_key, netlist, proof, lean_workdir or tdir / "lean", hash10=hash10,
                                 budget_s=budget, auto=auto, constants=constants, db=db, design_v=design_v,
                                 sandbox=sandbox, recheck_golden=recheck_golden)
        return _with_testbench(d, spec_key, design_v, tdir, evidence)
    elif contract:                                   # sim against a contract: the folder's own testbench is the oracle
        from spire.design_db.verify_sim import run_sim_contract
        if _is_golden(d, spec_key, design_v, netlist):
            design_py = d.slot_dir(spec_key) / "starting_point.py"
        return run_sim_contract(d, spec_key, design_v, tdir / "sim", design_py=design_py)
    else:
        from spire.design_db.verify_sim import run_frozen_tb
        run_frozen_tb(spec_key, design_v, tdir / "sim", db=db, budget_s=budget)
    return None


def _with_testbench(d: DesignDB, spec_key: str, design_v: Path, tdir: Path, evidence: Dict[str, Any]) -> Dict[str, Any]:
    """Contract slots: after the proof, the slot's testbench (cycles for the cost, checks); TestbenchDisagrees."""
    from spire.design_db.verify_lean import contract_testbench
    block = contract_testbench(d, spec_key, design_v, tdir / "testbench", declared=evidence.get("declared") or {})
    return {**evidence, "testbench": block} if block is not None else evidence


def _bump_rediscovery(d: DesignDB, slot: Path, design_id: str) -> None:
    """Count a dedup hit on the already-admitted design (``rediscoveries`` + ``last_rediscovered``
    in its ``provenance.json``). Advisory analytics for timeline readers — a producer repeatedly
    re-deriving stored designs is the convergence signal — so best-effort, unlocked, and it must
    never break an insert."""
    try:
        prov_path = slot / "designs" / design_id / "provenance.json"
        prov = d.read_json(prov_path, None)
        if prov is None:
            return
        prov["rediscoveries"] = int(prov.get("rediscoveries", 0)) + 1
        prov["last_rediscovered"] = now_ts()
        d.write_json(prov_path, prov)
    except Exception:
        pass


def _log_gate(d: DesignDB, spec_key: str, kind: str, design: Any, aag_lines: List[str], method: str, budget: float,
              exc: Optional[Exception] = None, source: Optional[str] = None) -> None:
    """Append one line per gate run to the slot's ``gate_log.jsonl``: what was submitted (insert or advisory verify),
    its AIG size, the verdict and, on a rejection, why. Best effort — an unwritable log never masks the verdict. The
    line is written under an exclusive lock in one write, so parallel gate runs (agents submit concurrently) never
    interleave records."""
    path = design if isinstance(design, Path) else (design if isinstance(design, str) and "\n" not in design else None)
    rec = {"ts": now_ts(), "kind": kind, "verdict": "FAIL" if exc else "PASS", "source": source,
           "path": str(Path(path).resolve()) if path else None,
           "struct_hash": hashlib.sha256("\n".join(aag_lines).encode("utf-8")).hexdigest(), **_aag_stats(aag_lines),
           "method": method, "budget_s": budget}
    if exc:
        rec.update(error=type(exc).__name__, reason=(str(exc).splitlines() or [""])[0][:300])
    try:
        with open(d.slot_dir(spec_key) / "gate_log.jsonl", "a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(rec) + "\n"); f.flush()
            fcntl.flock(f, fcntl.LOCK_UN)
    except OSError:
        pass


def _measure(aag_lines: List[str], design_v: Path, verification: Dict[str, Any],
             tech: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The gate's own measurement systems of one design. Self-describing: each block carries raw `metrics` + an
    `objectives` map (objective → own field, or a `sibling.field` borrow). The transistor system borrows the AIG
    depth for its delay axis rather than duplicating it. A slot with objective constants (`swacp`) gets them next to
    the systems, so a design's metrics alone give its cost. `tech`: the design's `_technology_block`, the system of
    a slot with an `rtlscout_metric`, stamped next to the built-in ones."""
    metrics: Dict[str, Any] = {
        "aig": {"metrics": _aag_stats(aag_lines),
                "objectives": {"area": "aig_nodes", "delay": "aig_depth"}},
        **(tech or {}),
    }
    if verification.get("objective_constants") is not None:
        metrics["objective_constants"] = verification["objective_constants"]
    try:
        from spire.helpers import extract_yosys_heavy_metrics_from_verilog
        heavy = extract_yosys_heavy_metrics_from_verilog(design_v.read_text().splitlines(),
                                                         keep_registers=bool(verification.get("keep_registers")))
        metrics["transistors"] = {
            "metrics": {"transistors_heavy": int(heavy["estimated_num_transistors"]),
                        "register_bits": int(heavy["register_bits"])},
            "objectives": {"area": "transistors_heavy", "delay": "aig.aig_depth"}}
    except Exception as exc:  # metric enrichment must never block a correct insert
        metrics["notes"] = f"transistor estimate unavailable: {exc}"
    return metrics


def _prepare_candidate(d, spec_key, spec, verification, design, design_id, tdir):
    """Prepare the same inputs for advisory verification and costing, including a fresh design key."""
    slot = d.slot_dir(spec_key)
    entry = None
    if (design is None) == (design_id is None):
        raise DesignDBError("choose either a candidate or an admitted design ID")
    if design_id is None:
        source = nullcontext(design)
    else:
        entry = slot / "designs" / d.resolve_design(spec_key, design_id)
        prov = d.read_json(entry / "provenance.json", {})
        if entry.name.startswith("original:"):
            source = nullcontext(slot / "golden.v")
        elif (prov.get("python_source") or {}).get("kind") == "elaborated":
            source = staged_python_source(entry, tdir)
        else:
            source = nullcontext(entry / "design.v")

    with source as candidate:
        design_v, python_src, netlist = _materialize_any(candidate, tdir, _lean_ports(spec, verification["method"]),
                                                         bool(verification.get("state_addressing")))
    aag = _candidate_aag(design_v, tdir, bool(verification.get("keep_registers")))
    _check_ports(aag, spec.get("ports", []))
    struct_hash = hashlib.sha256("\n".join(aag).encode("utf-8")).hexdigest()
    key = _design_key(d, spec_key, verification, struct_hash, golden=_is_golden(d, spec_key, design_v, netlist),
                      constants=(python_src or {}).get("constants"))
    if entry is not None:
        expected = prov.get("design_key") or prov.get("struct_hash")
        if key != expected or key[:10] != entry.name.rsplit(":", 1)[-1]:
            raise VerificationFailed(f"rebuilt design key {key[:10]} differs from stored design {entry.name}")
    return design_v, python_src, netlist, aag, key[:10], entry


def cost_design(spec_key: str, design: Any = None, *, design_id: Optional[str] = None,
                db: Optional[str | Path] = None, objective: Optional[str] = None,
                metric: Optional[str] = None) -> Dict[str, Any]:
    """What ``design`` would cost in the slot, **without a gate run and without a write**: the area and delay the
    gate would stamp, in a contract slot the cycles from the slot's testbench (its default run and its testbench
    checks; no proof and no python checks), the objective computed from them as ``show --objective`` computes it for
    an admitted design, and the best admitted design next to it. ``objective`` defaults to the slot's own, else
    ``adp``. For ``warp``, ``wacp`` and ``swacp`` in a Lean slot the cycles are the design's declared
    ``WORST_CYCLES``: a claim until it is proved. For ``swacp`` the system's cycles and area, the two factors, are
    reported too. A design that fails the testbench or is above the slot's delay limit has no cost: raises
    ``VerificationFailed``. The transistor estimate of one netlist differs a little between two runs, so the area a
    later insert stamps may differ by that much. With ``design_id``, rebuild an admitted design from the DB."""
    from spire.design_db.select import (CYCLE_OBJECTIVES, MEAN_CYCLE_OBJECTIVES, SYSTEM_OBJECTIVES, design_cycles,
                                        metric_value, rank_designs, system_area, system_cycles)
    d = DesignDB.open(db)
    slot = d.slot_dir(spec_key)
    spec = d.read_json(slot / "spec.json", None)
    if spec is None:
        raise DesignDBError(f"unknown slot {spec_key[:12]}… — register it first")
    verification, method, _budget = _resolve_verification(d, spec_key, spec, None)
    objective = objective or verification.get("objective") or "adp"
    not_checked: List[str] = []
    with tempfile.TemporaryDirectory(prefix="spire_ddb_cost_") as td:
        tdir = Path(td)
        design_v, python_src, netlist, aag_lines, _, _ = _prepare_candidate(
            d, spec_key, spec, verification, design, design_id, tdir)
        tech = _technology_block(verification, design_v)
        _within_delay_limit(verification.get("delay_limit"), aag_lines, tech)
        metrics = _measure(aag_lines, design_v, verification, tech)
        constants = (python_src or {}).get("constants") or {}
        if method == "sim" and is_contract(verification):   # the cycles as the slot's gate observes them
            from spire.design_db.verify_sim import DEFAULT_CONTRACT_SIM_BUDGET_S, run_testbench
            block = run_testbench(slot, design_v, tdir / "tb", checks=verification.get("testbench_checks") or [],
                                  declared={}, err=VerificationFailed, what="the design",
                                  budget_s=float(verification.get("sim_budget_s", DEFAULT_CONTRACT_SIM_BUDGET_S)))
            longest = [block["cycles_max"]] + [c["cycles_max"] for c in block["checks"].values()]
            metrics["testbench"] = block
            if all(v is not None for v in longest):
                metrics["worst_cycles"] = {"value": max(longest), "kind": "observed"}
            not_checked = [f"python check {c['name']}" for c in verification.get("python_checks") or []]
        elif method in ("lean", "lean-sat"):
            from spire.design_db.verify_lean import contract_testbench, fill_statement, shape_constants
            shape = verification.get("statement")    # contract slots: the declared values the checks' limits use
            if shape and _is_golden(d, spec_key, design_v, netlist):
                from spire.design_db.verify_lean import golden_evidence
                constants = golden_evidence(d, spec_key)["declared"]
            if shape:
                fill_statement(shape, "Circuit", constants)          # names a constant the design does not declare
            declared = {n: constants[n] for n in shape_constants(shape)} if shape else {}
            block = contract_testbench(d, spec_key, design_v, tdir / "tb", declared=declared, err=VerificationFailed,
                                       what="the design")
            if block is not None:
                metrics["testbench"] = block
            if "WORST_CYCLES" in declared:
                metrics["worst_cycles"] = {"value": declared["WORST_CYCLES"], "kind": "declared"}
            not_checked = ["the proof"]
        else:
            not_checked = [f"the slot's verification ({method})"]
    system = metric or next(iter(tech), "transistors" if "transistors" in metrics else "aig")
    value = metric_value(metrics, objective, system)
    out: Dict[str, Any] = {"admitted": False, "objective": objective, "metric": system, objective: value,
                           "area": metric_value(metrics, "area", system),
                           "delay": metric_value(metrics, "delay", system), "not_checked": not_checked}
    if verification.get("delay_limit") is not None:
        out["delay_limit"] = verification["delay_limit"]
    if objective in CYCLE_OBJECTIVES:
        out["cycles"] = design_cycles(metrics, objective)
        kind = (metrics.get("worst_cycles") or {}).get("kind")
        out["cycles_from"] = ("the testbench's mean cycles per run" if objective in MEAN_CYCLE_OBJECTIVES else
                              {"declared": "the declared WORST_CYCLES: a claim until it is proved",
                               "observed": "the longest run the testbench observed"}.get(kind))
    if objective in SYSTEM_OBJECTIVES and value is not None:
        k = metrics["objective_constants"]
        out.update(system_cycles=system_cycles(k, out["cycles"]), system_area=system_area(k, out["area"], system),
                   objective_constants=k)
    if "testbench" in metrics:
        out["testbench"] = metrics["testbench"]
    if "notes" in metrics:
        out["notes"] = metrics["notes"]
    index = d.read_index(spec_key)
    ranking = rank_designs(spec_key, objective, metric=system, db=db)["ranking"] \
        if index and any(system in (e.get("metrics") or {}) for e in index.values()) else []
    if ranking:
        out["best_admitted"] = ranking[0]
        if value is not None and ranking[0][objective]:
            out["ratio_to_best"] = round(value / ranking[0][objective], 4)
    return out


def check_design(spec_key: str, design: Any = None, *, design_id: Optional[str] = None, db: Optional[str | Path] = None,
                 budget_s: Optional[float] = None, proof: Any = None,
                 workdir: Optional[str | Path] = None, sandbox: Optional[BuildSandbox] = None) -> Dict[str, Any]:
    """Advisory verification: run the slot's frozen oracle against ``design`` **without admitting
    anything** — the same check ``insert_design`` gates on (the run is logged like an insert's). Returns
    ``{"verdict": "PASS", "method": …}``; raises the same ``VerificationError`` subclasses (and a
    port/`SlotUnverified` error) on failure. This is the read-only sibling of ``insert_design``. In a slot with an
    `rtlscout_metric` the design is not measured here, so its delay limit is left to ``cost_design`` and
    ``insert_design``.

    With ``design_id``, rebuild an admitted design from the DB and use its own proof.
    For a Lean contract, passing its golden.v rebuilds the golden proof from the frozen sources.
    Lean slots: ``workdir`` keeps the Lean project there (pass or fail) — the agent's workspace; without
    ``proof`` the workspace is written and a VerificationFailed names the proof file to write."""
    d = DesignDB.open(db)
    spec = d.read_json(d.slot_dir(spec_key) / "spec.json", None)
    if spec is None:
        raise DesignDBError(f"unknown slot {spec_key[:12]}… — register it first")
    verification, method, budget = _resolve_verification(d, spec_key, spec, budget_s)
    with tempfile.TemporaryDirectory(prefix="spire_ddb_chk_") as td:
        tdir = Path(td)
        if design_id is not None and proof is not None:
            raise DesignDBError("--design uses the stored proof and cannot be combined with --proof")
        design_v, python_src, netlist, aag_lines, hash10, entry = _prepare_candidate(
            d, spec_key, spec, verification, design, design_id, tdir)
        golden = _is_golden(d, spec_key, design_v, netlist)
        if entry is not None and method == "lean" and not golden:
            from spire.design_db.lean.bridge import design_modules
            _, proof_module = design_modules(hash10)
            proof = entry / "lean" / f"{proof_module}.lean"
            if not proof.is_file():
                raise DesignDBError(f"missing proof for {entry.name}: {proof.name}")
        handout = False
        try:
            if not verification.get("rtlscout_metric"):
                _within_delay_limit(verification.get("delay_limit"), aag_lines)
            handout = method == "lean" and proof is None and not golden
            evidence = _run_gate(d, spec_key, method, design_v, tdir, budget, db, netlist=netlist, proof=proof,
                                 lean_workdir=Path(workdir) if workdir is not None else None, hash10=hash10,
                                 constants=(python_src or {}).get("constants"),
                                 design_py=(python_src or {}).get("entry"), contract=is_contract(verification),
                                 sandbox=sandbox, recheck_golden=True)
        except VerificationError as exc:
            if not handout:
                _log_gate(d, spec_key, "verify", entry or design, aag_lines, method, budget, exc)
            raise
        _log_gate(d, spec_key, "verify", entry or design, aag_lines, method, budget)
    result = {"verdict": "PASS", "method": method, "spec": verification["spec"]}
    if evidence:
        if "axioms" in evidence:                    # a simulation contract slot has a testbench block only
            result["axioms"] = evidence["axioms"]
        if "proof_check" in evidence:
            result["proof_check"] = evidence["proof_check"]
        if evidence.get("declared") is not None:
            result["statement"], result["declared"] = evidence["statement"], evidence["declared"]
        if evidence.get("testbench") is not None:
            result["testbench"] = evidence["testbench"]
    if workdir is not None:
        result["workspace"] = str(workdir)
    return result


def insert_design(spec_key: str, design: Any, *, source: str,
                  db: Optional[str | Path] = None, budget_s: Optional[float] = None,
                  python_copy: Optional[str | Path] = None,
                  provenance: Optional[Dict[str, Any]] = None, proof: Any = None,
                  sandbox: Optional[BuildSandbox] = None, recheck_golden: bool = False) -> InsertResult:
    """Verify ``design`` against the slot's frozen verification and, if correct, admit it.

    ``design`` may be a **python design file** (``*.py`` defining ``build() -> Component/Netlist``
    — the primary, spire-first path: it is elaborated here, the generated Verilog becomes the
    canonical ``design.v``, and the source + its project-local import closure are stored with the
    design, correct by construction), a spire ``Component``/``Netlist`` object (lowered
    internally), a Verilog file path, or raw Verilog text. Verilog is the DB's intermediate
    representation: whatever the input, all downstream processing (gate, dedup, metrics, splice)
    runs on ``design.v``.

    For isolated Lean elaboration, pass an ``Elaboration`` with a decoded graph and the staged
    Python files. Both emitters use the graph, and the gate stores the source without executing it.

    ``python_copy`` attaches a .py as *provenance only* (tagged ``kind: copied``, not validated) —
    used by ``seed_original`` to carry the slot's starting point; prefer inserting a ``.py``.

    ``proof`` (Lean-gated slots only): the candidate's ``CandidateProof.lean`` as a path or text.

    Raises ``SlotUnverified`` (no frozen verification), ``VerificationFailed`` (rejected),
    ``CECTimeout`` (budget exceeded — options message included), ``CECInapplicable`` /
    ``DesignDBError`` (misuse or tooling problems). Returns :class:`InsertResult`;
    ``deduped=True`` means a structurally identical design was already stored.
    """
    d = DesignDB.open(db)
    slot = d.slot_dir(spec_key)
    spec = d.read_json(slot / "spec.json", None)
    if spec is None:
        raise DesignDBError(f"unknown slot {spec_key[:12]}… — register it first")
    verification, method, budget = _resolve_verification(d, spec_key, spec, budget_s)
    now = now_ts()

    with tempfile.TemporaryDirectory(prefix="spire_ddb_") as td:
        tdir = Path(td)
        design_v, python_src, netlist = _materialize_any(design, tdir, _lean_ports(spec, method),
                                                         bool(verification.get("state_addressing")))

        # Structural dedup key (also feeds the intrinsic metrics + the port check).
        aag_lines = _candidate_aag(design_v, tdir, bool(verification.get("keep_registers")))
        _check_ports(aag_lines, spec.get("ports", []))
        struct_hash = hashlib.sha256("\n".join(aag_lines).encode("utf-8")).hexdigest()
        design_key = _design_key(d, spec_key, verification, struct_hash,
                                 golden=_is_golden(d, spec_key, design_v, netlist),
                                 constants=(python_src or {}).get("constants"))

        index = d.derive_index(spec_key)             # designs/ is the source of truth
        for design_id, entry in index.items():
            if entry.get("design_key") == design_key:
                _bump_rediscovery(d, slot, design_id)
                return InsertResult(design_id, True, entry.get("metrics", {}))

        # The gate: the slot's delay limit, then the frozen verification (raises on anything but PASS).
        try:
            tech = _technology_block(verification, design_v)
            _within_delay_limit(verification.get("delay_limit"), aag_lines, tech)
            evidence = _run_gate(d, spec_key, method, design_v, tdir, budget, db, netlist=netlist, proof=proof,
                                 hash10=design_key[:10], constants=(python_src or {}).get("constants"),
                                 design_py=(python_src or {}).get("entry"), contract=is_contract(verification),
                                 sandbox=sandbox, recheck_golden=recheck_golden)
        except VerificationError as exc:
            _log_gate(d, spec_key, "insert", design, aag_lines, method, budget, exc, source=source)
            raise
        _log_gate(d, spec_key, "insert", design, aag_lines, method, budget, source=source)

        metrics = _measure(aag_lines, design_v, verification, tech)
        if evidence and evidence.get("testbench") is not None:   # contract slots; not a measurement system (no
            metrics["testbench"] = evidence["testbench"]          # area): the cycles of `arp` and `acp`
        if evidence and evidence.get("worst_cycles") is not None:     # those of `warp`, `wacp`, `swacp`: observed
            metrics["worst_cycles"] = evidence["worst_cycles"]
        elif evidence and "WORST_CYCLES" in (evidence.get("declared") or {}):   # or proved
            metrics["worst_cycles"] = {"value": evidence["declared"]["WORST_CYCLES"], "kind": "proved"}

        design_id = f"{source}:{design_key[:10]}"
        final_dir = slot / "designs" / design_id
        tmp_dir = slot / "designs" / (design_id + ".tmp")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True)
        shutil.copyfile(design_v, tmp_dir / "design.v")
        (tmp_dir / "design.aag").write_text("\n".join(aag_lines) + "\n")   # precomputed splice input
        prov = {"schema": 1, "source": source, "created": now, "struct_hash": struct_hash,
                "verification": {"method": method, "spec": verification["spec"],
                                 "verdict": "PASS", "budget_s": budget}}
        if design_key != struct_hash:         # contract slots with declared values: structure + claim
            prov["design_key"] = design_key
        if python_src is not None:            # a .py insert: design.v IS its elaboration
            shutil.copyfile(python_src["entry"], tmp_dir / "design.py")
            for rel, srcp in sorted(python_src["closure"].items()):
                if Path(rel).is_absolute() or ".." in Path(rel).parts:
                    raise DesignDBError(f"invalid helper path: {rel!r}")
                dst = tmp_dir / "source" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(srcp, dst)
            prov["verification"]["elaboration_sandbox"] = design.sandbox if isinstance(design, Elaboration) else None
            prov["python_source"] = {"kind": "elaborated", "entry": "design.py",
                                     "local_modules": sorted(python_src["closure"])}
        elif python_copy is not None:         # provenance copy (seed: the slot's starting point)
            py = Path(python_copy)
            if py.exists():
                shutil.copyfile(py, tmp_dir / "design.py")
                prov["python_source"] = {"kind": "copied", "entry": "design.py"}
        if evidence is not None and "files" in evidence:   # Lean tier: keep the proof and what it depends on
            (tmp_dir / "lean").mkdir()
            for name, text in evidence["files"].items():
                (tmp_dir / "lean" / name).write_text(text)
            (tmp_dir / "lean" / "axioms.json").write_text(_json(evidence["axioms"]))
            (tmp_dir / "lean" / "build.log").write_text(evidence["log"])
            prov["verification"]["depends_on"] = evidence["depends_on"]
            if "proof_check" in evidence:
                prov["verification"]["proof_check"] = evidence["proof_check"]
                prov["verification"]["proof_sandbox"] = evidence["proof_sandbox"]
            if evidence.get("declared") is not None:   # contract slots: the statement proved, the values it claims
                prov["verification"]["statement"] = evidence["statement"]
                prov["verification"]["declared"] = evidence["declared"]
            proofs = [n for n in evidence["files"] if n.endswith("Proof.lean")]
            prov["verification"]["proof"] = evidence.get("proof") or \
                (f"lean/{proofs[0]}" if proofs else "golden (Spec is its definition)")
        if provenance:
            prov.update(provenance)
        (tmp_dir / "metrics.json").write_text(_json(metrics))
        (tmp_dir / "provenance.json").write_text(_json(prov))
        if final_dir.exists():                      # lost a race — treat as dedup
            shutil.rmtree(tmp_dir)
            _bump_rediscovery(d, slot, design_id)
            return InsertResult(design_id, True, metrics)
        os.replace(tmp_dir, final_dir)              # the admit: the only write that matters

    d.read_index(spec_key)                          # refresh the index.json cache (best effort)
    return InsertResult(design_id, False, metrics)


def seed_original(spec_key: str, *, db: Optional[str | Path] = None,
                  budget_s: Optional[float] = None, recheck_proof: bool = False,
                  sandbox: Optional[BuildSandbox] = None) -> InsertResult:
    """Insert the slot's own golden as the baseline candidate (``source="original"``).

    Gives selection a *floor* (argmin can never pick worse than the original) and gives
    reports/Pareto a baseline to compare against. Idempotent via structural dedup. When the slot
    has a captured ``starting_point.py`` (decorator-registered slots), it is stored with the
    seeded design as its python source (provenance copy — the origin of the golden).
    On fresh admission, ``recheck_proof`` rebuilds a Lean contract's proof instead of reusing its freeze record.
    """
    d = DesignDB.open(db)
    golden = d.slot_dir(spec_key) / "golden.v"
    if not golden.exists():
        raise DesignDBError(f"slot {spec_key[:12]}… has no golden.v — register it first")
    if not starting_point_admitted(read_verification(d, spec_key)):
        raise DesignDBError(f"slot {spec_key[:12]}…: its starting point does not meet the slot's contract (frozen "
                            "with starting_point_admitted: false) and is not seeded; the slot holds only designs "
                            "admitted through the gate")
    starting_point = d.slot_dir(spec_key) / "starting_point.py"
    return insert_design(spec_key, golden, source="original", db=db, budget_s=budget_s,
                         python_copy=starting_point if starting_point.exists() else None,
                         recheck_golden=recheck_proof, sandbox=sandbox)


def _json(obj: Any) -> str:
    import json
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"
