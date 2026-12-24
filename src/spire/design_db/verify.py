"""Verification seam: circuit-class detection, the frozen-verification format, and Tier-0 CEC.

Fail-and-choose, no auto-fallback: a CEC timeout raises :class:`CECTimeout` carrying the options
message; the *caller* (human or orchestrator) explicitly picks the next rung (bigger ``--budget``,
the Tier-1 auto sim harness, or authored stimulus — both arrive in S3). The class check is a
guardrail + default-picker, not a router: CEC is refused for sequential slots (no register mapping).

Tier-0 CEC mirrors rtlscout's ``core/equivalence.py``: both sides are synthesized to flattened BLIF
with yosys, then compared with ``yosys-abc``'s ``cec`` command.
"""
from __future__ import annotations

import subprocess
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_CEC_BUDGET_S = 120.0
# The frozen-verification record (`verification.json`). Two fields say what a slot's gate is:
#   method  how a design is checked: one of METHODS
#   spec    against what: one of SPECS. `golden`: the design is equivalent to the slot's golden. `contract`: the design
#           meets the task of the benchmark folder the slot was frozen from (`set-verification --from`): its
#           `Spec.lean` statement (method `lean`) or its own testbench and checks (method `sim`).
# `cec` and `lean-sat` are equivalence checks, so they go with `golden` only. Everything else in the record (budgets,
# hashes, the cost settings) follows from the freeze that wrote it. Schema 2: the record has `spec`.
VERIFICATION_SCHEMA = 2
METHODS = ("cec", "lean-sat", "lean", "sim")
SPECS = ("golden", "contract")


class VerificationError(Exception):
    """Base class for verification-gate failures."""


class VerificationFailed(VerificationError):
    """The candidate is not correct w.r.t. the slot's frozen verification (rejected)."""


class CECTimeout(VerificationError):
    """CEC blew past its budget. Clean failure — the caller chooses the next rung."""


class CECInapplicable(VerificationError):
    """CEC requested for a slot it cannot check (sequential — no register mapping)."""


class SlotUnverified(VerificationError):
    """The slot has no frozen verification; inserts are refused until one is frozen."""


class ProofFailed(VerificationFailed):
    """Lean tier: the candidate's proof does not build (Lean log attached)."""


class ProofRejected(VerificationFailed):
    """Lean tier: the proof built but does not establish the spec, or uses disallowed axioms."""


class TestbenchDisagrees(VerificationFailed):
    """Contract slots: the proof passed, but the slot's own testbench fails the design or one of its checks. The proof
    covers every environment and the testbench samples some, so this points at the spec, the translation or the
    testbench, not at the design; the design is rejected and the disagreement is logged as such."""


class SpecRejected(VerificationError):
    """Lean tier: a spec layer's `equiv` proof does not build or does not establish equivalence to Spec."""


def timeout_options_message(budget_s: float) -> str:
    return (f"CEC timed out after {budget_s:g} s. "
            f"Options: --budget <t> | --auto (Tier-1 sim harness, S3) | --stimulus <file> (S3)")


def detect_class(ir: Any) -> str:
    """``"combinational"`` or ``"sequential"`` — by presence of register signals.

    Registers created via ``SpireIR.reg(...)`` carry ``kind == "reg"``. A module with a clock port
    but no registers is still combinational for verification purposes.
    """
    if hasattr(ir, "definitions"):
        ir.collect_signals()
        return "sequential" if any(body._clocked_internals() for body in ir.definitions()) else "combinational"
    signals = list(getattr(ir, "_signals", [])) + list(getattr(ir, "_ports", []))
    return "sequential" if any(getattr(s, "kind", None) == "reg" for s in signals) else "combinational"


def default_verification(circuit_class: str) -> Optional[Dict[str, Any]]:
    """The verification a slot gets at registration: combinational → Tier-0 CEC; sequential → none
    (unverified until a sim-tier verification is frozen — S3)."""
    if circuit_class == "combinational":
        return {"schema": VERIFICATION_SCHEMA, "method": "cec", "spec": "golden",
                "budget_s": DEFAULT_CEC_BUDGET_S}
    return None


def freeze_cec_verification(spec_key: str, *, budget_s: float = DEFAULT_CEC_BUDGET_S,
                            settings: Optional[Dict[str, Any]] = None, db: Any = None) -> Dict[str, Any]:
    """Set Tier-0 CEC as a slot's oracle, with its budget (a CEC slot's budget may be set again; another frozen
    method is immutable). `settings`: the slot's cost settings (`verify_sim.cost_settings`, spec `golden`), kept
    in the record; without them the record keeps the ones it has."""
    from spire.design_db.store import DesignDB, DesignDBError
    from spire.design_db.verify_sim import COST_SETTINGS, golden_settings_entries
    d = DesignDB.open(db)
    slot = d.slot_dir(spec_key)
    spec = d.read_json(slot / "spec.json", None)
    if spec is None:
        raise DesignDBError(f"unknown slot {spec_key[:12]}… — register it first")
    if spec.get("class") == "sequential":
        raise DesignDBError("CEC is inapplicable to sequential slots (no register mapping) — "
                            "options: --auto | --stimulus <file>")
    existing = read_verification(d, spec_key)
    if existing is not None and existing.get("method", "cec") != "cec":
        raise DesignDBError("slot has a frozen verification (immutable) — CEC cannot replace it")
    kept = {k: existing[k] for k in COST_SETTINGS if k in (existing or {})}      # the budget set again: they stay
    verification = {"schema": VERIFICATION_SCHEMA, "method": "cec", "spec": "golden",
                    **(kept if settings is None else golden_settings_entries(d, spec_key, settings)),
                    "budget_s": float(budget_s)}
    d.write_json(slot / "verification.json", verification)
    return verification


def current_record(record: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A verification record in the current form (`method` of METHODS, `spec` of SPECS), or None for None. A record
    that has `spec` is returned as it is; an older one is returned as a copy in the current form, the file untouched
    (a frozen record is immutable).

    DEPRECATED: records without `spec` (schema 1, written before the two fields existed). There the spec was implicit:
    method `testbench` was simulation against a contract, and method `lean` with a `statement` was a proof against a
    contract; every other record was against the golden. They are still read, through this function only, so that the
    DBs of earlier runs stay usable; nothing writes them any more. Do not add readers of the old form."""
    if record is None or "spec" in record:
        return record
    warnings.warn("verification record without `spec` (schema 1): read in the deprecated form", DeprecationWarning,
                  stacklevel=2)
    out = dict(record)
    if out.get("method") == "testbench":                             # deprecated name of sim + contract
        out["method"], out["spec"] = "sim", "contract"
    elif out.get("method") == "lean" and out.get("statement"):       # deprecated marker of lean + contract
        out["spec"] = "contract"
    else:
        out["spec"] = "golden"
    return out


def read_verification(d: Any, spec_key: str, default: Any = None) -> Any:
    """The frozen verification of a slot of the DesignDB `d` in the current form (`current_record`), or `default` when
    the slot has none. The one way to read `verification.json`."""
    return current_record(d.read_json(d.slot_dir(spec_key) / "verification.json", None)) or default


def is_contract(record: Optional[Dict[str, Any]]) -> bool:
    """The slot judges designs against a contract (its folder's task), not against the golden."""
    return (current_record(record) or {}).get("spec") == "contract"


def starting_point_admitted(record: Optional[Dict[str, Any]]) -> bool:
    """False for a contract slot that was frozen with a starting point that does not meet its contract (the
    folder's `starting_point_admitted: false`, recorded as `starting_point.admitted`). Such a starting point gives
    the slot its key, ports and files, but it is not a design of the slot: it is never seeded, and the slot holds
    no design until one is admitted through the gate. True for every other record."""
    return ((current_record(record) or {}).get("starting_point") or {}).get("admitted", True) is not False


# --- Tier-0 CEC -----------------------------------------------------------------------------


def _synth_to_blif(src: Path, out_blif: Path, cwd: Path, budget_s: float) -> None:
    """Synthesize one Verilog file to flattened BLIF (mirrors rtlscout ``_synth_to_blif``)."""
    from spire.design_db._yosys import run_yosys
    cmds = [
        f"read_verilog -sv {src}",
        "hierarchy -auto-top",
        "proc", "opt", "techmap", "opt",
        "synth -flatten",
        "async2sync", "dffunmap",
        "clean -purge",
        f"write_blif {out_blif}",
    ]
    try:
        proc = run_yosys(cmds, cwd, timeout_s=budget_s)
    except subprocess.TimeoutExpired:
        raise CECTimeout(timeout_options_message(budget_s)) from None
    if proc.returncode != 0 or not out_blif.exists():
        tail = (proc.stdout + proc.stderr)[-800:]
        raise VerificationError(f"yosys synth failed for {Path(src).name}:\n{tail}")


def cec_check(design_v: Path, golden_v: Path, workdir: Path, *,
              budget_s: float = DEFAULT_CEC_BUDGET_S) -> None:
    """Combinational equivalence of ``design_v`` vs ``golden_v``; raises on any non-PASS outcome.

    Flattened BLIFs (pyosys in a child) compared by ``yosys-abc cec``, which pairs ports BY NAME. Both
    tools come from the pyosys wheel (``spire._eda_tools``), so every launch option runs the same engine;
    there is deliberately no weaker fallback.

    Raises ``VerificationFailed`` (not equivalent), ``CECTimeout`` (budget exceeded — options
    message included), or ``VerificationError`` (tooling problems).
    """
    from spire._eda_tools import find_yosys_abc
    abc = find_yosys_abc()
    if abc is None:
        raise VerificationError("yosys-abc not found in the pyosys wheel — CEC unavailable")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    design_v, golden_v = Path(design_v).resolve(), Path(golden_v).resolve()
    design_blif = workdir / "design.blif"
    golden_blif = workdir / "golden.blif"
    _synth_to_blif(design_v, design_blif, workdir, budget_s)
    _synth_to_blif(golden_v, golden_blif, workdir, budget_s)
    try:
        proc = subprocess.run([abc, "-c", f"cec {golden_blif} {design_blif}; print_stats -S;"],
                              cwd=str(workdir), capture_output=True, text=True, timeout=budget_s)
    except subprocess.TimeoutExpired:
        raise CECTimeout(timeout_options_message(budget_s)) from None
    out = proc.stdout + proc.stderr
    upper = out.upper()
    # Order matters: "NOT EQUIVALENT" must never be misread as the equivalent case.
    if "NOT EQUIVALENT" in upper:
        raise VerificationFailed("candidate is NOT equivalent to the slot golden (CEC)\n" + out[-600:])
    if "EQUIVALENT" in upper:
        return
    raise VerificationError("could not parse yosys-abc cec verdict:\n" + out[-600:])
