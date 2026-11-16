"""``admit`` — the design-DB half of ``VerifiedComponent.build()``: register the golden, make sure the slot has an
oracle, gate the design. Spire constructs graphs; this module verifies and stores them.

One slot per spec: ``model_net`` (the golden) keys the slot, ``impl_net`` (the implementation) is the design that
goes through the gate. The oracle is chosen once, on first use, and only where the DB itself refuses to choose
(fail-and-choose): a proof selects the Lean tier, ``tier="sim"`` the auto simulation harness for sequential slots;
combinational slots keep the CEC default written at registration.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from spire.design_db.insert import check_design, insert_design
from spire.design_db.keys import golden_and_key
from spire.design_db.store import DesignDB, DesignDBError, register_slot
from spire.design_db.verify import read_verification
from spire.design_db.verify_lean import freeze_lean_verification
from spire.design_db.verify_sim import freeze_sim_verification

#: ``proof=NO_PROOF``: the caller has no notion of a proof (CEC / sim slots). ``proof=None``: Lean tier, no proof yet.
NO_PROOF: Any = object()


@dataclass(frozen=True)
class AdmitResult:
    spec_key: str
    slot_name: str
    design_id: Optional[str] = None      # None: registered only (verify=False)
    deduped: Optional[bool] = None
    method: Optional[str] = None         # the oracle the design passed: "cec" | "sim" | "lean"


def ensure_verification(spec_key: str, *, lean: bool = False, tier: Optional[str] = None,
                  db: Optional[str | Path] = None) -> Optional[str]:
    """The slot's verification method, freezing one first where the slot has none and the caller chose.

    ``lean=True``: the slot must be Lean-gated — freeze the Lean oracle on a fresh slot or over the CEC default (the
    one switch the DB allows); a slot frozen with another method raises. Otherwise ``tier="sim"`` freezes the
    Tier-1 auto harness on a slot without an oracle (sequential slots). Returns the method, or None when the slot
    still has none (``insert_design`` then raises ``SlotUnverified`` with the CLI hint).
    """
    d = DesignDB.open(db)
    method = read_verification(d, spec_key, {}).get("method")
    if lean:
        if method not in (None, "cec", "lean"):
            raise DesignDBError(f"slot {spec_key[:12]}… is frozen with {method!r}; a Lean proof cannot be used")
        if method != "lean":
            freeze_lean_verification(spec_key, db=db)
        return "lean"
    if method is None and tier == "sim":
        freeze_sim_verification(spec_key, db=db)
        return "sim"
    return method


def _proof_missing(proof: Any) -> bool:
    return proof is None or ("\n" not in str(proof) and not Path(proof).exists())


def admit(model_net: Any, impl_net: Any, *, name: Optional[str] = None, name_prefix: str = "design",
          proof: Any = NO_PROOF, tier: Optional[str] = None, verify: bool = True, source: str = "build",
          budget_s: Optional[float] = None, workspace: Optional[str | Path] = None,
          provenance: Optional[Dict[str, Any]] = None, db: Optional[str | Path] = None) -> AdmitResult:
    """Register ``model_net`` as a slot golden and, with ``verify``, gate ``impl_net`` into that slot.

    ``name`` is the manifest name (a permanent binding); default ``<name_prefix>:<key10>``. ``proof`` is the Lean
    proof (path or text) for ``impl_net``; ``None`` means "Lean, no proof yet": the proof workspace is written to
    ``workspace`` and ``VerificationFailed`` names the file to write. Raises the gate's own errors; a rejected design
    leaves nothing behind. A structurally known design is a dedup hit — the gate does not run again.
    """
    _verilog, _ports, key = golden_and_key(model_net)
    slot_name = name or f"{name_prefix}:{key[:10]}"
    register_slot(model_net, db=db, name=slot_name)
    if not verify:
        return AdmitResult(key, slot_name)
    method = ensure_verification(key, lean=proof is not NO_PROOF, tier=tier, db=db)
    if proof is not NO_PROOF and _proof_missing(proof):
        check_design(key, impl_net, db=db, workdir=Path(workspace or f"lean_ws_{key[:10]}"))   # raises, names the file
    res = insert_design(key, impl_net, source=source, db=db, budget_s=budget_s,
                        proof=None if proof is NO_PROOF else proof, provenance=provenance)
    return AdmitResult(key, slot_name, res.design_id, res.deduped, method)
