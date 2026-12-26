"""Replay the complete array theorem using the same checker as OptiLean."""
from pathlib import Path

from spire.design_db.lean.proof_check import check_proof
from leaves import PROOF

root = Path(__file__).resolve().parent
work = root / "build/check"
work.mkdir(parents=True, exist_ok=True)
sources = [PROOF / "slot" / f"{m}.lean" for m in ("Interface", "Spec", "SpireSemantics")]
sources += [PROOF / "array" / f"{m}.lean" for m in ("ArrayCompose", "CoreSpec", "CoreInterface", "AccelCredit")]
sources += [root / "build/MeshIO.lean", root / "build/Kernel.lean", root / "Claim.lean"]
evidence = check_proof(solution=root, solution_module="Correct", theorem="fullArray", statement="MeshProof.Claim",
                       circuit_module="Claim", challenge_files={p.name: p.read_text() for p in sources},
                       workdir=work, toolchain=(root / "lean-toolchain").read_text().strip(),
                       build_budget_s=1200, sandbox=False)
(work / "report.txt").write_text(evidence["log"])
print("\n".join(evidence["log"].splitlines()[-3:]))
