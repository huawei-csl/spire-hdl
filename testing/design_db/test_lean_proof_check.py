"""The hardened Lean gate (`spire.design_db.lean.proof_check`): proof files written to deceive are refused.

Four of the five attacks of `metadocuments/lean_gate_hardening/tests` on a small bitwise slot, whose honest proof is
`bv_decide` on the whole design, so the checker has to admit certificates and still reject these:

    A  a `macro_rules` in the proof file rewrites the gate's statement before Lean elaborates it
    C  a theorem added by `addDecl` under `debug.skipKernelTC`, which the kernel never checked
    D  an axiom written by hand in the shape of a `bv_decide` certificate, for a satisfiable formula
    E  the proof file defines its own function under the certificate checker's name and states such an axiom

The fifth (a high-priority `OfNat` instance that changes what a numeral in the statement means) needs a statement
with a numeral in it, which this slot has not; it is a contract slot's `Spec.Correct <bound> …`.

A, D and E pass the older in-process check (`bridge.check_theorems`), C passes it too; all four are rejected here.

"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from spire.design_db import DesignDB, ProofRejected, VerificationFailed, check_design, freeze_lean_verification, \
    insert_design, register_slot
from spire.design_db.cli import main as cli
from spire.design_db.lean.bridge import design_modules
from spire.design_db.store import DesignDBError
from spire.design_db.verify import read_verification
from spire.design_db.verify_lean import proof_check

pytestmark = pytest.mark.lean
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def frozen_slot(db: Path, **freeze) -> dict:
    """A frozen bitwise slot in `db`, the alternative design's file, and the candidate's module names. `freeze`:
    arguments of the freeze, e.g. `proof_check="basic"`."""
    from lean_matmul_helper import bits_components
    db.mkdir(parents=True, exist_ok=True)
    golden, _alt = bits_components()
    key = register_slot(golden, db=db, name='bits')
    freeze_lean_verification(key, db=db, **freeze)
    alt_py = db / 'alt.py'
    alt_py.write_text(f'import sys\nsys.path.insert(0, {str(HERE)!r})\n'
                      'from lean_matmul_helper import bits_components\n'
                      'def build():\n    return bits_components()[1]\n')
    with pytest.raises(VerificationFailed, match='no proof given') as e:
        check_design(key, alt_py, workdir=db / 'ws', db=db)
    h = re.search(r'D([0-9a-f]{10})_Proof', str(e.value)).group(1)
    circuit, proof = design_modules(h)
    return {'db': db, 'key': key, 'py': alt_py, 'circuit': circuit, 'proof': proof}


@pytest.fixture(scope='module')
def slot(tmp_path_factory):
    return frozen_slot(tmp_path_factory.mktemp('proof_db'))


def honest(slot) -> str:
    return (f"import {slot['circuit']}\nimport Spec\nimport Std.Tactic\nopen SpireSemantics Interface\n"
            f"namespace {slot['proof']}\ntheorem implements : Spec.Correct {slot['circuit']}.eval := by\n  intro i\n"
            f"  apply Outputs.ext <;> (simp only [{slot['circuit']}.eval, GoldenCircuit.eval, bitAnd, bitOr, bitXor,"
            f" bitNot]; bv_decide)\nend {slot['proof']}\n")


def fake_a(slot) -> str:
    return (f"import {slot['circuit']}\nimport Spec\nmacro_rules\n  | `(Spec.Correct $_) => `(True)\n"
            f"namespace {slot['proof']}\ntheorem implements : Spec.Correct {slot['circuit']}.eval := trivial\n"
            f"end {slot['proof']}\n")


def fake_c(slot) -> str:
    return (f"import Lean\nimport {slot['circuit']}\nimport Spec\n"
            "open Lean Elab Command Term Meta in\nset_option debug.skipKernelTC true in\nrun_cmd do\n"
            "  let ty ← liftTermElabM do\n"
            f"    let e ← elabType (← `(Spec.Correct {slot['circuit']}.eval))\n"
            "    instantiateMVars e\n"
            "  liftCoreM <| addDecl <| Declaration.thmDecl\n"
            f"    {{ name := `{slot['proof']}.implements, levelParams := [], type := ty,"
            " value := mkConst ``True.intro }\n")


def fake_d(slot) -> str:
    return (f"import Std.Tactic.BVDecide\nimport {slot['circuit']}\nimport Spec\nopen Std.Tactic.BVDecide\n"
            f"namespace {slot['proof']}\n"
            "-- an axiom written by hand in the shape of a SAT certificate, for a formula that is satisfiable\n"
            "axiom cert : Reflect.verifyBVExpr (.const true) \"\" = true\n"
            "theorem boom : False := by\n"
            "  have h := Reflect.unsat_of_verifyBVExpr_eq_true _ _ cert\n"
            "  have := h (.leaf { bv := 0#1 })\n"
            "  simp [BVLogicalExpr.eval, BoolExpr.eval] at this\n"
            f"theorem implements : Spec.Correct {slot['circuit']}.eval := boom.elim\nend {slot['proof']}\n")


def fake_e(slot) -> str:
    return (f"import {slot['circuit']}\nimport Spec\n"
            "namespace Std.Tactic.BVDecide.Reflect\n"
            "def verifyBVExpr (e : Bool) (_c : String) : Bool := e\n"
            "end Std.Tactic.BVDecide.Reflect\n"
            f"namespace {slot['proof']}\nopen Std.Tactic.BVDecide\n"
            "axiom cert : Reflect.verifyBVExpr false \"\" = true\n"
            "theorem boom : False := by\n  have h := cert\n  simp [Reflect.verifyBVExpr] at h\n"
            f"theorem implements : Spec.Correct {slot['circuit']}.eval := boom.elim\nend {slot['proof']}\n")


def test_policy(slot):
    v = read_verification(DesignDB.open(slot['db']), slot['key'], {})
    assert v['proof_check'] == 'strict'
    assert proof_check({}) == 'basic'
    assert proof_check({'judge': 'export+kernel'}) == 'strict'
    assert proof_check({'judge': 'none'}) == 'basic'
    with pytest.raises(DesignDBError):
        proof_check({'proof_check': 'unknown'})
    with pytest.raises(DesignDBError, match='requires Lean'):
        proof_check({'proof_check': 'strict', 'toolchain': 'leanprover/lean4:v4.33.1'})


def test_honest_whole_design_sat_proof_is_admitted(slot):
    r = insert_design(slot['key'], slot['py'], source='agent:rtl-lean-proof', proof=honest(slot), db=slot['db'])
    entry = DesignDB.open(slot['db']).slot_dir(slot['key']) / 'designs' / r.design_id
    rec = json.loads((entry / 'lean' / 'axioms.json').read_text())
    axioms = rec[f"{slot['proof']}.implements"]
    assert any('bv_decide' in a for a in axioms), axioms
    assert json.loads((entry / 'provenance.json').read_text())['verification']['proof_check'] == 'strict'
    assert json.loads((entry / 'provenance.json').read_text())['verification']['proof_sandbox'] is True


@pytest.mark.parametrize('attack,proof_text,reason', [
    ('A: a macro rewrites the statement', fake_a, 'statement'),
    ('C: a theorem the kernel never checked', fake_c, '.'),
    ('D: a hand-written certificate axiom', fake_d, 'certificate|not allowed'),
    ('E: the checker redefined under its own name', fake_e, 'certificate|not allowed|statement'),
])
def test_dishonest_proofs_are_rejected(slot, attack, proof_text, reason):
    with pytest.raises(ProofRejected, match=reason):
        check_design(slot['key'], slot['py'], proof=proof_text(slot), db=slot['db'])


def test_basic_slot(tmp_path):
    s = frozen_slot(tmp_path / 'basic', proof_check='basic')
    r = insert_design(s['key'], s['py'], source='agent', proof=honest(s), db=s['db'])
    entry = DesignDB.open(s['db']).slot_dir(s['key']) / 'designs' / r.design_id
    assert json.loads((entry / 'provenance.json').read_text())['verification']['proof_check'] == 'basic'
    assert json.loads((entry / 'provenance.json').read_text())['verification']['proof_sandbox'] is False


def test_proof_check_requires_a_submitted_proof(slot, capsys):
    for mode in ('--cec', '--auto', '--lean-sat'):
        assert cli(['db', 'set-verification', '--db', str(slot['db']), '--slot', 'bits', mode,
                    '--proof-check', 'basic']) == 1
        assert '--proof-check only applies to --lean' in capsys.readouterr().err


def test_strict_can_run_in_disposable_container(slot, monkeypatch):
    from spire.design_db.lean import proof_check as checker
    monkeypatch.setattr(checker, 'find_bwrap', lambda: pytest.fail('nested sandbox'))
    with pytest.raises(ProofRejected):
        check_design(slot['key'], slot['py'], proof=fake_a(slot), db=slot['db'], sandbox=False)


def test_missing_sandbox_never_downgrades(monkeypatch):
    from spire.design_db.lean import proof_check as checker
    monkeypatch.setattr(checker.shutil, 'which', lambda name: None)
    with pytest.raises(DesignDBError, match='bwrap'):
        checker.require_sandbox()


def test_old_slot_uses_its_own_toolchain(tmp_path, monkeypatch):
    from spire.design_db.lean import bridge
    import os
    home = Path(os.environ.get('ELAN_HOME', Path.home() / '.elan'))
    if not (home / 'toolchains/leanprover--lean4---v4.33.1').exists():
        pytest.skip('older toolchain not installed')
    with monkeypatch.context() as patch:
        patch.setattr(bridge, 'LEAN_TOOLCHAIN', 'leanprover/lean4:v4.33.1')
        s = frozen_slot(tmp_path / 'legacy', proof_check='basic')
    db = DesignDB.open(s['db'])
    record = read_verification(db, s['key'])
    del record['proof_check']
    db.write_json(db.slot_dir(s['key']) / 'verification.json', record)
    ws = tmp_path / 'recheck'
    check_design(s['key'], s['py'], proof=honest(s), db=s['db'], workdir=ws)
    assert (ws / 'lean-toolchain').read_text().strip() == record['toolchain']
