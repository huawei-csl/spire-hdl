"""design_db Lean tier, contract slots: `set-verification --lean --from FOLDER` registers a slot from a benchmark
folder and freezes the folder's own spec instead of golden equivalence. Here, over the clocked MAC of
lean_matmul_helper: "a cycle with clear high leaves y = 0 in the next cycle". The starting point's proof is checked
at freeze and on explicit verification; the retimed MAC, which is not trace-equivalent to the golden, is admitted because it meets the
contract. Variants: a bound the design declares in its statement (C2-like), and the circuit's register bits
(C3-like, state addressing). After the proof the gate runs the slot's testbench (TB below). Requires `lake` (marked
`lean`, CI deselects it) and `verilator`."""
from __future__ import annotations
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

from spire.design_db import (DesignDB, ProofFailed, VerificationFailed, check_design, cost_design,
                             freeze_lean_contract, insert_design, pick_design, seed_original)
from spire.design_db import TestbenchDisagrees as Disagrees   # a `Test…` name would be collected by pytest
from spire.design_db.cli import main as cli
from spire.design_db.lean.bridge import design_modules
from spire.design_db.store import DesignDBError

pytestmark = [pytest.mark.lean,  # needs lake: CI runs `pytest -m "not lean"`; run locally with `pytest -m lean`
              pytest.mark.skipif(shutil.which('verilator') is None, reason='contract slots run their testbench')]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mac_contract_helper import COPIED, design_text  # noqa: E402

SPEC = '''import SpireSemantics
import Interface
open SpireSemantics Interface
namespace Spec
/-- A cycle with `clear` high leaves `y = 0` in the next cycle, from any state and for any inputs. -/
def Correct {σ : Type} (m : Machine Inputs Outputs σ) : Prop :=
  ∀ s i j, i.clear = 1#1 → (m.out (m.next s i) j).y = 0#24
end Spec
'''

GOLDEN_PROOF = '''import GoldenCircuit
import Spec
import Std.Tactic.BVDecide
open SpireSemantics Interface
namespace GoldenCircuitProof
theorem clear_empties (s : GoldenCircuit.State) (i j : Inputs) (h : i.clear = 1#1) :
    (GoldenCircuit.out (GoldenCircuit.next s i) j).y = 0#24 := by
  simp only [GoldenCircuit.out, GoldenCircuit.next]
  spire_unfold
  bv_decide
theorem implements : Spec.Correct GoldenCircuit.machine := fun s i j h => clear_empties s i j h
end GoldenCircuitProof
'''

FALSE_PROOF = GOLDEN_PROOF.replace('theorem implements', 'axiom fake : False\ntheorem implements').replace(
    'fun s i j h => clear_empties s i j h', 'False.elim fake')

# C2-like: the statement carries a bound the design declares (WORST_CYCLES); the contract needs at least one cycle
SPEC_BOUND = '''import SpireSemantics
import Interface
open SpireSemantics Interface
namespace Spec
/-- Declared bound `B`, at least one cycle: a cycle with `clear` high leaves `y = 0` in the next one. -/
def Correct {σ : Type} (B : Nat) (m : Machine Inputs Outputs σ) : Prop :=
  1 ≤ B ∧ ∀ s i j, i.clear = 1#1 → (m.out (m.next s i) j).y = 0#24
end Spec
'''

GOLDEN_PROOF_BOUND = GOLDEN_PROOF.replace(
    'theorem implements : Spec.Correct GoldenCircuit.machine := fun s i j h => clear_empties s i j h',
    'theorem implements : Spec.Correct 13 GoldenCircuit.machine := ⟨by decide, fun s i j h => clear_empties s i j h⟩')
SYSTEM = {'bound': 100, 'slope': 3, 'cap': 20, 'area': {'aig': 1000}}          # `swacp`: the rest of a system

# C3-like: the spec names the circuit's register bits, which only a state-addressed translation provides
SPEC_BITS = '''import SpireSemantics
import Interface
open SpireSemantics Interface
namespace Spec
/-- The circuit has register bits, and a bit index past them leaves the state unchanged. -/
def Correct {σ : Type} (_m : Machine Inputs Outputs σ) (n : Nat) (flipBit : σ → Nat → σ) : Prop :=
  0 < n ∧ ∀ s, flipBit s n = s
end Spec
'''

GOLDEN_PROOF_BITS = '''import GoldenCircuit
import Spec
open SpireSemantics Interface
namespace GoldenCircuitProof
theorem implements : Spec.Correct GoldenCircuit.machine GoldenCircuit.stateBits GoldenCircuit.flipBit :=
  ⟨by simp [GoldenCircuit.stateBits], fun s => by simp [GoldenCircuit.flipBit, GoldenCircuit.stateBits]⟩
end GoldenCircuitProof
'''



def make_folder(root: Path, *, spec: str = SPEC, proof: str = GOLDEN_PROOF,
                theorem: str = 'GoldenCircuitProof.implements : Spec.Correct GoldenCircuit.machine',
                statement: str | None = None, state_addressing: bool | None = None,
                checks: list | None = None, objective: str | None = None,
                keep_registers: bool | None = None, delay_limit: int | None = None,
                objective_constants: dict | None = None, params: dict | None = None,
                rtlscout_metric: dict | None = None, admitted: object = None, proof_check: object = None) -> Path:
    """A benchmark folder as `gen_benchmarks.py` writes one, reduced to what the freeze reads. `admitted`: the
    folder's `starting_point_admitted` (None: not set); `theorem=None`: no starting-point theorem; `proof_check`: the
    folder's `lean.proof_check` (None: not set)."""
    (root / 'lean' / 'slot').mkdir(parents=True); (root / 'context').mkdir()
    lean = {'dir': 'lean/slot', **({} if theorem is None else {'starting_point_proof': {'theorem': theorem}})}
    if statement is not None:
        lean['statement'] = statement
    if state_addressing is not None:
        lean['state_addressing'] = state_addressing
    if checks is not None:
        lean['testbench_checks'] = checks
    if objective is not None:
        lean['objective'] = objective
    if keep_registers is not None:
        lean['keep_registers'] = keep_registers
    if delay_limit is not None:
        lean['delay_limit'] = delay_limit
    if objective_constants is not None:
        lean['objective_constants'] = objective_constants
    if proof_check is not None:
        lean['proof_check'] = proof_check
    meta = {'name': root.name, 'lean': lean, **({} if params is None else {'slot_params': params}),
            **({} if rtlscout_metric is None else {'rtlscout_metric': rtlscout_metric}),
            **({} if admitted is None else {'starting_point_admitted': admitted})}
    (root / 'metadata.json').write_text(json.dumps(meta, indent=2))
    (root / 'lean' / 'slot' / 'Spec.lean').write_text(spec)
    (root / 'lean' / 'slot' / 'GoldenCircuitProof.lean').write_text(proof)
    (root / 'context' / 'starting_point.py').write_text(design_text('golden'))
    for name, text in COPIED.items():
        (root / name).write_text(text)
    return root


def candidate_proof(circuit: str, proof: str, bound: int | None = None) -> str:
    """The contract for a candidate; it imports the starting point's proof to show the module is in the workspace.
    `bound`: the C2-like spec, with the design's declared WORST_CYCLES."""
    head = (f'theorem implements : Spec.Correct {circuit}.machine := by\n' if bound is None else
            f'theorem implements : Spec.Correct {bound} {circuit}.machine := by\n  refine ⟨by decide, ?_⟩\n')
    return f'''import {circuit}
import Spec
import GoldenCircuitProof
import Std.Tactic.BVDecide
open SpireSemantics Interface
namespace {proof}
{head}  intro s i j h
  simp only [{circuit}.machine, {circuit}.out, {circuit}.next]
  spire_unfold
  bv_decide
end {proof}
'''


# The golden MAC with its accumulator in a register without reset: clear makes y = 0 whatever the register held, so
# the contract holds for every start value. A resettable valid bit keeps the slot’s reset interface.
NO_RESET = '''from spire import Bool, Component, IORecord, Input, Output, Register, SInt
from spire.expr import mux


class NoReset(Component):
    def __init__(self):
        self.io = IORecord(a=Input(SInt(8)), b=Input(SInt(8)), en=Input(Bool()), clear=Input(Bool()),
                           y=Output(SInt(24)))
        self.elaborate()

    def elaborate(self):
        valid = Register(Bool(), init=0)
        valid <<= 1
        acc = Register(SInt(24), name="acc", reset=False)
        acc <<= mux(self.io.clear, 0, mux(self.io.en, acc + self.io.a * self.io.b, acc))
        self.io.y <<= mux(valid, acc, 0)


def build():
    return NoReset().to_ir("mac")
'''


def no_reset_proof(circuit: str, proof: str) -> str:
    """The contract for every start value `u` of the registers without reset."""
    return f'''import {circuit}
import Spec
import Std.Tactic.BVDecide
open SpireSemantics Interface
namespace {proof}
theorem implements : ∀ u : {circuit}.Unreset, Spec.Correct ({circuit}.machineFrom u) := by
  intro u s i j h
  simp only [{circuit}.machineFrom, {circuit}.out, {circuit}.next]
  spire_unfold
  bv_decide
end {proof}
'''


def slots(db: Path) -> list:
    return sorted(p.parent for p in (Path(db) / 'v1').glob('*/verification.json'))


def provenance(slot: Path, design_id: str) -> dict:
    return json.loads((slot / 'designs' / design_id / 'provenance.json').read_text())['verification']


def metrics(slot: Path, design_id: str) -> dict:
    return json.loads((slot / 'designs' / design_id / 'metrics.json').read_text())


def test_contract_slot_from_a_folder(tmp_path):
    folder = make_folder(tmp_path / 'mac_clear'); db = tmp_path / 'db'
    assert cli(['db', 'set-verification', '--db', str(db), '--lean', '--from', str(folder), '--check']) == 0
    assert slots(db) == []                                                # dry run: checked, nothing written
    assert cli(['db', 'set-verification', '--db', str(db), '--lean', '--from', str(folder)]) == 0
    [slot] = slots(db)
    lean = slot / 'lean'
    assert (lean / 'Spec.lean').read_text() == SPEC and (lean / 'GoldenCircuitProof.lean').read_text() == GOLDEN_PROOF
    record = json.loads((lean / 'GoldenCircuitProof.json').read_text())
    assert record['proof_check'] == 'strict'
    assert record['statement'] == 'Spec.Correct GoldenCircuit.machine'
    assert any('bv_decide' in a for a in record['axioms']['GoldenCircuitProof.implements'])
    assert (lean / 'build' / 'lib' / 'lean' / 'GoldenCircuitProof.olean').exists()   # kept as compiled, for the gate
    assert all((slot / n).read_text() == t for n, t in COPIED.items())
    assert (slot / 'starting_point.py').read_text() == design_text('golden')
    v = json.loads((slot / 'verification.json').read_text())
    assert (v['method'], v['spec']) == ('lean', 'contract')                 # a proof, against the contract
    assert v['state_addressing'] is False and v['source']['folder'] == str(folder.resolve())
    assert set(v['source']['files_sha']) == set(COPIED) and v['golden_proof_sha']
    assert v['statement'] == 'Spec.Correct <Circuit>.machine'             # the default shape
    assert v['objective'] is None and v['keep_registers'] is False
    assert v['proof_check'] == 'strict'
    [seed] = (slot / 'designs').glob('original:*')                        # the golden, its evidence the proof's axioms
    assert provenance(slot, seed.name)['proof'].startswith('slot lean/GoldenCircuitProof.lean')
    assert 'GoldenCircuitProof.implements' in json.loads((seed / 'lean' / 'axioms.json').read_text())
    assert not list((seed / 'lean').glob('*.lean'))
    assert cli(['db', 'set-verification', '--db', str(db), '--lean', '--from', str(folder)]) == 1   # immutable

    key = slot.name
    retimed = tmp_path / 'retimed.py'; retimed.write_text(design_text('retimed'))
    with pytest.raises(VerificationFailed, match=r'Spec\.Correct D[0-9a-f]{10}_Circuit\.machine') as e:
        check_design(key, retimed, workdir=tmp_path / 'ws', db=db)
    assert (tmp_path / 'ws' / 'GoldenCircuitProof.lean').exists()       # the starting point's lemmas are importable
    assert 'stateBits' not in next((tmp_path / 'ws').glob('D*_Circuit.lean')).read_text()   # no flag, no bits
    circuit, proof = design_modules(re.search(r'D([0-9a-f]{10})_Proof', str(e.value)).group(1))
    r = insert_design(key, retimed, source='agent:rtl-lean-proof', proof=candidate_proof(circuit, proof), db=db)
    assert not r.deduped                                                  # not trace-equivalent, but meets the contract
    log = (slot / 'designs' / r.design_id / 'lean' / 'build.log').read_text()
    assert f'Built {proof}' in log and 'Built GoldenCircuitProof' not in log   # the frozen files are not compiled again
    tb = metrics(slot, r.design_id)['testbench']                          # the testbench ran after the proof
    assert (tb['cycles'], tb['runs'], tb['cycles_mean'], tb['cycles_max'], tb['checks']) == (30, 4, 7.5, 9, {})
    assert metrics(slot, seed.name)['testbench']['cycles'] == 30          # and on the golden at seeding
    assert 'worst_cycles' not in metrics(slot, r.design_id)              # no declared bound, no warp


@pytest.mark.parametrize('proof, match', [
    (GOLDEN_PROOF.replace('theorem implements : Spec.Correct',
                          'theorem implements : True := trivial\ntheorem unused : Spec.Correct'),
     'checker refuses'),
    (GOLDEN_PROOF.replace('fun s i j h => clear_empties s i j h', 'by sorry'), 'sorryAx'),
    (FALSE_PROOF, 'axiom GoldenCircuitProof.fake is not allowed'),
], ids=['other-statement', 'sorry', 'false-axiom'])
def test_a_wrong_starting_point_proof_writes_nothing(tmp_path, proof, match):
    folder = make_folder(tmp_path / 'f', proof=proof)
    with pytest.raises(DesignDBError, match=match):
        freeze_lean_contract(folder, db=tmp_path / 'db')
    assert slots(tmp_path / 'db') == [] and not list((tmp_path / 'db' / 'v1').glob('*/lean'))


def test_verify_golden_rechecks_source(tmp_path, monkeypatch, capsys):
    db = tmp_path / 'db'
    key = freeze_lean_contract(make_folder(tmp_path / 'f'), db=db)['spec_key']
    slot = db / 'v1' / key
    monkeypatch.setenv('SPIRE_PROOF_SANDBOX', '0')
    args = ['db', 'verify', '--golden', '--slot', key, '--db', str(db)]
    assert cli(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['proof_check'] == 'strict' and result['testbench']['cycles'] == 30

    # The compiled module and the saved verdict still agree with the original proof.
    proof = slot / 'lean' / 'GoldenCircuitProof.lean'
    proof.unlink()  # Frozen files are read-only.
    proof.write_text(FALSE_PROOF)
    assert cli(args) == 2
    assert 'axiom GoldenCircuitProof.fake is not allowed' in capsys.readouterr().err
    with pytest.raises(VerificationFailed, match='axiom GoldenCircuitProof.fake is not allowed'):
        seed_original(key, db=db, recheck_proof=True, sandbox=False)
    assert not list((slot / 'designs').iterdir())


def test_folder_proof_check(tmp_path):
    from spire.design_db.verify_lean import read_contract_folder
    assert read_contract_folder(make_folder(tmp_path / 'd'))['proof_check'] == 'strict'
    with pytest.raises(DesignDBError, match='lean.proof_check must be strict or basic'):
        freeze_lean_contract(make_folder(tmp_path / 'bad', proof_check='no'), db=tmp_path / 'db')
    v = freeze_lean_contract(make_folder(tmp_path / 'f', proof_check='basic'), db=tmp_path / 'db', dry_run=True)
    assert v['proof_check'] == 'basic'


def test_folder_checks_come_before_any_build(tmp_path):
    folder = make_folder(tmp_path / 'f', theorem='GoldenCircuitProof.golden : Spec.Correct GoldenCircuit.machine')
    with pytest.raises(DesignDBError, match='must read'):
        freeze_lean_contract(folder, db=tmp_path / 'db')
    folder = make_folder(tmp_path / 'g'); (folder / 'tb.sv').unlink()
    with pytest.raises(DesignDBError, match='missing tb.sv'):
        freeze_lean_contract(folder, db=tmp_path / 'db')
    assert cli(['db', 'set-verification', '--db', str(tmp_path / 'db'), '--from', str(tmp_path / 'g')]) == 1  # no lean
    with pytest.raises(DesignDBError, match='statement shape'):
        freeze_lean_contract(make_folder(tmp_path / 'h', statement='Spec.Correct <Circuit>.machine True'),
                             db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match="does not have the slot's shape"):     # the golden must fit the shape
        freeze_lean_contract(make_folder(tmp_path / 'i', statement='Spec.Correct <WORST_CYCLES> <Circuit>.machine'),
                             db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match='testbench_checks entry'):                 # -G overrides only
        freeze_lean_contract(make_folder(tmp_path / 'j', checks=[{'name': 'x', 'args': ['-CFLAGS=-O0']}]),
                             db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match='lean.objective must be one of'):
        freeze_lean_contract(make_folder(tmp_path / 'l', objective='edap'), db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match="'warp' needs the worst-case cycles"):           # no <WORST_CYCLES>
        freeze_lean_contract(make_folder(tmp_path / 'm', objective='warp'), db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match="'wacp' needs the worst-case cycles"):
        freeze_lean_contract(make_folder(tmp_path / 'n', objective='wacp'), db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match="lean.objective 'swacp' needs lean.objective_constants"):
        freeze_lean_contract(make_folder(tmp_path / 'q', objective='swacp'), db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match="lean.objective_constants is for the objectives .* not for 'wacp'"):
        freeze_lean_contract(make_folder(tmp_path / 'r', objective='wacp', objective_constants=SYSTEM),
                             db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match="'swacp' needs the worst-case cycles"):          # no <WORST_CYCLES>
        freeze_lean_contract(make_folder(tmp_path / 's', objective='swacp', objective_constants=SYSTEM),
                             db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match='lean.delay_limit must be a positive number'):
        freeze_lean_contract(make_folder(tmp_path / 'o', delay_limit=0), db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match="the starting point has delay 43, above the slot's delay limit 42"):
        freeze_lean_contract(make_folder(tmp_path / 'p', delay_limit=42), db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match=': rtlscout_metric must be an RTLScout cost'):
        freeze_lean_contract(make_folder(tmp_path / 'u', rtlscout_metric={'technology': 'asap7'}), db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match='must not set keep_registers: the measurement follows lean.keep_registers'):
        freeze_lean_contract(make_folder(tmp_path / 'v', rtlscout_metric={'name': 'area', 'keep_registers': True}),
                             db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match='not constants of the statement'):
        freeze_lean_contract(make_folder(tmp_path / 'k', checks=[{'name': 'x', 'args': [], 'max_cycles': '<B>'}]),
                             db=tmp_path / 'db')
    with pytest.raises(DesignDBError, match='slot_params must be an object'):
        freeze_lean_contract(make_folder(tmp_path / 't', params={'port_latency_max': 1.5}), db=tmp_path / 'db')


def test_slot_params_are_part_of_the_key(tmp_path):
    """`slot_params` of the metadata enters the key (the simulation arm's twin test has the cases): the same folder
    with a parameter is another slot, with its own name beside the first in one DB."""
    db = tmp_path / 'db'
    plain = freeze_lean_contract(make_folder(tmp_path / 'plain'), db=db)
    late = freeze_lean_contract(make_folder(tmp_path / 'late', params={'port_latency_max': 2}), db=db)
    assert plain['spec_key'] != late['spec_key'] and [s.name for s in slots(db)] == sorted(
        [plain['spec_key'], late['spec_key']])
    assert late['slot_params'] == {'port_latency_max': 2} and 'slot_params' not in plain
    names = json.loads((db / 'v1' / 'manifest.json').read_text())['slots']
    assert names == {'mac': {'class': 'sequential', 'spec_key': plain['spec_key']},
                     f"mac:{late['spec_key'][:10]}": {'class': 'sequential', 'spec_key': late['spec_key']}}


def test_swacp_takes_the_declared_bound_and_the_slots_constants(tmp_path):
    """`lean.objective_constants`: `swacp` = (bound − slope × (cap − WORST_CYCLES)) × (area + the rest's)."""
    folder = make_folder(tmp_path / 'system', spec=SPEC_BOUND, proof=GOLDEN_PROOF_BOUND,
                         statement='Spec.Correct <WORST_CYCLES> <Circuit>.machine',
                         theorem='GoldenCircuitProof.implements : Spec.Correct 13 GoldenCircuit.machine',
                         objective='swacp', objective_constants=SYSTEM)
    db = tmp_path / 'db'
    v = freeze_lean_contract(folder, db=db); key = v['spec_key']
    assert (v['objective'], v['objective_constants']) == ('swacp', SYSTEM)
    seed_original(key, db=db)
    slot = DesignDB.open(db).slot_dir(key)
    [seed] = (slot / 'designs').glob('original:*')
    m = metrics(slot, seed.name)
    assert m['objective_constants'] == SYSTEM and m['worst_cycles'] == {'value': 13, 'kind': 'proved'}
    f = tmp_path / 'retimed_11.py'; f.write_text(design_text('retimed', 'WORST_CYCLES = 11\n'))
    cost = cost_design(key, f, db=db, metric='aig')                                    # a claim: no proof yet
    assert (cost['cycles'], cost['system_cycles'], cost['system_area']) == (11, 73, cost['area'] + 1000)
    assert cost['swacp'] == 73 * (cost['area'] + 1000) and 'claim until it is proved' in cost['cycles_from']
    best = cost['best_admitted']
    assert (best['design_id'], best['system_cycles'], best['swacp']) == (seed.name, 79, 79 * best['system_area'])


def test_the_declared_bound_is_part_of_the_statement(tmp_path, monkeypatch, capsys):
    shape = 'Spec.Correct <WORST_CYCLES> <Circuit>.machine'
    checks = [{'name': 'adversary', 'args': ['-GENV=2'], 'max_cycles': '<WORST_CYCLES>'}]   # longest run: 13 cycles
    folder = make_folder(tmp_path / 'bound', spec=SPEC_BOUND, proof=GOLDEN_PROOF_BOUND, statement=shape,
                         theorem='GoldenCircuitProof.implements : Spec.Correct 13 GoldenCircuit.machine', checks=checks,
                         objective='warp', delay_limit=43)                             # the golden's delay: kept
    db = tmp_path / 'db'
    v = freeze_lean_contract(folder, db=db); key = v['spec_key']
    assert v['delay_limit'] == 43
    seed_original(key, db=db)                                                          # the CLI seeds on its own
    slot = DesignDB.open(db).slot_dir(key)
    assert v['statement'] == shape and v['testbench_checks'] == checks and v['objective'] == 'warp'
    assert json.loads((slot / 'lean' / 'GoldenCircuitProof.json').read_text())['declared'] == {'WORST_CYCLES': 13}
    [seed] = (slot / 'designs').glob('original:*')
    assert provenance(slot, seed.name)['statement'] == 'Spec.Correct 13 GoldenCircuit.machine'
    assert provenance(slot, seed.name)['declared'] == {'WORST_CYCLES': 13}
    assert metrics(slot, seed.name)['testbench']['checks']['adversary'] == {
        'args': ['-GENV=2'], 'cycles_max': 13, 'limit': 13, 'pass': True}

    def design(value=None):
        f = tmp_path / f'retimed_{value}.py'
        f.write_text(design_text('retimed', '' if value is None else f'WORST_CYCLES = {value}\n')); return f

    def modules(value):
        """The D<hash> names a workspace hands out: they depend on the declared value (step 5c)."""
        with pytest.raises(VerificationFailed, match=rf'Spec\.Correct {value} D[0-9a-f]{{10}}_Circuit\.machine') as e:
            check_design(key, design(value), workdir=tmp_path / f'ws{value}', db=db)
        return design_modules(re.search(r'D([0-9a-f]{10})_Proof', str(e.value)).group(1))

    with pytest.raises(VerificationFailed, match='must declare WORST_CYCLES'):         # before any build
        check_design(key, design(), workdir=tmp_path / 'ws', db=db)
    # the workspace hand-out runs the testbench too: a quick check of the design before any proof
    with pytest.raises(VerificationFailed, match=r"check 'adversary'.*longest run 13 cycles, limit 3(.|\n)*no proof"):
        check_design(key, design(3), workdir=tmp_path / 'ws_tb3', db=db)
    passes = r'The testbench passes: mean 7\.5 cycles per run, longest 9; check adversary: longest run 13 \(limit 13\)'
    with pytest.raises(VerificationFailed, match=r'no proof given(.|\n)*' + passes):
        check_design(key, design(13), workdir=tmp_path / 'ws_tb13', db=db)
    # the cost of a design before any proof: the slot's objective with the declared bound as its cycles
    cost = cost_design(key, design(13), db=db)
    assert (cost['objective'], cost['cycles'], cost['not_checked']) == ('warp', 13, ['the proof'])
    assert 'claim until it is proved' in cost['cycles_from'] and cost['best_admitted']['design_id'] == seed.name
    assert cost['testbench']['checks']['adversary']['limit'] == 13 and cost['warp'] == cost['area'] * 13 * cost['delay']
    with pytest.raises(VerificationFailed, match='must declare WORST_CYCLES'):
        cost_design(key, design(), db=db)
    with pytest.raises(VerificationFailed, match=r"check 'adversary'.*longest run 13 cycles, limit 3"):
        cost_design(key, design(3), db=db)                                             # a failing design has no cost
    assert len(list((slot / 'designs').iterdir())) == 1
    with pytest.raises(ProofFailed):                                                   # 0 cycles cannot be proved
        insert_design(key, design(0), source='x', db=db, proof=candidate_proof(*modules(0), bound=0))
    with pytest.raises(Disagrees, match="check 'adversary'.*longest run 13 cycles, limit 3"):
        insert_design(key, design(3), source='x', db=db, proof=candidate_proof(*modules(3), bound=3))
    circuit, proof = modules(13)
    r = insert_design(key, design(13), source='agent:rtl-lean-proof', db=db, proof=candidate_proof(circuit, proof, 13))
    assert provenance(slot, r.design_id)['statement'] == f'Spec.Correct 13 {circuit}.machine'
    assert provenance(slot, r.design_id)['declared'] == {'WORST_CYCLES': 13}
    monkeypatch.setenv('SPIRE_PROOF_SANDBOX', '0')
    args = ['--slot', key, '--db', str(db)]
    capsys.readouterr()
    assert cli(['db', 'cost', *args, '--golden']) == 0
    assert json.loads(capsys.readouterr().out)['cycles'] == 13
    assert cli(['db', 'verify', *args, '--design', r.design_id.split(':')[-1]]) == 0
    assert json.loads(capsys.readouterr().out)['statement'] == f'Spec.Correct 13 {circuit}.machine'
    (slot / 'designs' / r.design_id / 'design.py').write_text(design(14).read_text())
    with pytest.raises(VerificationFailed, match='rebuilt design key'):
        cost_design(key, design_id=r.design_id, db=db)
    tb = metrics(slot, r.design_id)['testbench']
    assert (tb['cycles'], tb['runs'], tb['cycles_mean'], tb['cycles_max']) == (30, 4, 7.5, 9)   # frozen default
    assert tb['checks']['adversary']['pass'] and tb['checks']['adversary']['limit'] == 13
    assert metrics(slot, r.design_id)['worst_cycles'] == {'value': 13, 'kind': 'proved'}    # the cycles of warp
    assert metrics(slot, seed.name)['worst_cycles'] == {'value': 13, 'kind': 'proved'}
    errors = [json.loads(line).get('error') for line in (slot / 'gate_log.jsonl').read_text().splitlines()]
    assert 'TestbenchDisagrees' in errors and 'ProofFailed' in errors

    # the same circuit with another bound is another claim: gated under new D<hash> names and stored on its own
    r20 = insert_design(key, design(20), source='agent:rtl-lean-proof', db=db,
                        proof=candidate_proof(*modules(20), bound=20))
    assert not r20.deduped and r20.design_id != r.design_id
    full = [json.loads((slot / 'designs' / i / 'provenance.json').read_text()) for i in (r.design_id, r20.design_id)]
    assert full[0]['struct_hash'] == full[1]['struct_hash'] and full[0]['design_key'] != full[1]['design_key']
    again = insert_design(key, design(13), source='y', db=db, proof='unused')
    assert again.deduped and again.design_id == r.design_id                          # the same claim is a duplicate
    golden = tmp_path / 'golden13.py'; golden.write_text(design_text('golden', 'WORST_CYCLES = 13\n'))
    assert insert_design(key, golden, source='z', db=db, proof='unused').design_id == seed.name   # the golden's claim
    assert pick_design(key, objective='warp', metric='aig', db=db).design_id != r20.design_id     # 13 beats 20


def test_state_addressing_gives_every_circuit_its_register_bits(tmp_path):
    shape = 'Spec.Correct <Circuit>.machine <Circuit>.stateBits <Circuit>.flipBit'
    theorem = 'GoldenCircuitProof.implements : ' + shape.replace('<Circuit>', 'GoldenCircuit')
    plain = make_folder(tmp_path / 'plain', spec=SPEC_BITS, proof=GOLDEN_PROOF_BITS, theorem=theorem, statement=shape)
    with pytest.raises(DesignDBError, match='stateBits|flipBit'):           # no stateBits without the flag
        freeze_lean_contract(plain, db=tmp_path / 'db', dry_run=True)
    folder = make_folder(tmp_path / 'bits', spec=SPEC_BITS, proof=GOLDEN_PROOF_BITS, theorem=theorem, statement=shape,
                         state_addressing=True, keep_registers=True)
    v = freeze_lean_contract(folder, db=tmp_path / 'db')
    slot = DesignDB.open(tmp_path / 'db').slot_dir(v['spec_key'])
    assert v['keep_registers'] is True                                    # C3-like: duplicated registers count
    assert v['state_addressing'] is True and 'def flipBit' in (slot / 'lean' / 'GoldenCircuit.lean').read_text()
    assert 'def flipBit' in json.loads((slot / 'golden_lean.json').read_text())['circuit']
    retimed = tmp_path / 'retimed.py'; retimed.write_text(design_text('retimed'))
    with pytest.raises(VerificationFailed, match=r'Spec\.Correct (D[0-9a-f]{10}_Circuit)\.machine \1\.stateBits'):
        check_design(v['spec_key'], retimed, workdir=tmp_path / 'ws', db=tmp_path / 'db')
    circuit = next((tmp_path / 'ws').glob('D*_Circuit.lean')).read_text()
    assert 'def stateBits : Nat := 40' in circuit and 'def flipBit' in circuit   # the candidate's own 24 + 16 bits
    c, p = design_modules(re.search(r'namespace D([0-9a-f]{10})_Circuit', circuit).group(1))
    proof = (f'import {c}\nimport Spec\nopen SpireSemantics Interface\nnamespace {p}\n'
             f'theorem implements : Spec.Correct {c}.machine {c}.stateBits {c}.flipBit :=\n'
             f'  ⟨by simp [{c}.stateBits], fun s => by simp [{c}.flipBit, {c}.stateBits]⟩\nend {p}\n')
    r = insert_design(v['spec_key'], retimed, source='agent:rtl-lean-proof', proof=proof, db=tmp_path / 'db')
    assert provenance(slot, r.design_id)['statement'] == f'Spec.Correct {c}.machine {c}.stateBits {c}.flipBit'


def test_a_proven_design_that_fails_the_testbench_is_rejected(tmp_path):
    """STRICT also checks one product right after the clear, which the contract does not require: the retimed MAC
    has a valid proof but fails it. The gate rejects it as a disagreement between proof and testbench; the
    starting point passes, and a starting point failing a check refuses the slot."""
    strict = [{'name': 'strict', 'args': ['-GSTRICT=1']}]
    v = freeze_lean_contract(make_folder(tmp_path / 'strict', checks=strict), db=tmp_path / 'db')
    key, slot = v['spec_key'], DesignDB.open(tmp_path / 'db').slot_dir(v['spec_key'])
    retimed = tmp_path / 'retimed.py'; retimed.write_text(design_text('retimed'))
    with pytest.raises(VerificationFailed, match='no proof given') as e:
        check_design(key, retimed, workdir=tmp_path / 'ws', db=tmp_path / 'db')
    assert str(e.value).startswith("the design fails the slot's testbench check 'strict'")   # the hand-out says so
    circuit, proof = design_modules(re.search(r'D([0-9a-f]{10})_Proof', str(e.value)).group(1))
    with pytest.raises(Disagrees, match="proof and testbench disagree.*check 'strict'"):
        insert_design(key, retimed, source='agent:rtl-lean-proof', proof=candidate_proof(circuit, proof),
                      db=tmp_path / 'db')
    assert not list((slot / 'designs').iterdir())
    tight = [{'name': 'adversary', 'args': ['-GENV=2'], 'max_cycles': 12}]
    with pytest.raises(DesignDBError, match="the starting point fails the slot's testbench check 'adversary'"):
        freeze_lean_contract(make_folder(tmp_path / 'tight', checks=tight), db=tmp_path / 'db2')
    assert slots(tmp_path / 'db2') == []


def test_a_register_without_reset_is_proved_for_every_start_value(tmp_path):
    """`Register(..., reset=False)`: the gate asks for the contract under `∀ u : <C>.Unreset` (the start value of
    those registers), a proof of the plain `machine` statement does not check, and the testbench starts them random."""
    v = freeze_lean_contract(make_folder(tmp_path / 'mac_clear'), db=tmp_path / 'db')
    key, slot = v['spec_key'], DesignDB.open(tmp_path / 'db').slot_dir(v['spec_key'])
    design = tmp_path / 'no_reset.py'; design.write_text(NO_RESET)
    with pytest.raises(VerificationFailed, match=r'∀ u : (D[0-9a-f]{10}_Circuit)\.Unreset, Spec\.Correct '
                                                 r'\(\1\.machineFrom u\)') as e:
        check_design(key, design, workdir=tmp_path / 'ws', db=tmp_path / 'db')
    circuit, proof = design_modules(re.search(r'D([0-9a-f]{10})_Proof', str(e.value)).group(1))
    with pytest.raises(ProofFailed):                                        # there is no `machine` to prove it of
        insert_design(key, design, source='agent:rtl-lean-proof', proof=candidate_proof(circuit, proof),
                      db=tmp_path / 'db')
    r = insert_design(key, design, source='agent:rtl-lean-proof', proof=no_reset_proof(circuit, proof),
                      db=tmp_path / 'db')
    assert provenance(slot, r.design_id)['statement'] == \
        f'∀ u : {circuit}.Unreset, Spec.Correct ({circuit}.machineFrom u)'
    assert (slot / 'designs' / r.design_id / 'design.v').read_text().count('SPIRE_RANDOM_INIT') == 1
    assert metrics(slot, r.design_id)['testbench']['cycles'] == 30           # passes from a random start


# The starting point's lemmas without the final theorem: what a folder with `starting_point_admitted: false` holds.
GOLDEN_LEMMAS = GOLDEN_PROOF.replace(
    'theorem implements : Spec.Correct GoldenCircuit.machine := fun s i j h => clear_empties s i j h\n', '')


def test_a_starting_point_that_does_not_meet_the_contract(tmp_path):
    """`starting_point_admitted: false`: the starting point gives the slot its key and files; the freeze records what
    it measures and judges nothing; the slot starts without a design. Here the starting point is above the delay
    limit (43 against 40) and has no proof of the statement, only lemmas. Candidates are held to the contract as in
    every slot, the starting point among them."""
    assert 'implements' not in GOLDEN_LEMMAS and 'clear_empties' in GOLDEN_LEMMAS
    shape = 'Spec.Correct <WORST_CYCLES> <Circuit>.machine'
    checks = [{'name': 'adversary', 'args': ['-GENV=2'], 'max_cycles': '<WORST_CYCLES>'}]
    db = tmp_path / 'db'
    with pytest.raises(DesignDBError, match='starting_point_admitted must be true or false'):
        freeze_lean_contract(make_folder(tmp_path / 'a', admitted='no'), db=db)
    with pytest.raises(DesignDBError, match='starting_point_proof.theorem must be absent'):
        freeze_lean_contract(make_folder(tmp_path / 'b', admitted=False), db=db)
    with pytest.raises(DesignDBError, match='must read'):                          # admitted: the theorem is needed
        freeze_lean_contract(make_folder(tmp_path / 'c', theorem=None), db=db)
    folder = make_folder(tmp_path / 'f', spec=SPEC_BOUND, proof=GOLDEN_LEMMAS, theorem=None, admitted=False,
                         statement=shape, checks=checks, objective='warp', delay_limit=40)
    assert slots(db) == []
    assert cli(['db', 'set-verification', '--db', str(db), '--lean', '--from', str(folder)]) == 0   # seeds nothing
    [slot] = slots(db); key = slot.name
    v = json.loads((slot / 'verification.json').read_text())
    assert v['starting_point'] == {'admitted': False, 'delay': 43, 'testbench': {
        'pass': True, 'cycles_max': 9, 'checks': {'adversary': {'args': ['-GENV=2'], 'pass': True, 'cycles_max': 13}}}}
    assert v['delay_limit'] == 40 and v['statement'] == shape and v['testbench_checks'] == checks
    lean = slot / 'lean'
    assert not (lean / 'GoldenCircuitProof.json').exists()                         # no evidence for the golden
    assert (lean / 'build' / 'lib' / 'lean' / 'GoldenCircuitProof.olean').exists() # its lemmas: compiled once
    assert not list((slot / 'designs').iterdir())                                  # the slot starts without a design
    with pytest.raises(DesignDBError, match='is not seeded'):
        seed_original(key, db=db)
    assert cli(['db', 'seed', '--db', str(db), '--slot', key]) == 1
    assert pick_design(key, objective='warp', metric='aig', db=db) is None

    def design(name, value):
        f = tmp_path / f'{name}_{value}.py'
        f.write_text(design_text(name, f'WORST_CYCLES = {value}\n')); return f

    with pytest.raises(VerificationFailed, match="has delay 43, above the slot's delay limit 40"):
        cost_design(key, design('golden', 13), db=db)                              # the starting point, as a candidate
    cost = cost_design(key, design('retimed', 13), db=db)                          # delay 32
    assert cost['cycles'] == 13 and 'best_admitted' not in cost and 'ratio_to_best' not in cost
    with pytest.raises(VerificationFailed, match=r'Spec\.Correct 13 D[0-9a-f]{10}_Circuit\.machine') as e:
        check_design(key, design('retimed', 13), workdir=tmp_path / 'ws', db=db)
    assert (tmp_path / 'ws' / 'GoldenCircuitProof.lean').read_text() == GOLDEN_LEMMAS
    circuit, proof = design_modules(re.search(r'D([0-9a-f]{10})_Proof', str(e.value)).group(1))
    r = insert_design(key, design('retimed', 13), source='agent:rtl-lean-proof', db=db,
                      proof=candidate_proof(circuit, proof, 13))                   # it imports the lemma file
    assert [p.name for p in (slot / 'designs').iterdir()] == [r.design_id]         # the slot's first design
    assert metrics(slot, r.design_id)['worst_cycles'] == {'value': 13, 'kind': 'proved'}
    assert pick_design(key, objective='warp', metric='aig', db=db).design_id == r.design_id
    assert cost_design(key, design('retimed', 20), db=db)['best_admitted']['design_id'] == r.design_id


def test_a_contract_golden_without_its_freeze_record_is_refused(tmp_path):
    """The golden of a contract slot is admitted on the record of its proof (`lean/GoldenCircuitProof.json`). Without
    the record there is no evidence for it: a contract is not met "by definition", as an equivalence slot's spec is."""
    db = tmp_path / 'db'
    v = freeze_lean_contract(make_folder(tmp_path / 'f', proof=GOLDEN_LEMMAS, theorem=None, admitted=False), db=db)
    slot = DesignDB.open(db).slot_dir(v['spec_key'])
    with pytest.raises(VerificationFailed, match='not an admitted design'):
        check_design(v['spec_key'], slot / 'golden.v', db=db)
    with pytest.raises(VerificationFailed, match='not an admitted design'):
        insert_design(v['spec_key'], slot / 'golden.v', source='x', db=db)
    assert not list((slot / 'designs').iterdir())
    w = freeze_lean_contract(make_folder(tmp_path / 'g', params={'k': 1}), db=db)   # a slot with a proved golden
    assert w['spec_key'] != v['spec_key'] and 'starting_point' not in w
    other = DesignDB.open(db).slot_dir(w['spec_key'])
    (other / 'lean' / 'GoldenCircuitProof.json').unlink()                          # the record is gone
    with pytest.raises(VerificationFailed, match='not an admitted design'):
        seed_original(w['spec_key'], db=db)
    assert not list((other / 'designs').iterdir())
