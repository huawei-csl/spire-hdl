"""design_db Lean tier, contract slots: `set-verification --lean --from FOLDER` registers a slot from a benchmark
folder and freezes the folder's own spec instead of golden equivalence. Here, over the clocked MAC of
lean_matmul_helper: "a cycle with clear high leaves y = 0 in the next cycle". The starting point's proof is checked
once, at freeze; the retimed MAC, which is not trace-equivalent to the golden, is admitted because it meets the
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

from spire.design_db import (DesignDB, ProofFailed, VerificationFailed, check_design, freeze_lean_contract,
                             insert_design, seed_original)
from spire.design_db.cli import main as cli
from spire.design_db.lean.bridge import design_modules
from spire.design_db.store import DesignDBError

pytestmark = [pytest.mark.lean,  # needs lake: CI runs `pytest -m "not lean"`; run locally with `pytest -m lean`
              pytest.mark.skipif(shutil.which('verilator') is None, reason='contract slots run their testbench')]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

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
    'theorem implements : Spec.Correct 2 GoldenCircuit.machine := ⟨by decide, fun s i j h => clear_empties s i j h⟩')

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

# The slot's testbench, in the rtlscout contract (TB_CYCLES, TB_RUNSTATS, TB_SUMMARY, PASS): per run, reset, accumulate
# for K cycles, clear, and check y = 0 in the cycle after the clear; a run takes K + 2 cycles, K = 4 + run (ENV = 1,
# the frozen default) or 8 + run (ENV = 2). STRICT = 1 also checks that one product after the clear lands in y one
# cycle later: the golden does, the retimed MAC (product registered first) does not, and the contract allows both.
TB = """module tb #(parameter int ENV = 1, parameter int STRICT = 0, parameter int RUNS = 4);
  logic clk = 0, rst = 1, en = 0, clear = 0;
  logic signed [7:0] a = 0, b = 0;
  wire signed [23:0] y;
  mac dut (.clk(clk), .rst(rst), .a(a), .b(b), .en(en), .clear(clear), .y(y));
  always #5 clk = ~clk;
  int total = 0, errors = 0, checks = 0, longest = 0;
  initial begin
    for (int r = 0; r < RUNS; r++) begin
      int k, c;
      k = (ENV == 2 ? 8 : 4) + r; c = 0;
      rst = 1; @(negedge clk); rst = 0;
      for (int j = 0; j < k; j++) begin a = 8'(j + 1); b = 8'(r + 2); en = 1; @(negedge clk); c++; end
      en = 0; clear = 1; @(negedge clk); c++;
      clear = 0; checks++; if (y !== 24'sd0) errors++;
      if (STRICT != 0) begin
        a = 8'sd3; b = 8'sd5; en = 1; @(negedge clk); en = 0;
        checks++; if (y !== 24'sd15) errors++;
      end
      @(negedge clk); c++;
      total += c; if (c > longest) longest = c;
    end
    $display("TB_CYCLES total=%0d", total);
    $display("TB_RUNSTATS runs=%0d mean=%0.2f max=%0d", RUNS, real'(total) / RUNS, longest);
    $display("TB_SUMMARY total=%0d errors=%0d", checks, errors);
    if (errors == 0) $display("PASS"); else $display("FAIL");
    $finish;
  end
endmodule
"""

COPIED = {'description.md': '# mac_clear\n\nClear empties the accumulator.\n', 'tb.sv': TB, 'vectors.dat': '0 1\n'}


def make_folder(root: Path, *, spec: str = SPEC, proof: str = GOLDEN_PROOF,
                theorem: str = 'GoldenCircuitProof.implements : Spec.Correct GoldenCircuit.machine',
                statement: str | None = None, state_addressing: bool | None = None) -> Path:
    """A benchmark folder as `gen_benchmarks.py` writes one, reduced to what the freeze reads."""
    (root / 'lean' / 'slot').mkdir(parents=True); (root / 'context').mkdir()
    lean = {'dir': 'lean/slot', 'starting_point_proof': {'theorem': theorem}}
    if statement is not None:
        lean['statement'] = statement
    if state_addressing is not None:
        lean['state_addressing'] = state_addressing
    (root / 'metadata.json').write_text(json.dumps({'name': root.name, 'lean': lean}, indent=2))
    (root / 'lean' / 'slot' / 'Spec.lean').write_text(spec)
    (root / 'lean' / 'slot' / 'GoldenCircuitProof.lean').write_text(proof)
    (root / 'context' / 'starting_point.py').write_text(design_text('golden'))
    for name, text in COPIED.items():
        (root / name).write_text(text)
    return root


def design_text(name: str, constants: str = '') -> str:
    """A design file for one MAC variant, its module named `mac` as the testbench expects."""
    return (f'import sys\nsys.path.insert(0, {str(HERE)!r})\nfrom lean_matmul_helper import mac_components\n'
            f'{constants}def build():\n    net = mac_components()[{name!r}]()\n    net.name = "mac"\n    return net\n')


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


def slots(db: Path) -> list:
    return sorted(p.parent for p in (Path(db) / 'v1').glob('*/verification.json'))


def provenance(slot: Path, design_id: str) -> dict:
    return json.loads((slot / 'designs' / design_id / 'provenance.json').read_text())['verification']


def test_contract_slot_from_a_folder(tmp_path):
    folder = make_folder(tmp_path / 'mac_clear'); db = tmp_path / 'db'
    assert cli(['db', 'set-verification', '--db', str(db), '--lean', '--from', str(folder), '--check']) == 0
    assert slots(db) == []                                                # dry run: checked, nothing written
    assert cli(['db', 'set-verification', '--db', str(db), '--lean', '--from', str(folder)]) == 0
    [slot] = slots(db)
    lean = slot / 'lean'
    assert (lean / 'Spec.lean').read_text() == SPEC and (lean / 'GoldenCircuitProof.lean').read_text() == GOLDEN_PROOF
    record = json.loads((lean / 'GoldenCircuitProof.json').read_text())
    assert record['statement'] == 'Spec.Correct GoldenCircuit.machine'
    assert any('bv_decide' in a for a in record['axioms']['GoldenCircuitProof.implements'])
    assert all((slot / n).read_text() == t for n, t in COPIED.items())
    assert (slot / 'starting_point.py').read_text() == design_text('golden')
    v = json.loads((slot / 'verification.json').read_text())
    assert v['method'] == 'lean' and v['state_addressing'] is False and v['source']['folder'] == str(folder.resolve())
    assert set(v['source']['files_sha']) == set(COPIED) and v['golden_proof_sha']
    assert v['statement'] == 'Spec.Correct <Circuit>.machine'             # the default shape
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


@pytest.mark.parametrize('proof, match', [
    (GOLDEN_PROOF.replace('theorem implements : Spec.Correct',
                          'theorem implements : True := trivial\ntheorem unused : Spec.Correct'),
     'does not establish'),
    (GOLDEN_PROOF.replace('fun s i j h => clear_empties s i j h', 'by sorry'), 'disallowed axioms'),
], ids=['other-statement', 'sorry'])
def test_a_wrong_starting_point_proof_writes_nothing(tmp_path, proof, match):
    folder = make_folder(tmp_path / 'f', proof=proof)
    with pytest.raises(DesignDBError, match=match):
        freeze_lean_contract(folder, db=tmp_path / 'db')
    assert slots(tmp_path / 'db') == [] and not list((tmp_path / 'db' / 'v1').glob('*/lean'))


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


def test_the_declared_bound_is_part_of_the_statement(tmp_path):
    shape = 'Spec.Correct <WORST_CYCLES> <Circuit>.machine'
    folder = make_folder(tmp_path / 'bound', spec=SPEC_BOUND, proof=GOLDEN_PROOF_BOUND, statement=shape,
                         theorem='GoldenCircuitProof.implements : Spec.Correct 2 GoldenCircuit.machine')
    db = tmp_path / 'db'
    v = freeze_lean_contract(folder, db=db); key = v['spec_key']
    seed_original(key, db=db)                                                          # the CLI seeds on its own
    slot = DesignDB.open(db).slot_dir(key)
    assert v['statement'] == shape
    assert json.loads((slot / 'lean' / 'GoldenCircuitProof.json').read_text())['declared'] == {'WORST_CYCLES': 2}
    [seed] = (slot / 'designs').glob('original:*')
    assert provenance(slot, seed.name)['statement'] == 'Spec.Correct 2 GoldenCircuit.machine'
    assert provenance(slot, seed.name)['declared'] == {'WORST_CYCLES': 2}

    def design(name, constants=''):
        f = tmp_path / f'{name}.py'; f.write_text(design_text('retimed', constants)); return f
    with pytest.raises(VerificationFailed, match='must declare WORST_CYCLES'):         # before any build
        check_design(key, design('undeclared'), workdir=tmp_path / 'ws0', db=db)
    with pytest.raises(VerificationFailed, match=r'Spec\.Correct 3 D[0-9a-f]{10}_Circuit\.machine') as e:
        check_design(key, design('three', 'WORST_CYCLES = 3\n'), workdir=tmp_path / 'ws', db=db)
    circuit, proof = design_modules(re.search(r'D([0-9a-f]{10})_Proof', str(e.value)).group(1))
    with pytest.raises(ProofFailed):                                                   # 0 cycles cannot be proved
        insert_design(key, design('zero', 'WORST_CYCLES = 0\n'), source='x', db=db,
                      proof=candidate_proof(circuit, proof, bound=0))
    r = insert_design(key, design('three', 'WORST_CYCLES = 3\n'), source='agent:rtl-lean-proof', db=db,
                      proof=candidate_proof(circuit, proof, bound=3))
    assert provenance(slot, r.design_id)['statement'] == f'Spec.Correct 3 {circuit}.machine'
    assert provenance(slot, r.design_id)['declared'] == {'WORST_CYCLES': 3}
    # the same circuit with another bound is another claim: gated under new D<hash> names and stored on its own
    with pytest.raises(VerificationFailed, match=r'Spec\.Correct 5 D[0-9a-f]{10}_Circuit\.machine') as e:
        check_design(key, design('five', 'WORST_CYCLES = 5\n'), workdir=tmp_path / 'ws5', db=db)
    circuit5, proof5 = design_modules(re.search(r'D([0-9a-f]{10})_Proof', str(e.value)).group(1))
    r5 = insert_design(key, design('five', 'WORST_CYCLES = 5\n'), source='agent:rtl-lean-proof', db=db,
                       proof=candidate_proof(circuit5, proof5, bound=5))
    assert circuit5 != circuit and not r5.deduped and r5.design_id != r.design_id
    full = [json.loads((slot / 'designs' / i / 'provenance.json').read_text()) for i in (r.design_id, r5.design_id)]
    assert full[0]['struct_hash'] == full[1]['struct_hash'] and full[0]['design_key'] != full[1]['design_key']
    again = insert_design(key, design('three', 'WORST_CYCLES = 3\n'), source='y', db=db, proof='unused')
    assert again.deduped and again.design_id == r.design_id                          # the same claim is a duplicate
    golden = tmp_path / 'golden2.py'; golden.write_text(design_text('golden', 'WORST_CYCLES = 2\n'))
    assert insert_design(key, golden, source='z', db=db, proof='unused').design_id == seed.name   # the golden's claim


def test_state_addressing_gives_every_circuit_its_register_bits(tmp_path):
    shape = 'Spec.Correct <Circuit>.machine <Circuit>.stateBits <Circuit>.flipBit'
    theorem = 'GoldenCircuitProof.implements : ' + shape.replace('<Circuit>', 'GoldenCircuit')
    plain = make_folder(tmp_path / 'plain', spec=SPEC_BITS, proof=GOLDEN_PROOF_BITS, theorem=theorem, statement=shape)
    with pytest.raises(DesignDBError, match='does not compile'):           # no stateBits without the flag
        freeze_lean_contract(plain, db=tmp_path / 'db', dry_run=True)
    folder = make_folder(tmp_path / 'bits', spec=SPEC_BITS, proof=GOLDEN_PROOF_BITS, theorem=theorem, statement=shape,
                         state_addressing=True)
    v = freeze_lean_contract(folder, db=tmp_path / 'db')
    slot = DesignDB.open(tmp_path / 'db').slot_dir(v['spec_key'])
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
