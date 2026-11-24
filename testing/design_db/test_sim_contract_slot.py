"""design_db contract slots, simulation arm: `set-verification --testbench --from FOLDER` registers a slot from a
benchmark folder and judges every design by the folder's own testbench (frozen defaults plus sim.testbench_checks)
and its python checks (scripts run on the design file in Spire's simulator), no proof. Over the clocked MAC of
lean_matmul_helper (see mac_contract_helper). Requires `verilator`; no lake."""
from __future__ import annotations
import json
import shutil
import sys
from pathlib import Path

import pytest

from spire.design_db import (DesignDB, VerificationFailed, check_design, cost_design, freeze_sim_contract,
                             insert_design, pick_design, seed_original)
from spire.design_db.annotate import annotate
from spire.design_db.cli import main as cli
from spire.design_db.select import metric_value, rank_designs
from spire.design_db.store import DesignDBError

pytestmark = pytest.mark.skipif(shutil.which('verilator') is None, reason='the slot runs its testbench')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mac_contract_helper import ASAP7, CHECK_CLEAR, COPIED, NO_CLEAR, SHADOW, design_text, fake_rtlscout  # noqa: E402

ADVERSARY = [{'name': 'adversary', 'args': ['-GENV=2']}]                       # longest run 13 cycles
CLEAR = [{'name': 'clear', 'script': 'check_clear.py', 'files': ['check_clear.py'], 'args': ['--runs=3']}]
SYSTEM = {'bound': 100, 'slope': 3, 'cap': 20, 'area': {'aig': 1000}}          # `swacp`: the rest of a system


def make_folder(root: Path, *, checks: list | None = ADVERSARY, python: list | None = CLEAR,
                objective: str | None = 'warp', extra: dict | None = None, params: dict | None = None,
                metric: dict | None = None, admitted: object = None) -> Path:
    """A benchmark folder as `gen_benchmarks.py` writes one, reduced to what the simulation freeze reads. `admitted`:
    the folder's `starting_point_admitted` (None: not set)."""
    (root / 'context').mkdir(parents=True)
    sim = {k: v for k, v in (('objective', objective), ('testbench_checks', checks), ('python_checks', python))
           if v is not None}
    meta = {'name': root.name, 'sim': {**sim, **(extra or {})}, **({} if params is None else {'slot_params': params}),
            **({} if metric is None else {'rtlscout_metric': metric}),
            **({} if admitted is None else {'starting_point_admitted': admitted})}
    (root / 'metadata.json').write_text(json.dumps(meta, indent=2))
    (root / 'context' / 'starting_point.py').write_text(design_text('golden'))
    (root / 'check_clear.py').write_text(CHECK_CLEAR)
    (root / 'always_fail.py').write_text('print("FAIL")\n')
    for name, text in COPIED.items():
        (root / name).write_text(text)
    return root


def slots(db: Path) -> list:
    return sorted(p.parent for p in (Path(db) / 'v1').glob('*/verification.json'))


def metrics(slot: Path, design_id: str) -> dict:
    return json.loads((slot / 'designs' / design_id / 'metrics.json').read_text())


def test_sim_contract_slot_from_a_folder(tmp_path):
    folder = make_folder(tmp_path / 'mac_clear'); db = tmp_path / 'db'
    assert cli(['db', 'set-verification', '--db', str(db), '--testbench', '--from', str(folder), '--check']) == 0
    assert slots(db) == []                                                     # dry run: checked, nothing written
    assert cli(['db', 'set-verification', '--db', str(db), '--testbench', '--from', str(folder)]) == 0
    [slot] = slots(db); key = slot.name
    v = json.loads((slot / 'verification.json').read_text())
    assert (v['method'], v['spec'], v['schema']) == ('sim', 'contract', 2)     # simulation, against the contract
    assert v['objective'] == 'warp' and v['testbench_checks'] == ADVERSARY
    assert v['python_checks'] == CLEAR and set(v['source']['files_sha']) == {*COPIED, 'harness/check_clear.py'}
    assert all((slot / n).read_text() == t for n, t in COPIED.items())
    assert (slot / 'harness' / 'check_clear.py').read_text() == CHECK_CLEAR and not (slot / 'lean').exists()
    assert not list(slot.rglob('__pycache__'))                                 # the checks write no bytecode
    [seed] = (slot / 'designs').glob('original:*')                             # the golden, judged by the checks
    m = metrics(slot, seed.name)
    assert (m['testbench']['cycles'], m['testbench']['cycles_mean'], m['testbench']['cycles_max']) == (30, 7.5, 9)
    assert m['testbench']['checks']['adversary'] == {'args': ['-GENV=2'], 'cycles_max': 13, 'limit': None,
                                                     'pass': True}
    assert m['testbench']['checks']['clear'] == {'script': 'check_clear.py', 'pass': True,
                                                 'summary': {'clear': {'runs': 3, 'errors': 0}}}
    assert m['worst_cycles'] == {'value': 13, 'kind': 'observed'}             # the longest run over both runs
    assert cli(['db', 'set-verification', '--db', str(db), '--testbench', '--from', str(folder)]) == 1  # immutable

    retimed = tmp_path / 'retimed.py'; retimed.write_text(design_text('retimed'))
    advisory = check_design(key, retimed, db=db)                               # a verdict, nothing admitted
    assert (advisory['verdict'], advisory['method'], advisory['spec']) == ('PASS', 'sim', 'contract')
    assert 'axioms' not in advisory
    assert advisory['testbench']['checks']['clear']['pass'] and len(list((slot / 'designs').iterdir())) == 1
    cost = cost_design(key, retimed, db=db)                                    # the cost before any insert:
    assert (cost['admitted'], cost['objective'], cost['metric']) == (False, 'warp', 'transistors')   # the slot's own
    assert cost['cycles_from'] == 'the longest run the testbench observed' and cost['warp'] > 0
    assert cost['not_checked'] == ['python check clear'] and cost['best_admitted']['design_id'] == seed.name
    assert cost['ratio_to_best'] == round(cost['warp'] / cost['best_admitted']['warp'], 4)
    assert cost_design(key, retimed, objective='area', metric='aig', db=db)['area'] > 0
    assert len(list((slot / 'designs').iterdir())) == 1                        # nothing admitted, nothing written
    r = insert_design(key, retimed, source='agent:rtl-sim', db=db)            # no proof: the testbench judges
    assert not r.deduped and metrics(slot, r.design_id)['worst_cycles']['kind'] == 'observed'
    stamped = metrics(slot, r.design_id)                                       # the gate stamps what `cost` showed
    assert (cost['cycles'], cost['delay']) == (stamped['worst_cycles']['value'], stamped['aig']['metrics']['aig_depth'])
    assert cost['area'] == pytest.approx(stamped['transistors']['metrics']['transistors_heavy'], rel=0.15)  # yosys:
    # the transistor estimate of one netlist differs a little from run to run
    assert cli(['db', 'cost', str(retimed), '--db', str(db), '--slot', key]) == 0
    bad = tmp_path / 'no_clear.py'; bad.write_text(NO_CLEAR)
    with pytest.raises(VerificationFailed, match="fails the slot's testbench"):
        insert_design(key, bad, source='x', db=db)
    assert cli(['db', 'cost', str(bad), '--db', str(db), '--slot', key]) == 2   # a failing design has no cost
    from lean_matmul_helper import mac_components                            # a design not in the slot yet,
    net = mac_components()['swap'](); net.name = 'mac'                        # as Verilog: python checks need
    verilog = tmp_path / 'swap.v'; verilog.write_text(net.to_verilog())        # the design file
    with pytest.raises(VerificationFailed, match=r"insert it as a \.py file"):
        insert_design(key, verilog, source='y', db=db)
    errors = [json.loads(line).get('error') for line in (slot / 'gate_log.jsonl').read_text().splitlines()]
    assert errors.count('VerificationFailed') == 2
    mods = tmp_path / 'mods'; mods.mkdir()                                     # a design with its own helper module:
    (mods / 'mac_parts.py').write_text(design_text('split'))                   # the python check imports it too
    (mods / 'design.py').write_text('from mac_parts import build  # noqa: F401\n')
    split = insert_design(key, mods / 'design.py', source='agent:rtl-sim', db=db)
    assert (slot / 'designs' / split.design_id / 'source' / 'mac_parts.py').exists()   # stored for a rerun
    assert pick_design(key, objective='warp', metric='aig', db=db) is not None


def test_a_record_of_the_deprecated_form_is_still_gated(tmp_path):
    """The DBs of earlier runs have records without `spec` (`method: testbench`). Their slots keep working: the
    record is read in the current form and stays as it is on disk."""
    folder = make_folder(tmp_path / 'mac_clear', python=None); db = tmp_path / 'db'
    key = freeze_sim_contract(folder, db=db)['spec_key']
    d = DesignDB.open(db); path = d.slot_dir(key) / 'verification.json'
    seed_original(key, db=db)
    old = {**json.loads(path.read_text()), 'schema': 1, 'method': 'testbench'}; del old['spec']
    path.write_text(json.dumps(old, indent=2, sort_keys=True))                # as freeze_sim_contract wrote it before
    retimed = tmp_path / 'retimed.py'; retimed.write_text(design_text('retimed'))
    with pytest.warns(DeprecationWarning, match='without `spec`'):
        advisory = check_design(key, retimed, db=db)
        cost = cost_design(key, retimed, db=db)
        r = insert_design(key, retimed, source='agent:rtl-sim', db=db)
    assert (advisory['verdict'], advisory['method'], advisory['spec']) == ('PASS', 'sim', 'contract')
    assert cost['cycles_from'] == 'the longest run the testbench observed' and cost['objective'] == 'warp'
    slot = d.slot_dir(key)
    assert metrics(slot, r.design_id)['worst_cycles'] == {'value': cost['cycles'], 'kind': 'observed'}
    assert json.loads(path.read_text()) == old                                # immutable: read, never rewritten
    with pytest.warns(DeprecationWarning), pytest.raises(DesignDBError, match='already has a frozen verification'):
        freeze_sim_contract(folder, db=db)


def test_the_starting_point_must_pass_everything(tmp_path):
    tight = [{'name': 'adversary', 'args': ['-GENV=2'], 'max_cycles': 12}]
    with pytest.raises(DesignDBError, match="the starting point fails the slot's testbench check 'adversary'"):
        freeze_sim_contract(make_folder(tmp_path / 'a', checks=tight), db=tmp_path / 'db')
    failing = [{'name': 'broken', 'script': 'always_fail.py', 'files': ['always_fail.py']}]
    with pytest.raises(DesignDBError, match="the starting point fails the slot's check 'broken'"):
        freeze_sim_contract(make_folder(tmp_path / 'b', python=failing), db=tmp_path / 'db')
    assert slots(tmp_path / 'db') == []
    v = freeze_sim_contract(make_folder(tmp_path / 'c', checks=None, python=None, objective=None), db=tmp_path / 'db')
    seed_original(v['spec_key'], db=tmp_path / 'db')                          # the bare testbench is enough
    slot = DesignDB.open(tmp_path / 'db').slot_dir(v['spec_key'])
    [seed] = (slot / 'designs').glob('original:*')
    assert metrics(slot, seed.name)['worst_cycles'] == {'value': 9, 'kind': 'observed'}


def test_a_starting_point_that_does_not_meet_the_contract(tmp_path):
    """`starting_point_admitted: false`: a starting point that fails the testbench, a python check and the delay
    limit still gives the slot its key and files. The freeze records what it measured, the slot starts without a
    design, and the gate judges every candidate as in any slot, the starting point among them."""
    db = tmp_path / 'db'
    with pytest.raises(DesignDBError, match='starting_point_admitted must be true or false'):
        freeze_sim_contract(make_folder(tmp_path / 'a', admitted=0), db=db)
    folder = make_folder(tmp_path / 'f', extra={'delay_limit': 32}, admitted=False)
    (folder / 'context' / 'starting_point.py').write_text(NO_CLEAR)                # it ignores clear
    assert cli(['db', 'set-verification', '--db', str(db), '--testbench', '--from', str(folder)]) == 0
    [slot] = slots(db); key = slot.name
    sp = json.loads((slot / 'verification.json').read_text())['starting_point']
    assert sp['admitted'] is False and sp['delay'] > 32 and sp['testbench']['pass'] is False
    assert sp['testbench']['checks']['adversary']['pass'] is False and sp['testbench']['checks']['clear'] == {
        'script': 'check_clear.py', 'pass': False}
    assert not list((slot / 'designs').iterdir())                                  # nothing seeded
    with pytest.raises(DesignDBError, match='is not seeded'):
        seed_original(key, db=db)
    assert cli(['db', 'seed', '--db', str(db), '--slot', key]) == 1
    with pytest.raises(VerificationFailed):                                        # the golden as a candidate
        insert_design(key, slot / 'golden.v', source='x', db=db)
    assert pick_design(key, objective='warp', metric='aig', db=db) is None
    fast = tmp_path / 'fast.py'; fast.write_text(design_text('retimed'))           # delay 32, meets the contract
    cost = cost_design(key, fast, db=db)
    assert cost['delay'] == 32 and 'best_admitted' not in cost
    r = insert_design(key, fast, source='agent:rtl-slot', db=db)
    assert [p.name for p in (slot / 'designs').iterdir()] == [r.design_id]
    assert pick_design(key, objective='warp', metric='aig', db=db).design_id == r.design_id
    refused = make_folder(tmp_path / 'g', extra={'delay_limit': 32})               # the same folder without the flag
    (refused / 'context' / 'starting_point.py').write_text(NO_CLEAR)
    with pytest.raises(DesignDBError, match='the starting point'):
        freeze_sim_contract(refused, db=tmp_path / 'db2')
    assert slots(tmp_path / 'db2') == []


@pytest.mark.parametrize('sim, match', [
    ({'testbench_checks': [{'name': 'x', 'args': ['-GENV=2'], 'max_cycles': '<WORST_CYCLES>'}]},
     'no declared values'),
    ({'python_checks': [{'name': 'x', 'script': 'gone.py', 'files': ['gone.py']}]}, 'missing'),
    ({'python_checks': [{'name': 'x', 'script': 'check_clear.py', 'files': ['env.py']}]}, 'python_checks entry'),
    ({'python_checks': [{'name': 'x', 'script': 'check_clear.py', 'files': ['check_clear.py'], 'args': ['; rm']}]},
     'python_checks entry'),
    ({'objective': 'edap'}, 'sim.objective must be one of'),
    ({'delay_limit': 0}, 'sim.delay_limit must be a positive number'),
    ({'objective_constants': SYSTEM}, "sim.objective_constants is for the objectives .* not for 'warp'"),
    ({'objective': 'swacp'}, "sim.objective 'swacp' needs sim.objective_constants"),
    ({'objective': 'swacp', 'objective_constants': {**SYSTEM, 'slope': 6}}, 'slope × cap at most bound'),
    ({'objective': 'swacp', 'objective_constants': {**SYSTEM, 'area': {}}}, 'needs sim.objective_constants'),
    ({'rtlscout_metric': {'technology': 'asap7'}}, ': rtlscout_metric must be an RTLScout cost'),
    ({'rtlscout_metric': {'name': 'transistors'}}, "would write the measurement system 'transistors'"),
    ({'rtlscout_metric': {**ASAP7, 'keep_registers': True}}, 'the measurement follows sim.keep_registers'),
    ({'rtlscout_metric': ASAP7, 'objective': 'swacp', 'objective_constants': SYSTEM}, "no constant for 'asap7'"),
], ids=['named-limit', 'missing-file', 'script-not-in-files', 'bad-arg', 'objective', 'delay-limit',
        'constants-without-swacp', 'swacp-without-constants', 'constants-negative-cycles', 'constants-no-area',
        'metric-without-name', 'metric-reserved-system', 'metric-keep-registers', 'metric-no-area-constant'])
def test_folder_errors_come_before_any_run(tmp_path, sim, match):
    sim = dict(sim); metric = sim.pop('rtlscout_metric', None)                 # the metadata's top level, not `sim`
    with pytest.raises(DesignDBError, match=match):
        freeze_sim_contract(make_folder(tmp_path / 'f', extra=sim, metric=metric), db=tmp_path / 'db')


def test_delay_limit_rejects_a_slower_design(tmp_path):
    """`sim.delay_limit`: the delay is a limit every design keeps; `wacp` = area × worst-case cycles leaves it out."""
    db = tmp_path / 'db'
    with pytest.raises(DesignDBError, match="the starting point has delay 43, above the slot's delay limit 42"):
        freeze_sim_contract(make_folder(tmp_path / 'a', python=None, extra={'delay_limit': 42}), db=db)
    assert slots(db) == []
    folder = make_folder(tmp_path / 'b', python=None, objective='wacp', extra={'delay_limit': 32})
    (folder / 'context' / 'starting_point.py').write_text(design_text('retimed'))      # delay 32: at the limit
    assert cli(['db', 'set-verification', '--db', str(db), '--testbench', '--from', str(folder)]) == 0
    [slot] = slots(db); key = slot.name
    assert json.loads((slot / 'verification.json').read_text())['delay_limit'] == 32
    [seed] = (slot / 'designs').glob('original:*')
    slow = tmp_path / 'slow.py'; slow.write_text(design_text('golden'))                # correct, but delay 43
    for gate in (check_design, cost_design):
        with pytest.raises(VerificationFailed, match="the design has delay 43, above the slot's delay limit 32"):
            gate(key, slow, db=db)
    with pytest.raises(VerificationFailed, match="above the slot's delay limit 32"):
        insert_design(key, slow, source='x', db=db)
    assert cli(['db', 'cost', str(slow), '--db', str(db), '--slot', key]) == 2         # no cost above the limit
    log = [json.loads(line) for line in (slot / 'gate_log.jsonl').read_text().splitlines()]
    assert [(r['kind'], r['aig_depth']) for r in log if r['verdict'] == 'FAIL'] == [('verify', 43), ('insert', 43)]
    fast = tmp_path / 'fast.py'; fast.write_text(design_text('retimed'))
    cost = cost_design(key, fast, db=db)                                               # area × cycles, no delay
    assert (cost['objective'], cost['delay'], cost['delay_limit']) == ('wacp', 32, 32)
    assert cost['wacp'] == cost['area'] * cost['cycles'] and 'longest run' in cost['cycles_from']
    m = metrics(slot, seed.name)
    assert metric_value(m, 'wacp', 'aig') == m['aig']['metrics']['aig_nodes'] * m['worst_cycles']['value']
    assert metric_value(m, 'acp', 'aig') == m['aig']['metrics']['aig_nodes'] * m['testbench']['cycles_mean']
    assert pick_design(key, objective='wacp', metric='aig', db=db).design_id == seed.name


def test_swacp_costs_the_system_the_design_is_a_part_of(tmp_path):
    """`sim.objective_constants`: `swacp` = (bound − slope × (cap − worst-case cycles)) × (area + the rest's)."""
    db = tmp_path / 'db'
    folder = make_folder(tmp_path / 'f', python=None, objective='swacp', extra={'objective_constants': SYSTEM})
    assert cli(['db', 'set-verification', '--db', str(db), '--testbench', '--from', str(folder)]) == 0
    [slot] = slots(db); key = slot.name
    assert json.loads((slot / 'verification.json').read_text())['objective_constants'] == SYSTEM
    [seed] = (slot / 'designs').glob('original:*')
    m = metrics(slot, seed.name)
    assert m['objective_constants'] == SYSTEM and m['worst_cycles']['value'] == 13
    nodes = m['aig']['metrics']['aig_nodes']
    assert metric_value(m, 'swacp', 'aig') == (100 - 3 * (20 - 13)) * (nodes + 1000)
    assert metric_value(m, 'swacp', 'transistors') is None                             # no constant for that system
    ranking = rank_designs(key, 'swacp', metric='aig', db=db)
    [row] = ranking['ranking']
    assert (row['cycles'], row['system_cycles'], row['system_area']) == (13, 79, nodes + 1000)
    assert row['swacp'] == 79 * (nodes + 1000) and ranking['unmeasured'] == []
    assert rank_designs(key, 'swacp', metric='transistors', db=db)['unmeasured'] == [seed.name]
    assert pick_design(key, objective='swacp', metric='aig', db=db).design_id == seed.name
    fast = tmp_path / 'fast.py'; fast.write_text(design_text('retimed'))
    cost = cost_design(key, fast, db=db, metric='aig')                                 # the slot's own objective
    assert (cost['objective'], cost['objective_constants']) == ('swacp', SYSTEM)
    assert cost['system_cycles'] == 100 - 3 * (20 - cost['cycles']) and cost['system_area'] == cost['area'] + 1000
    assert cost['swacp'] == cost['system_cycles'] * cost['system_area'] and 'longest run' in cost['cycles_from']
    assert cost_design(key, fast, db=db)['swacp'] is None                              # default system: transistors


def test_rtlscout_metric_measures_area_and_delay(tmp_path, monkeypatch):
    """`rtlscout_metric`: the gate stamps the RTLScout cost's area and delay as a measurement system of its own; the
    slot's cost and its delay limit are in that system. Without the setting nothing changes (every other test)."""
    rtlscout = fake_rtlscout(monkeypatch); db = tmp_path / 'db'
    extra = {'delay_limit': 431, 'objective_constants': {**SYSTEM, 'area': {'asap7': 300}}}
    folder = make_folder(tmp_path / 'f', python=None, objective='swacp', extra=extra, metric=ASAP7)
    rtlscout['values']['delay'] = 432.5                                                # the limit is in that delay
    with pytest.raises(DesignDBError, match="the starting point has delay 432.5, above the slot's delay limit 431"):
        freeze_sim_contract(folder, db=db)
    monkeypatch.setitem(sys.modules, 'rtlscout.design_db_score', None)                 # RTLScout not importable
    with pytest.raises(DesignDBError, match='measures its designs with RTLScout .* cannot be imported here'):
        freeze_sim_contract(folder, db=db)
    assert slots(db) == []
    rtlscout = fake_rtlscout(monkeypatch)
    assert cli(['db', 'set-verification', '--db', str(db), '--testbench', '--from', str(folder)]) == 0
    [slot] = slots(db); key = slot.name
    assert json.loads((slot / 'verification.json').read_text())['rtlscout_metric'] == ASAP7
    assert all(call == ASAP7 for call in rtlscout['calls']) and rtlscout['calls']       # the setting, as written
    [seed] = (slot / 'designs').glob('original:*')
    m = metrics(slot, seed.name)
    assert m['asap7'] == {'metrics': {'area': 30.0, 'delay': 300.0}, 'objectives': {'area': 'area', 'delay': 'delay'},
                          'raw': {'target_delay': 500}}
    assert {'aig', 'transistors'} <= set(m)                                            # the built-in ones stay
    assert metric_value(m, 'swacp', 'asap7') == (100 - 3 * (20 - 13)) * (30.0 + 300)
    assert pick_design(key, objective='swacp', db=db).metric == 'asap7'                # the slot's default system
    fast = tmp_path / 'fast.py'; fast.write_text(design_text('retimed'))
    rtlscout['values'] = {'area': 20.0, 'delay': 431.0}                                # at the limit
    cost = cost_design(key, fast, db=db)
    assert (cost['metric'], cost['area'], cost['delay'], cost['delay_limit']) == ('asap7', 20.0, 431.0, 431)
    assert cost['system_area'] == 320.0 and cost['swacp'] == cost['system_cycles'] * 320.0
    assert cost_design(key, fast, db=db, metric='aig')['swacp'] is None                # no constant for that system
    rtlscout['values']['delay'] = 431.5
    with pytest.raises(VerificationFailed, match="has delay 431.5, above the slot's delay limit 431 "
                                                 r"\(delay: the delay of the slot's `asap7` measurement"):
        cost_design(key, fast, db=db)
    measured = len(rtlscout['calls'])                                                  # `verify` does not measure
    assert check_design(key, fast, db=db)['verdict'] == 'PASS' and len(rtlscout['calls']) == measured
    with pytest.raises(VerificationFailed, match="above the slot's delay limit 431"):
        insert_design(key, fast, source='x', db=db)
    rtlscout['values'] = {'area': 20.0}                                                # a cost without a delay
    with pytest.raises(VerificationFailed, match='reports no delay for the design'):
        cost_design(key, fast, db=db)
    rtlscout['values'] = {'area': 20.0, 'delay': 400.0}
    r = insert_design(key, fast, source='agent:rtl-sim', db=db)
    assert metrics(slot, r.design_id)['asap7']['metrics'] == {'area': 20.0, 'delay': 400.0}
    assert rank_designs(key, 'swacp', db=db)['ranking'][0]['design_id'] == r.design_id
    with pytest.raises(DesignDBError, match="'asap7' is the measurement system this slot's gate stamps"):
        annotate(key, r.design_id, tech='asap7', values={'area': 1.0}, force=True, db=db)
    kept = make_folder(tmp_path / 'k', python=None, extra={'keep_registers': True}, metric=ASAP7)
    measured = len(rtlscout['calls']); freeze_sim_contract(kept, db=tmp_path / 'db_k')
    assert rtlscout['calls'][measured:] and all(call == {**ASAP7, 'keep_registers': True}       # the slot's, passed on
                                                for call in rtlscout['calls'][measured:])


def test_keep_registers_counts_a_duplicated_register(tmp_path):
    shadow = tmp_path / 'shadow.py'; shadow.write_text(SHADOW)
    found = {}
    for name, extra in (('merged', None), ('kept', {'keep_registers': True})):
        db = tmp_path / name
        v = freeze_sim_contract(make_folder(tmp_path / f'folder_{name}', python=None, extra=extra), db=db)
        assert v['keep_registers'] is (name == 'kept')                         # frozen with the slot, default off
        seed_original(v['spec_key'], db=db)
        slot = DesignDB.open(db).slot_dir(v['spec_key'])
        [seed] = (slot / 'designs').glob('original:*')
        r = insert_design(v['spec_key'], shadow, source='agent:rtl-sim', db=db)
        found[name] = (metrics(slot, seed.name), metrics(slot, r.design_id))
    bits = lambda m: (m['transistors']['metrics']['register_bits'], m['aig']['metrics']['aig_latches'])
    golden, design = found['merged']                                           # synthesis merges the copy away:
    assert bits(golden) == bits(design) == (24, 24) and design['aig'] == golden['aig']   # it costs nothing
    golden, design = found['kept']
    assert bits(golden) == (24, 24) and bits(design) == (48, 48)               # the copy counts, and so does the
    assert design['aig']['metrics']['aig_nodes'] > golden['aig']['metrics']['aig_nodes']   # comparison of the two
    assert (design['transistors']['metrics']['transistors_heavy']
            > golden['transistors']['metrics']['transistors_heavy'] + 24 * 16)


def test_slot_params_are_part_of_the_key(tmp_path):
    """Two folders with one starting point and different contracts are two slots: `slot_params` of the metadata
    enters the key. A folder without them keeps the key of the golden alone."""
    db = tmp_path / 'db'; kw = {'checks': None, 'python': None}
    empty = freeze_sim_contract(make_folder(tmp_path / 'empty', params={}, **kw), db=db, dry_run=True)
    plain = freeze_sim_contract(make_folder(tmp_path / 'plain', **kw), db=db)
    assert empty['spec_key'] == plain['spec_key'] and 'slot_params' not in plain       # none: the key as before
    late = freeze_sim_contract(make_folder(tmp_path / 'late', params={'port_latency_max': 2}, **kw), db=db)
    later = freeze_sim_contract(make_folder(tmp_path / 'later', params={'port_latency_max': 3}, **kw), db=db)
    keys = [plain['spec_key'], late['spec_key'], later['spec_key']]
    assert len(set(keys)) == 3 and [s.name for s in slots(db)] == sorted(keys)         # one DB holds all three
    assert late['slot_params'] == {'port_latency_max': 2}
    d = DesignDB.open(db); spec = d.read_json(d.slot_dir(late['spec_key']) / 'spec.json')
    assert spec['slot_params'] == {'port_latency_max': 2} and spec['name'] == f"mac:{late['spec_key'][:10]}"
    assert d.read_json(d.slot_dir(plain['spec_key']) / 'spec.json')['name'] == 'mac'
    same = [(d.slot_dir(k) / 'golden.v').read_text() for k in keys]
    assert same[0] == same[1] == same[2]                                               # the same starting point
    with pytest.raises(DesignDBError, match='already has a frozen verification'):      # each of them immutable
        freeze_sim_contract(tmp_path / 'late', db=db)
    seed_original(late['spec_key'], db=db)                                             # and usable by its key
    assert len(list((d.slot_dir(late['spec_key']) / 'designs').iterdir())) == 1
    for bad in ([1], {'a': 1.5}, {'a': [1]}, {'a b': 1}, {'a': None}):
        with pytest.raises(DesignDBError, match='slot_params must be an object'):
            freeze_sim_contract(make_folder(tmp_path / f'bad{id(bad)}', params=bad, **kw), db=tmp_path / 'db2')
    assert slots(tmp_path / 'db2') == []


def test_cli_flags(tmp_path):
    folder = make_folder(tmp_path / 'f'); db = str(tmp_path / 'db')
    assert cli(['db', 'set-verification', '--db', db, '--slot', 'x', '--testbench']) == 1          # needs --from
    assert cli(['db', 'set-verification', '--db', db, '--lean', '--testbench', '--from', str(folder)]) == 1
    assert cli(['db', 'set-verification', '--db', db, '--testbench', '--from', str(folder),
                '--workspace', str(tmp_path / 'ws')]) == 1
    assert slots(tmp_path / 'db') == []
