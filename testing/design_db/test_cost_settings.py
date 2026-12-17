"""A slot's cost settings (objective, delay limit, keep_registers, rtlscout_metric): one function validates them for
every freeze, whatever the method and the spec, and the gate, `spire db cost` and the selection read them from the
slot's record. Here for slots judged against their golden (`set-verification --settings`); the contract slots have
them from their benchmark folder (test_sim_contract_slot, test_lean_contract_slot). Over the 8-bit adder of
test_s1_core; the Lean freeze needs lake, the simulation freeze verilator."""
from __future__ import annotations
import json
import shutil
import sys
from pathlib import Path

import pytest

from spire.design_db import (DesignDB, DesignDBError, VerificationFailed, cost_design, freeze_cec_verification,
                             freeze_lean_verification, freeze_sim_verification, insert_design, pick_design,
                             rank_designs, register_slot, seed_original)
from spire.design_db.cli import main as cli
from spire.design_db.select import metric_value
from spire.design_db.verify_sim import COST_SETTINGS, cost_settings, folder_cost_settings, settings_entries

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mac_contract_helper import ASAP7, fake_rtlscout  # noqa: E402
from test_s1_core import Adder, AdderCarrySave, EQUIV_V  # noqa: E402

needs_lake = pytest.mark.skipif(shutil.which('lake') is None, reason='the Lean freeze builds its frozen files')
needs_verilator = pytest.mark.skipif(shutil.which('verilator') is None, reason='the simulation freeze runs the golden')
NONE = {'objective': None, 'objective_constants': None, 'delay_limit': None, 'keep_registers': False,
        'rtlscout_metric': None}


def record(db: Path, key: str) -> dict:
    d = DesignDB.open(db)
    return json.loads((d.slot_dir(key) / 'verification.json').read_text())


def metrics(db: Path, key: str, design_id: str) -> dict:
    return json.loads((DesignDB.open(db).slot_dir(key) / 'designs' / design_id / 'metrics.json').read_text())


def test_one_function_validates_the_settings_of_every_slot():
    assert COST_SETTINGS == tuple(NONE)
    assert cost_settings({}, 'x', spec='golden') == NONE and cost_settings({}, 'x', spec='contract') == NONE
    assert settings_entries(None) == {} and settings_entries(NONE) == {'objective': None, 'keep_registers': False}
    full = cost_settings({'objective': 'adp', 'delay_limit': 40, 'keep_registers': True, 'rtlscout_metric': ASAP7},
                         'x', spec='golden')
    assert settings_entries(full) == {'objective': 'adp', 'delay_limit': 40, 'keep_registers': True,
                                      'rtlscout_metric': ASAP7}
    # which objectives a slot can have depends on its spec: cycles are a contract testbench's
    for objective in ('area', 'delay', 'adp', 'edap'):
        assert cost_settings({'objective': objective}, 'x', spec='golden')['objective'] == objective
        with pytest.raises(DesignDBError, match=r"x: lean.objective must be one of \('arp', 'warp'"):
            cost_settings({'objective': objective}, 'x', spec='contract', arm='lean')
    for objective in ('arp', 'warp', 'acp', 'wacp'):
        assert cost_settings({'objective': objective}, 'x', spec='contract')['objective'] == objective
        with pytest.raises(DesignDBError, match=r"x: settings.objective must be one of \('area', 'delay', 'adp', "
                                                r"'edap'\), got .* \(a slot judged against its golden has no cycles"):
            cost_settings({'objective': objective}, 'x', spec='golden')
    for bad, match in (([], 'must be an object with entries of'), ({'objectiv': 'adp'}, 'must be an object with'),
                       ({'delay_limit': 0}, 'settings.delay_limit must be a positive number'),
                       ({'rtlscout_metric': 'asap7'}, 'rtlscout_metric must be an RTLScout cost'),
                       ({'objective_constants': {}}, 'settings.objective_constants is for the objectives')):
        with pytest.raises(DesignDBError, match=match):
            cost_settings(bad, 'x', spec='golden')
    # a benchmark folder: the arm's own entries and the top-level rtlscout_metric, through the same function
    meta = {'lean': {'objective': 'warp', 'delay_limit': 12}, 'sim': {'objective': 'arp', 'keep_registers': True},
            'rtlscout_metric': ASAP7}
    assert folder_cost_settings(meta, 'lean', 'm') == {**NONE, 'objective': 'warp', 'delay_limit': 12,
                                                       'rtlscout_metric': ASAP7}
    assert folder_cost_settings(meta, 'sim', 'm') == {**NONE, 'objective': 'arp', 'keep_registers': True,
                                                      'rtlscout_metric': ASAP7}
    assert folder_cost_settings({}, 'sim', 'm') == NONE


def test_a_cec_slot_ranks_by_its_objective_and_keeps_its_delay_limit(tmp_path):
    db = tmp_path / 'db'; key = register_slot(Adder(), db=db, name='adder8')
    assert 'objective' not in record(db, key)                                # the default CEC: no settings
    depth = cost_design(key, Adder(), db=db)['delay']                        # the golden's AIG depth
    with pytest.raises(DesignDBError, match=f"the golden has delay {depth}, above the slot's delay limit {depth - 1}"):
        freeze_cec_verification(key, settings={'delay_limit': depth - 1}, db=db)
    assert 'delay_limit' not in record(db, key)                              # refused: nothing written
    settings = tmp_path / 'settings.json'
    settings.write_text(json.dumps({'objective': 'adp', 'delay_limit': depth}))
    assert cli(['db', 'set-verification', '--db', str(db), '--slot', 'adder8', '--cec', '--budget', '60',
                '--settings', str(settings)]) == 0                           # freezes, then seeds the golden
    v = record(db, key)
    assert (v['method'], v['spec'], v['objective'], v['delay_limit'], v['keep_registers'], v['budget_s']) == \
        ('cec', 'golden', 'adp', depth, False, 60.0)
    cand = tmp_path / 'cand.v'; cand.write_text(EQUIV_V)
    cost = cost_design(key, cand, db=db)                                     # the slot's own objective
    assert (cost['objective'], cost['metric'], cost['delay_limit']) == ('adp', 'transistors', depth)
    assert cost['adp'] == pytest.approx(cost['area'] * cost['delay'])
    assert cost['best_admitted']['design_id'].startswith('original:')
    with pytest.raises(VerificationFailed, match=f"above the slot's delay limit {depth}"):
        insert_design(key, AdderCarrySave(), source='x', db=db)              # equivalent, but two levels deeper
    assert cli(['db', 'set-verification', '--db', str(db), '--slot', 'adder8', '--cec', '--budget', '90']) == 0
    v = record(db, key)                                                      # the budget set again: they stay
    assert (v['budget_s'], v['objective'], v['delay_limit']) == (90.0, 'adp', depth)
    with pytest.raises(DesignDBError, match='already holds designs, admitted without these settings'):
        freeze_cec_verification(key, settings={'objective': 'area'}, db=db)
    assert record(db, key)['objective'] == 'adp'
    # the flags that do not go together, and a file that is no settings object
    assert cli(['db', 'set-verification', '--db', str(db), '--testbench', '--from', str(tmp_path),
                '--settings', str(settings)]) == 1
    bad = tmp_path / 'bad.json'; bad.write_text('{"objective": "warp"}')
    fresh = tmp_path / 'db2'; register_slot(Adder(), db=fresh, name='adder8')
    assert cli(['db', 'set-verification', '--db', str(fresh), '--slot', 'adder8', '--cec', '--settings', str(bad)]) == 1
    bad.write_text('not json')
    assert cli(['db', 'set-verification', '--db', str(fresh), '--slot', 'adder8', '--cec', '--settings', str(bad)]) == 1
    assert 'objective' not in record(fresh, register_slot(Adder(), db=fresh, name='adder8'))


def test_a_golden_slot_is_measured_by_its_rtlscout_metric(tmp_path, monkeypatch):
    """The setting of the contract slots, on a slot judged against its golden: the gate stamps the measurement, the
    slot's cost and delay limit are in it."""
    rtlscout = fake_rtlscout(monkeypatch); db = tmp_path / 'db'
    key = register_slot(Adder(), db=db, name='adder8')
    settings = {'objective': 'adp', 'delay_limit': 310, 'rtlscout_metric': ASAP7}
    rtlscout['values']['delay'] = 311.0
    with pytest.raises(DesignDBError, match="the golden has delay 311.0, above the slot's delay limit 310"):
        freeze_cec_verification(key, settings=settings, db=db)
    monkeypatch.setitem(sys.modules, 'rtlscout.design_db_score', None)        # RTLScout not importable here
    with pytest.raises(DesignDBError, match='measures its designs with RTLScout .* cannot be imported here'):
        freeze_cec_verification(key, settings=settings, db=db)
    assert 'rtlscout_metric' not in record(db, key)
    rtlscout = fake_rtlscout(monkeypatch)
    v = freeze_cec_verification(key, settings=settings, db=db)
    assert v['rtlscout_metric'] == ASAP7 and rtlscout['calls'] == [ASAP7]     # the golden, measured at the freeze
    seed = seed_original(key, db=db).design_id
    m = metrics(db, key, seed)
    assert m['asap7']['metrics'] == {'area': 30.0, 'delay': 300.0} and {'aig', 'transistors'} <= set(m)
    assert metric_value(m, 'adp', 'asap7') == 9000.0
    assert pick_design(key, objective='adp', db=db).metric == 'asap7'         # the slot's default system
    rtlscout['values'] = {'area': 20.0, 'delay': 310.0}
    cost = cost_design(key, AdderCarrySave(), db=db)
    assert (cost['objective'], cost['metric'], cost['area'], cost['delay'], cost['adp']) == \
        ('adp', 'asap7', 20.0, 310.0, 6200.0)
    assert cost['ratio_to_best'] == round(6200.0 / 9000.0, 4)
    assert cost['not_checked'] == ["the slot's verification (cec)"]
    rtlscout['values']['delay'] = 310.5
    with pytest.raises(VerificationFailed, match="above the slot's delay limit 310 "
                                                 r"\(delay: the delay of the slot's `asap7` measurement"):
        insert_design(key, AdderCarrySave(), source='x', db=db)
    rtlscout['values']['delay'] = 250.0
    r = insert_design(key, AdderCarrySave(), source='agent:rtl-slot', db=db)  # CEC passes, the gate stamps asap7
    assert metrics(db, key, r.design_id)['asap7']['metrics'] == {'area': 20.0, 'delay': 250.0}
    ranking = rank_designs(key, 'adp', db=db)
    assert ranking['metric'] == 'asap7' and [x['design_id'] for x in ranking['ranking']] == [r.design_id, seed]


@needs_verilator
def test_a_simulation_slot_takes_the_same_settings(tmp_path, monkeypatch):
    rtlscout = fake_rtlscout(monkeypatch); db = tmp_path / 'db'
    key = register_slot(Adder(), db=db, name='adder8')
    with pytest.raises(DesignDBError, match='settings.objective must be one of'):
        freeze_sim_verification(key, n_vectors=64, settings={'objective': 'warp'}, db=db)
    v = freeze_sim_verification(key, n_vectors=64, settings={'objective': 'area', 'rtlscout_metric': ASAP7}, db=db)
    assert (v['method'], v['spec'], v['objective'], v['rtlscout_metric']) == ('sim', 'golden', 'area', ASAP7)
    assert record(db, key) == v and len(rtlscout['calls']) == 1
    seed_original(key, db=db)
    rtlscout['values'] = {'area': 25.0, 'delay': 320.0}
    r = insert_design(key, AdderCarrySave(), source='agent:rtl-slot', db=db)   # the frozen vectors judge it
    assert metrics(db, key, r.design_id)['asap7']['metrics'] == {'area': 25.0, 'delay': 320.0}
    assert rank_designs(key, 'area', db=db)['ranking'][0]['design_id'] == r.design_id


@needs_lake
@pytest.mark.parametrize('auto', [False, True])
def test_a_lean_slot_takes_the_same_settings(tmp_path, monkeypatch, auto):
    rtlscout = fake_rtlscout(monkeypatch); db = tmp_path / 'db'
    key = register_slot(Adder(), db=db, name='adder8')
    with pytest.raises(DesignDBError, match='settings.objective must be one of'):
        freeze_lean_verification(key, auto=auto, settings={'objective': 'swacp'}, db=db)
    v = freeze_lean_verification(key, auto=auto, settings={'objective': 'adp', 'rtlscout_metric': ASAP7}, db=db)
    assert (v['method'], v['spec']) == ('lean-sat' if auto else 'lean', 'golden')
    assert (v['objective'], v['keep_registers'], v['rtlscout_metric']) == ('adp', False, ASAP7)
    assert record(db, key) == v and len(rtlscout['calls']) == 1
    seed = seed_original(key, db=db).design_id                                 # the golden: by definition
    assert metric_value(metrics(db, key, seed), 'adp', 'asap7') == 9000.0
