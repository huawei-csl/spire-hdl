"""Selection: the cycle objectives of task-level slots. `arp` = area × mean cycles × delay, `warp` = area ×
worst-case cycles × delay, the cycles from the blocks the gate writes (`testbench`, `worst_cycles`), area and delay
from the measurement system. A design without the cycles is not eligible. No lake, no simulator."""
from __future__ import annotations
import json

import pytest

from spire.design_db import DesignDB, pick_design
from spire.design_db.cli import main
from spire.design_db.select import design_cycles, metric_value, rank_designs

KEY = "c" * 64


def aig(area: int, delay: int) -> dict:
    return {"aig": {"metrics": {"aig_nodes": area, "aig_depth": delay},
                    "objectives": {"area": "aig_nodes", "delay": "aig_depth"}}}


DESIGNS = {   # design id -> metrics.json
    "agent:a": {**aig(100, 10), "testbench": {"cycles_mean": 10.0}, "worst_cycles": {"value": 30, "kind": "proved"}},
    "agent:b": {**aig(200, 10), "testbench": {"cycles_mean": 4.0}, "worst_cycles": {"value": 20, "kind": "proved"}},
    "agent:c": {**aig(50, 10), "testbench": {"cycles_mean": 30.0}},                   # no worst case
    "agent:d": aig(10, 10),                                                           # no testbench (not a contract)
}


@pytest.fixture
def db(tmp_path):
    d = DesignDB.open(tmp_path / "db")
    for design_id, metrics in DESIGNS.items():
        ddir = d.slot_dir(KEY) / "designs" / design_id
        ddir.mkdir(parents=True)
        (ddir / "provenance.json").write_text(json.dumps({"source": design_id.split(":")[0], "struct_hash": design_id}))
        (ddir / "metrics.json").write_text(json.dumps(metrics))
    return tmp_path / "db"


def test_arp_and_warp_are_area_cycles_delay():
    m = DESIGNS["agent:a"]
    assert design_cycles(m, "arp") == 10.0 and design_cycles(m, "warp") == 30
    assert metric_value(m, "arp", "aig") == 100 * 10.0 * 10 and metric_value(m, "warp", "aig") == 100 * 30 * 10
    assert metric_value(DESIGNS["agent:c"], "warp", "aig") is None                 # not eligible
    assert metric_value(DESIGNS["agent:d"], "arp", "aig") is None
    tech = {**m, "asap7": {"metrics": {"area_um2": 5.0, "delay_ps": 400.0},
                           "objectives": {"area": "area_um2", "delay": "delay_ps"}}}
    assert metric_value(tech, "warp", "asap7") == 5.0 * 30 * 400.0                  # any system's area and delay


def test_selection_by_arp_and_warp(db):
    assert pick_design(KEY, objective="arp", metric="aig", db=db).design_id == "agent:b"     # 8 000
    assert pick_design(KEY, objective="warp", metric="aig", db=db).design_id == "agent:a"    # 30 000
    assert pick_design(KEY, objective="area", metric="aig", db=db).design_id == "agent:d"    # unchanged


def test_ranking_by_a_cycle_objective(db, capsys):
    r = rank_designs(KEY, "arp", metric="aig", db=db)
    assert r["metric"] == "aig" and [row["design_id"] for row in r["ranking"]] == ["agent:b", "agent:a", "agent:c"]
    assert r["ranking"][0] == {"design_id": "agent:b", "source": "agent", "arp": 8000.0, "area": 200, "delay": 10,
                               "cycles": 4.0}
    assert r["unmeasured"] == ["agent:d"]                                            # no testbench block
    assert rank_designs(KEY, "warp", metric="aig", db=db)["unmeasured"] == ["agent:c", "agent:d"]
    with pytest.raises(Exception, match="not available"):
        rank_designs(KEY, "arp", metric="asap7", db=db)                             # nothing scored there yet
    assert main(["db", "show", KEY, "--objective", "warp", "--metric", "aig", "--db", str(db)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [row["design_id"] for row in out["ranking"]["ranking"]] == ["agent:a", "agent:b"]
