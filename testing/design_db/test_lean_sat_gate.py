"""lean-sat tier: the gate proves each candidate with a fixed whole-design bv_decide template
(SAT-as-CEC) — no proof authored or accepted. Combinational only. Requires `lake`."""
from __future__ import annotations
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from spire.design_db import (check_design, freeze_lean_verification, register_slot, seed_original)
from spire.design_db.store import DesignDBError
from spire.design_db.verify import ProofFailed, VerificationFailed

pytestmark = pytest.mark.lean   # needs lake: CI runs `pytest -m "not lean"`; run locally with `pytest -m lean`
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
needs_lake = pytest.mark.skipif(shutil.which("lake") is None, reason="lean-sat needs lake on PATH")


def _candidates():
    spec = importlib.util.spec_from_file_location("mmac_candidates", HERE / "mmac_candidates.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _design(tmp: Path, name: str, expr: str) -> Path:
    p = tmp / f"{name}.py"
    p.write_text(f"import sys\nsys.path.insert(0, {str(HERE)!r})\nfrom mmac_candidates import *\ndef build():\n    return {expr}\n")
    return p


@pytest.fixture(scope="module")
def sat_slot(tmp_path_factory):
    db = tmp_path_factory.mktemp("db"); c = _candidates()
    key = register_slot(c.CANDIDATES["BalancedMmac"](), db=db, name="mmac")
    v = freeze_lean_verification(key, auto=True, db=db)
    assert (v["method"], v["spec"]) == ("lean-sat", "golden")
    assert "proof_check" not in v
    seed_original(key, db=db)
    return dict(db=db, key=key, files=tmp_path_factory.mktemp("designs"))


@needs_lake
def test_correct_candidate_passes_without_a_proof(sat_slot):
    design = _design(sat_slot["files"], "left", 'CANDIDATES["LeftDeepMmac"]()')
    ev = check_design(sat_slot["key"], design, db=sat_slot["db"])   # no proof= : the gate generates it
    assert ev["axioms"] and "sorry" not in " ".join(ev["axioms"]).lower()


@needs_lake
def test_wrong_candidate_is_rejected(sat_slot):
    MISWIRED = (
        "from spire.arithmetic.int_arithmetic_config import build_adder, build_multiplier\n"
        "from spire.composite.array import Array\nfrom spire.expr import Signal\n"
        "class Bad(LeftDeepMatmulAccumulate):\n"
        "    def elaborate(self):\n        rows=[]\n"
        "        for i in range(self.cfg.dims.dim_m):\n            row=[]\n"
        "            for j in range(self.cfg.dims.dim_n):\n"
        "                ps=[build_multiplier(self.A[i,k], self.B[k,0], self.cfg.mult_cfg) for k in range(self.cfg.dims.dim_k)]\n"
        "                dot=ps[0]\n"
        "                for p in ps[1:]: dot=build_adder(dot,p,self.cfg.add_cfg)\n"
        "                acc=build_adder(self.C[i,j],dot,self.cfg.add_cfg)\n"
        "                y=Signal(name=f'y_{i}_{j}',typ=self.io_hdl_type(acc.typ.width),kind='output'); y<<=acc\n"
        "                row.append(y)\n            rows.append(Array(row))\n        self.Y=Array(rows)\n")
    p = sat_slot["files"] / "bad.py"
    p.write_text(f"import sys\nsys.path.insert(0, {str(HERE)!r})\nfrom mmac_candidates import *\n{MISWIRED}"
                 "def build():\n    return Bad(CFG, signed_io_type=True)\n")
    with pytest.raises(ProofFailed):
        check_design(sat_slot["key"], p, db=sat_slot["db"])


@needs_lake
def test_user_supplied_proof_is_rejected(sat_slot, tmp_path):
    design = _design(sat_slot["files"], "left2", 'CANDIDATES["LeftDeepMmac"]()')
    bogus = tmp_path / "D.lean"; bogus.write_text("theorem implements : True := trivial\n")
    with pytest.raises(VerificationFailed, match="verify automatically"):
        check_design(sat_slot["key"], design, proof=bogus, db=sat_slot["db"])


def test_lean_sat_rejects_sequential_slots(tmp_path):
    """The whole-design template is combinational (Outputs.ext / eval); sequential slots can't use it."""
    from spire import IORecord, Input, Output, Register, UInt
    from spire.component import Component
    class Seq(Component):
        def __init__(self):
            self.io = IORecord(clk=Input(UInt(1)), a=Input(UInt(8)), y=Output(UInt(8))); self.elaborate()
        def elaborate(self):
            r = Register(UInt(8), clock=self.io.clk); r.d <<= self.io.a; self.io.y <<= r.q
    try:
        key = register_slot(Seq(), db=tmp_path, name="seq")
    except Exception:
        pytest.skip("sequential registration unsupported in this build")
    with pytest.raises(DesignDBError, match="combinational"):
        freeze_lean_verification(key, auto=True, db=tmp_path)
