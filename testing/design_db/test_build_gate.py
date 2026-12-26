"""``build()`` through the design DB: ``model()`` is the slot golden, ``elaborate()`` the design under the gate.

Tool-real like test_s1_core: yosys (binary or the pyosys wheel) for the AAG/CEC path. Fresh DB per test.
"""
import re
import shutil

import pytest

import spire.design_db.insert as insert_mod
from spire import IORecord, Input, Output, Register, Simulator, UInt, VerifiedComponent, Wire, build_context
from spire.control_structures import else_, if_
from spire.design_db import DesignDBError, SlotUnverified, VerificationFailed
from spire.design_db.lean.bridge import design_modules
from spire.design_db.store import DB_ENV, VERSION_DIR, DesignDB
from spire.expr import mux

needs_lake = pytest.mark.skipif(shutil.which("lake") is None, reason="Lean tier needs lake on PATH")


class Mul4(VerifiedComponent):
    def __init__(self):
        self.io = IORecord(a=Input(UInt(4)), b=Input(UInt(4)), p=Output(UInt(8)))
        self.build()

    def elaborate(self):
        acc = Wire(UInt(8))
        acc <<= 0
        for i in range(4):
            nxt = Wire(UInt(8))
            nxt <<= acc + mux(self.io.b[i], self.io.a << i, 0)
            acc = nxt
        self.io.p <<= acc

    def model(self):
        self.io.p <<= self.io.a * self.io.b


class WrongMul4(Mul4):
    def elaborate(self):
        self.io.p <<= self.io.a * self.io.b + 1


class Acc(VerifiedComponent):
    def __init__(self):
        self.io = IORecord(inc=Input(UInt(4)), clr=Input(UInt(1)), total=Output(UInt(8)))
        self.build()

    def elaborate(self):
        r = Register(UInt(8), init=0)
        r <<= mux(self.io.clr, 0, r + self.io.inc)
        self.io.total <<= r

    def model(self):
        r = Register(UInt(8), init=0)
        r <<= r + self.io.inc
        self.io.total <<= r
        with if_(self.io.clr):
            r <<= 0
        with else_():
            pass


@pytest.fixture
def db(tmp_path, monkeypatch):
    root = tmp_path / "design_db"
    monkeypatch.setenv(DB_ENV, str(root))
    return root


def _slot(db, key):
    return db / VERSION_DIR / key


def test_register_only_creates_the_slot_with_the_model_as_golden(db):
    with build_context(db=db):
        c = Mul4()
    rec = c.design_db
    slot = _slot(db, rec.spec_key)
    assert rec.slot_name.startswith("Mul4:") and rec.design_id is None
    assert " * " in (slot / "golden.v").read_text()             # the golden is model(), not the shift-add array
    assert (slot / "verification.json").exists()                # combinational: CEC default at registration
    assert not any((slot / "designs").iterdir())
    d = DesignDB.open(db)
    assert d.read_json(d.manifest_path)["slots"][rec.slot_name]["spec_key"] == rec.spec_key
    assert " * " not in c.to_verilog("mul")                      # the instance itself is the implementation graph


def test_verify_gates_elaborate_against_model_and_dedups_on_rebuild(db, monkeypatch):
    calls = []
    real = insert_mod.cec_check
    monkeypatch.setattr(insert_mod, "cec_check", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    with build_context(verify=True, db=db):
        first = Mul4()
        second = Mul4()
    assert first.design_db.method == "cec" and first.design_db.design_id.startswith("build:")
    assert (first.design_db.deduped, second.design_db.deduped) == (False, True)
    assert second.design_db.design_id == first.design_db.design_id
    assert len(calls) == 1                                        # the gate ran once; the rebuild was a hash hit
    designs = _slot(db, first.design_db.spec_key) / "designs"
    assert [p.name for p in designs.iterdir()] == [first.design_db.design_id]
    sim = Simulator(first)
    sim.set("a", 7).set("b", 9)
    sim.eval()
    assert sim.get("p") == 63


def test_model_variant_verifies_the_same_impl_design(db):
    with build_context(verify=True, db=db):
        impl = Mul4()
    with build_context(variant="model", verify=True, db=db):
        model = Mul4()
    assert model.design_db.design_id == impl.design_db.design_id and model.design_db.deduped is True
    assert model.to_ir().variant == "model" and " * " in model.to_verilog("m")


@pytest.mark.parametrize("variant", ["impl", "model"])
def test_clone_reuses_resolved_configuration_for_verification(db, variant):
    offsets = iter([3])  # The configuration source can only be read once.

    class Offset(VerifiedComponent):
        def __init__(self, offset=None):
            self.offset = next(offsets) if offset is None else offset
            self.io = IORecord(a=Input(UInt(4)), y=Output(UInt(5)))
            self.build()

        def clone(self):
            return type(self)(offset=self.offset)

        def elaborate(self):
            self.io.y <<= self.io.a + self.offset

        def model(self):
            self.io.y <<= self.offset + self.io.a

    with build_context(variant, db=db, verify=True):
        comp = Offset()
    assert comp.design_db.method == "cec"
    assert comp.to_ir().variant == variant


def test_clone_cannot_verify_a_component_against_itself(db):
    class InvalidClone(WrongMul4):
        def clone(self):
            return self

    with build_context(db=db, verify=True), pytest.raises(DesignDBError, match=r"clone\(\).*fresh"):
        InvalidClone()


def test_wrong_elaborate_is_rejected_and_nothing_is_admitted(db):
    with build_context(db=db):
        key = Mul4().design_db.spec_key                        # same model -> same slot as WrongMul4
    with pytest.raises(VerificationFailed):
        with build_context(verify=True, db=db):
            WrongMul4()
    assert not any((_slot(db, key) / "designs").iterdir())


def test_gate_runs_are_logged_with_verdict_and_aig_stats(db, tmp_path):
    """Every gate run, insert or advisory verify, pass or fail, leaves one self-contained line in the slot."""
    import json
    with build_context(db=db):
        key = Mul4().design_db.spec_key
    with build_context(verify=True, db=db):
        Mul4()                                                 # PASS, admitted
    with pytest.raises(VerificationFailed):
        with build_context(verify=True, db=db):
            WrongMul4()                                        # FAIL
    wrong = tmp_path / "wrong.v"
    wrong.write_text("module wrong(input [3:0] a, input [3:0] b, output [7:0] p); assign p = a * b + 8'd1; endmodule\n")
    with pytest.raises(VerificationFailed):
        insert_mod.check_design(key, wrong, db=db)             # FAIL, advisory
    assert insert_mod.check_design(key, _slot(db, key) / "golden.v", db=db)["verdict"] == "PASS"
    recs = [json.loads(l) for l in (_slot(db, key) / "gate_log.jsonl").read_text().splitlines()]
    assert [(r["kind"], r["verdict"]) for r in recs] == [("insert", "PASS"), ("insert", "FAIL"), ("verify", "FAIL"),
                                                         ("verify", "PASS")]
    for r in recs:
        assert r["method"] == "cec" and r["budget_s"] > 0 and r["ts"] > 0 and len(r["struct_hash"]) == 64
        assert r["aig_nodes"] > 0 and r["aig_depth"] > 0
        assert ("error" in r) == (r["verdict"] == "FAIL") and ("reason" in r) == (r["verdict"] == "FAIL")
    assert recs[1]["error"] == "VerificationFailed" and recs[2]["path"] == str(wrong.resolve()) and recs[0]["source"]
    assert len(list((_slot(db, key) / "designs").iterdir())) == 1


def _append_gate_runs(args):
    root, key, n = args
    d = DesignDB(root)
    for i in range(n):
        insert_mod._log_gate(d, key, "insert", f"/w/d{i}.py", ["aag 0 0 0 0 0"], "cec", 300.0,
                             VerificationFailed("x" * 200) if i % 2 else None, source="t")


def test_gate_log_survives_parallel_writers(db):
    """Parallel gate runs append whole records: one locked write per line, never interleaved."""
    import json
    import multiprocessing as mp
    key = "d" * 64
    DesignDB(db).slot_dir(key).mkdir(parents=True)
    with mp.get_context("fork").Pool(8) as pool:
        pool.map(_append_gate_runs, [(str(db), key, 100)] * 8)
    recs = [json.loads(l) for l in (_slot(db, key) / "gate_log.jsonl").read_text().splitlines()]
    assert len(recs) == 800 and sum(r["verdict"] == "FAIL" for r in recs) == 400
    assert all(r["reason"] == "x" * 200 for r in recs if r["verdict"] == "FAIL")


def test_slot_name_is_a_permanent_binding(db):
    class Named(Mul4):
        slot_name = "mul4"

    class Other(Named):
        def model(self):
            self.io.p <<= self.io.a + self.io.b                    # a different spec under the same name

    with build_context(db=db):
        assert Named().design_db.slot_name == "mul4"
        with pytest.raises(DesignDBError, match="permanent"):
            Other()


def test_db_pass_needs_io_before_build(db):
    class Late(VerifiedComponent):
        def __init__(self):
            self.a, self.b, self.p = Input(UInt(4), name="a"), Input(UInt(4), name="b"), Output(UInt(8), name="p")
            self.build()
            self.io = IORecord(a=self.a, b=self.b, p=self.p)

        def elaborate(self):
            self.p <<= self.a * self.b

        def model(self):
            self.p <<= self.a * self.b

    with pytest.raises(DesignDBError, match="self.io"):
        with build_context(db=db):
            Late()


@needs_lake
def test_lean_proof_selects_the_lean_tier_and_closes_the_autoproof_loop(db, tmp_path):
    """Defining lean_proof() makes a fresh slot Lean-gated. First build: no proof yet -> the oracle is frozen, the
    proof workspace is written and the error names the file to write. Second build with the proof -> admitted."""
    proof_text = {}

    class Proven(Mul4):
        def lean_proof(self):
            return proof_text.get("lean")                     # None on the first build

    ws = tmp_path / "ws"
    with pytest.raises(VerificationFailed, match=r"no proof given; workspace written") as e:
        with build_context(verify=True, db=db, workspace=ws):
            Proven()
    hash10 = re.search(r"D([0-9a-f]{10})_Proof\.lean", str(e.value)).group(1)
    circ, proof = design_modules(hash10)
    assert (ws / f"{circ}.lean").exists() and (ws / "GoldenCircuit.lean").exists()
    with build_context(db=db):
        key = Mul4().design_db.spec_key                    # same model -> same slot, now Lean-gated
    d = DesignDB.open(db)
    assert d.read_json(d.slot_dir(key) / "verification.json")["method"] == "lean"
    assert not any((d.slot_dir(key) / "designs").iterdir())

    proof_text["lean"] = f"""import {circ}
import Spec
import Std.Tactic
open SpireSemantics Interface
namespace {proof}
theorem implements : Spec.Correct {circ}.eval := by
  intro i
  apply Outputs.ext <;> (simp only [{circ}.eval, GoldenCircuit.eval]; spire_unfold; bv_decide)
end {proof}
"""
    with build_context(verify=True, db=db):
        c = Proven()
    assert c.design_db.method == "lean" and c.design_db.design_id == f"build:{hash10}"
    assert (d.slot_dir(key) / "designs" / c.design_db.design_id / "lean" / f"{proof}.lean").exists()


@needs_lake
def test_lean_proof_on_a_sim_frozen_slot_is_refused(db):
    """The oracle is immutable: a class with a proof cannot be gated into a slot frozen with another method."""
    with build_context(db=db):
        key = Mul4().design_db.spec_key
    d = DesignDB.open(db)
    d.write_json(d.slot_dir(key) / "verification.json", {"schema": 2, "method": "sim", "spec": "golden"})

    class Proven(Mul4):
        def lean_proof(self):
            return None

    with pytest.raises(DesignDBError, match="frozen with 'sim'"):
        with build_context(verify=True, db=db):
            Proven()


def test_sequential_slot_without_oracle_stays_unverified(db):
    with pytest.raises(SlotUnverified):
        with build_context(verify=True, db=db):
            Acc()


@pytest.mark.skipif(shutil.which("verilator") is None, reason="sim tier needs verilator on PATH")
def test_sequential_slot_freezes_the_sim_tier_on_first_use(db):
    with build_context(verify=True, db=db, tier="sim"):
        c = Acc()
    assert c.design_db.method == "sim" and c.design_db.design_id.startswith("build:")


class Mul4Spec(VerifiedComponent):
    """The inheritance pattern: model() and slot_name live in a spec base class, implementations subclass it."""
    slot_name = "mul4"

    def __init__(self):
        self.io = IORecord(a=Input(UInt(4)), b=Input(UInt(4)), p=Output(UInt(8)))
        self.build()

    def model(self):
        self.io.p <<= self.io.a * self.io.b


class ShiftAdd4(Mul4Spec):
    def elaborate(self):
        acc = Wire(UInt(8))
        acc <<= 0
        for i in range(4):
            nxt = Wire(UInt(8))
            nxt <<= acc + mux(self.io.b[i], self.io.a << i, 0)
            acc = nxt
        self.io.p <<= acc


class PartialProducts4(Mul4Spec):
    def elaborate(self):
        pps = [mux(self.io.b[i], self.io.a << i, 0) for i in range(4)]
        self.io.p <<= (pps[0] + pps[1]) + (pps[2] + pps[3])         # a different structure, the same function


def test_implementations_sharing_a_spec_base_class_fill_one_slot(db):
    """Two subclasses of one spec class land in the same slot (the key hashes the model, not the class) and are
    admitted as two designs; the golden is the model's Verilog."""
    with build_context(verify=True, db=db):
        a, b = ShiftAdd4(), PartialProducts4()
    assert a.design_db.spec_key == b.design_db.spec_key
    assert a.design_db.slot_name == b.design_db.slot_name == "mul4"
    assert a.design_db.design_id != b.design_db.design_id
    assert (a.design_db.deduped, b.design_db.deduped) == (False, False)
    slot = _slot(db, a.design_db.spec_key)
    assert sorted(p.name for p in (slot / "designs").iterdir()) == sorted([a.design_db.design_id,
                                                                            b.design_db.design_id])
    assert " * " in (slot / "golden.v").read_text()
