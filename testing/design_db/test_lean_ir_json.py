"""The host must regenerate the circuit from data, including structured and sequential designs."""
import json
import sys
from pathlib import Path

import pytest

from spire.backends.lean import LeanExportOptions
from spire.design_db.insert import _candidate_aag
from spire.design_db.keys import normalize
from spire.design_db.lean.ir_json import decode, encode
from spire.design_db.store import DesignDBError
from spire.expr import Const, UInt
from spire.ir import SpireIR
from spire.simulator import Simulator
from spire.structured import Fold, IRComposite, Scan, apply_at, cons, head, tail

sys.path.insert(0, str(Path(__file__).parent))
from lean_matmul_helper import bits_components, mac_components, opzoo_component
from test_structured_trace import compress, mul3, translate


def word_fold(kind):
    from spire.expr import fit_width
    ir = SpireIR("dot")
    pairs = IRComposite([[ir.input(UInt(8), f"a{i}"), ir.input(UInt(8), f"b{i}")] for i in range(3)])

    def step(acc, pair):
        return cons(fit_width(head(acc) + head(pair) * head(tail(pair)), UInt(18)), [])

    result = kind(step, IRComposite([Const(0, UInt(18))]), pairs)
    out = ir.output(UInt(18), "result")
    out <<= result[0] if kind is Fold else result[3, 0]
    return ir


@pytest.mark.parametrize("build", [lambda: bits_components()[1], mac_components()["golden"], mac_components()["split"],
                                    opzoo_component,
                                    lambda: mul3(lambda h, k: apply_at(h, k, compress)),
                                    lambda: word_fold(Fold), lambda: word_fold(Scan)])
def test_round_trip(build, tmp_path):
    ir = normalize(build())
    copy, constants = decode(encode(ir, {"WORST_CYCLES": 75}))
    assert constants == {"WORST_CYCLES": 75}

    def outputs(n):
        lean = translate(n)
        v = tmp_path / "candidate.v"
        v.write_text(n.to_verilog())
        return lean, _candidate_aag(v, tmp_path)

    assert outputs(ir) == outputs(copy)


@pytest.mark.parametrize("bad", [["unknown"], ["binary", [8, False, False], "invalid", 1, 2],
                                  ["signal", [8, False, False], "input", "invalid name", False, False, False, None, None]])
def test_reject_invalid_graph(bad):
    payload = json.loads(encode(normalize(bits_components()[0]), {}))
    payload["nodes"][payload["ports"][0]] = bad
    with pytest.raises(DesignDBError, match="invalid elaborated IR"):
        decode(json.dumps(payload))


@pytest.mark.parametrize("index, expected, reason", [
    (slice(None, None, -1), 8, "step -1"),
    (slice(None, None, 2), 1, "step 2"),
    (slice(-2, None), 0, "nonnegative"),
    (slice(None, -1), 1, "nonnegative"),
    (-1, 0, "nonnegative"),
])
def test_unsupported_structured_indices_fail_before_export(index, expected, reason):
    ir = SpireIR("Select")
    x = ir.input(UInt(4), "x")
    selected = IRComposite([x[i] for i in range(4)])[index]
    y = ir.output(UInt(selected.typ.width), "y")
    y <<= selected
    with pytest.raises(ValueError, match=reason):
        ir.to_lean()
    with pytest.raises(ValueError, match=reason):
        encode(ir, {})
    assert "def eval" in ir.to_lean(options=LeanExportOptions(flat=True))
    assert Simulator(ir).set("x", 1).get("y") == expected
    assert "module Select" in ir.to_verilog()


def test_reject_invalid_clock_and_contract_constants():
    payload = json.loads(encode(normalize(bits_components()[0]), {}))
    payload["clk"] = payload["ports"][0]
    with pytest.raises(DesignDBError, match="framework port"):
        decode(json.dumps(payload))
    payload["clk"] = None
    payload["constants"] = {"WORST_CYCLES": "zero"}
    with pytest.raises(DesignDBError, match="natural number"):
        decode(json.dumps(payload))


@pytest.mark.parametrize("port", ["clk", "rst"])
def test_reject_missing_inferred_port(port):
    ir = SpireIR("sequential")
    y = ir.output(UInt(4), "y")
    r = ir.reg(UInt(4), "r")
    r <<= r + 1
    y <<= r
    payload = json.loads(encode(ir, {}))
    index = payload[port]
    payload[port] = None
    payload["ports"].remove(index)
    payload["signals"].remove(index)
    with pytest.raises(DesignDBError, match="inconsistent clock or reset"):
        decode(json.dumps(payload))


def test_feedback_preserves_expression_identity_and_wire_name():
    from spire.expr import flat_emit

    ir = SpireIR("feedback")
    x = ir.input(UInt(4), "x")
    y = ir.output(UInt(4), "y")
    state = ir.reg(UInt(4), "state", init=0)
    with flat_emit():
        update = state ^ x
        update._suggested_name = "update"
        state <<= update
        y <<= update

    restored, _ = decode(encode(ir, {}))
    signals = {s.name: s for s in restored._signals}
    assert signals["state"]._driver is signals["y"]._driver
    assert signals["y"]._driver._suggested_name == "update"
    assert restored.to_verilog() == ir.to_verilog()
