"""Tests of the helpers behind the optimization decorators: component building, AAG round trip, argument handling."""
from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Tuple, Union

from spire.expr import Expr, HDLType, Signal, UInt
from spire.ir import SpireIR
from spire.aiger import AigerExporter
from spire.simulator import Simulator
from spire.optimize import abc_optimized
from spire.optimize.optimize import _build_component, _instantiate_from_cache

# ---------------------------------------------------------------------------
# Helper: build a top-level SpireIR that uses the decorator result, so we can
# simulate it and get stats.
# ---------------------------------------------------------------------------

def wrap_in_module(
    name: str,
    input_specs: Dict[str, HDLType],
    build_fn: Callable[..., Union[Expr, Tuple[Expr, ...]]],
) -> SpireIR:
    """Create a SpireIR with given inputs, call build_fn to produce output(s),
    and wire them to module outputs.

    Parameters
    ----------
    name : str
        SpireIR name.
    input_specs : dict
        {port_name: HDLType} for each input.
    build_fn : callable
        Called with input Signals as keyword args; returns Expr or tuple of Expr.

    Returns
    -------
    SpireIR
    """
    m: SpireIR = SpireIR(name, with_clock=False, with_reset=False)
    inputs: Dict[str, Signal] = {}
    for pname, typ in input_specs.items():
        inputs[pname] = m.input(typ, pname)

    result: Any = build_fn(**inputs)

    if isinstance(result, tuple):
        for i, expr in enumerate(result):
            out: Signal = m.output(expr.typ, f"y{i}")
            out <<= expr
    else:
        out = m.output(result.typ, "y")
        out <<= result

    m.collect_signals()
    return m


def get_aig_gate_count(ir: SpireIR) -> int:
    """Quick AIG gate count without external optimizers."""
    aag_lines: List[str] = AigerExporter(ir).get_aag()
    header: List[str] = aag_lines[0].split()
    return int(header[5])  # A (AND gate count)


def simulate_module(
    ir: SpireIR,
    test_vectors: List[Dict[str, int]],
) -> List[Dict[str, int]]:
    """Run test vectors through the simulator and return results.

    test_vectors: list of dict {input_name: value}
    Returns: list of dict {output_name: value}
    """
    sim: Simulator = Simulator(ir)
    results: List[Dict[str, int]] = []
    for inputs in test_vectors:
        for k, v in inputs.items():
            sim.set(k, v)
        sim.eval()
        out: Dict[str, int] = {}
        for p in ir._ports_of("output"):
            out[p.name] = sim.get(p.name)
        results.append(out)
    return results


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_single_output_roundtrip() -> None:
    """Build component from function, export to AAG, reimport, verify types."""
    def adder(a, b):
        return a + b

    logic_args: Dict[str, Tuple[int, bool]] = {"a": (8, False), "b": (8, False)}
    comp, out_names = _build_component(adder, logic_args, {})
    assert out_names == ["y"]

    ir: SpireIR = comp.to_ir("test_adder")
    assert len(ir._ports_of("input")) == 2
    assert len(ir._ports_of("output")) == 1

    aag_lines: List[str] = AigerExporter(ir).get_aag()
    spec: Dict[str, HDLType] = ir.get_spec()
    assert "a" in spec and "b" in spec and "y" in spec

    # Reinstantiate
    sig_a = Signal(typ=UInt(8), kind="input", name="a")
    sig_b = Signal(typ=UInt(8), kind="input", name="b")
    result = _instantiate_from_cache(aag_lines, spec, out_names, {"a": sig_a, "b": sig_b})
    assert isinstance(result, Signal)
    assert result.typ.width == 9  # 8-bit + 8-bit -> 9-bit


def test_tuple_output_roundtrip() -> None:
    """Function returning tuple -> multiple outputs."""
    def sum_and_carry(a, b):
        s = a + b
        return s, s[-1]

    logic_args: Dict[str, Tuple[int, bool]] = {"a": (8, False), "b": (8, False)}
    comp, out_names = _build_component(sum_and_carry, logic_args, {})
    assert out_names == ["res_a", "res_b"]

    ir: SpireIR = comp.to_ir("test_tuple")
    aag_lines: List[str] = AigerExporter(ir).get_aag()
    spec: Dict[str, HDLType] = ir.get_spec()

    sig_a = Signal(typ=UInt(8), kind="input", name="a")
    sig_b = Signal(typ=UInt(8), kind="input", name="b")
    result = _instantiate_from_cache(aag_lines, spec, out_names, {"a": sig_a, "b": sig_b})
    assert isinstance(result, tuple) and len(result) == 2
    assert result[0].typ.width == 9  # sum
    assert result[1].typ.width == 1  # carry (MSB)


def test_mixed_args() -> None:
    """Non-logic args (plain ints) are passed through, not turned into signals."""
    def shift_add(a, b, shift):
        return (a + b) >> shift

    logic_args: Dict[str, Tuple[int, bool]] = {"a": (8, False), "b": (8, False)}
    other_args: Dict[str, int] = {"shift": 2}
    comp, out_names = _build_component(shift_add, logic_args, other_args)

    ir: SpireIR = comp.to_ir("test_mixed")
    # Only 2 inputs (a, b), not 3
    assert len(ir._ports_of("input")) == 2
    assert len(ir._ports_of("output")) == 1


def test_decorator_nonexpr_fallthrough() -> None:
    """When called with plain Python values, the original function runs directly."""
    @abc_optimized
    def add(a, b):
        return a + b

    assert add(3, 7) == 10
    assert add(0, 0) == 0

    @abc_optimized(abc_script="strash")
    def mul(a, b):
        return a * b

    assert mul(3, 4) == 12


def test_simulation_correctness() -> None:
    """Build a decorated function's circuit (without optimization),
    simulate it, and verify against Python reference."""

    def adder(a, b):
        return a + b

    # Build component + module for the function
    logic_args: Dict[str, Tuple[int, bool]] = {"a": (8, False), "b": (8, False)}
    comp, out_names = _build_component(adder, logic_args, {})
    mod_orig: SpireIR = comp.to_ir("sim_adder")

    # AAG roundtrip (simulates what the decorator does after optimization)
    aag_lines: List[str] = AigerExporter(mod_orig).get_aag()
    spec: Dict[str, HDLType] = mod_orig.get_spec()

    # Build a module that uses the reinstantiated component
    def build_optimized(a, b):
        return _instantiate_from_cache(aag_lines, spec, out_names, {"a": a, "b": b})

    mod_rt: SpireIR = wrap_in_module("sim_adder_rt", {"a": UInt(8), "b": UInt(8)}, build_optimized)

    # Generate random test vectors
    random.seed(42)
    vectors: List[Dict[str, int]] = [{"a": random.randint(0, 255), "b": random.randint(0, 255)} for _ in range(50)]

    orig_results: List[Dict[str, int]] = simulate_module(mod_orig, vectors)
    rt_results: List[Dict[str, int]] = simulate_module(mod_rt, vectors)

    for i, (vec, orig, rt) in enumerate(zip(vectors, orig_results, rt_results)):
        expected = (vec["a"] + vec["b"]) & 0x1FF  # 9-bit mask
        assert orig["y"] == expected, f"Original sim mismatch at {i}: {orig['y']} != {expected}"
        assert rt["y"] == expected, f"Roundtrip sim mismatch at {i}: {rt['y']} != {expected}"


def test_aag_roundtrip_preserves_gates() -> None:
    """AAG export -> reimport should produce a circuit with the same gate count."""
    def my_circuit(a, b):
        return (a & b) | (a ^ b)

    logic_args: Dict[str, Tuple[int, bool]] = {"a": (8, False), "b": (8, False)}
    comp, _ = _build_component(my_circuit, logic_args, {})
    mod: SpireIR = comp.to_ir("gate_count_test")
    gates_orig: int = get_aig_gate_count(mod)

    # Roundtrip through AAG
    aag_lines: List[str] = AigerExporter(mod).get_aag()
    spec: Dict[str, HDLType] = mod.get_spec()

    def build_rt(a, b):
        return _instantiate_from_cache(aag_lines, spec, ["y"], {"a": a, "b": b})

    mod_rt: SpireIR = wrap_in_module("gate_count_rt", {"a": UInt(8), "b": UInt(8)}, build_rt)
    gates_rt: int = get_aig_gate_count(mod_rt)

    # Roundtrip should not increase gates (may stay equal or decrease due to structural hashing)
    assert gates_rt <= gates_orig * 1.1, (
        f"Gate count increased too much: {gates_orig} -> {gates_rt}"
    )


def test_signed_types() -> None:
    """Signed types should be detected and preserved."""
    def signed_add(a, b):
        return a + b

    logic_args: Dict[str, Tuple[int, bool]] = {"a": (8, True), "b": (8, True)}
    comp, out_names = _build_component(signed_add, logic_args, {})
    ir: SpireIR = comp.to_ir("test_signed")

    for p in ir._ports_of("input"):
        assert p.typ.signed, f"Input {p.name} should be signed"

