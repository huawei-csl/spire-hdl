"""`to_verilog(simplify=True)` must not change what a design computes. It rewrites the design in place, so every check
takes the original values first and then compares them with the simplified design in the simulator, the Verilog and the
AIGER export."""
from __future__ import annotations

import random

import pytest

from spire.expr import Const, SInt, UInt, as_expr, cat, fit_width, mux, reinterpret, with_type
from spire.passes.simplify import _fold_op2
from spire.simulator import Simulator

from .harness import (aiger_roundtrip, exhaustive, fresh_ir, gen_random_module, mask, output_like,
                      random_vectors)
from .ieee_eval import VlogModule


def _outputs(target, inputs, vectors, widths):
    rows = []
    for vec in vectors:
        for n, v in zip(inputs, vec):
            target.set(n, v)
        rows.append([target.get(n) & mask(w) for n, w in widths.items()])
    return rows


def diff_simplify(m, inputs, vectors, **options):
    """[(stage, vec, original, simplified), ...]: empty if simplification changed nothing."""
    widths = {n: t.width for n, t in m.get_spec().items() if n.startswith("y")}
    want = _outputs(Simulator(m), inputs, vectors, widths)
    text = m.to_verilog(simplify=True, **options)
    stages = {"simulator": Simulator(m), "verilog": VlogModule(text), "aiger": Simulator(aiger_roundtrip(m))}
    return [(stage, vec, w, g) for stage, target in stages.items()
            for vec, w, g in zip(vectors, want, _outputs(target, inputs, vectors, widths)) if w != g]


def _s(e):
    return reinterpret(e, SInt(e.typ.width))


def _g(e):
    """A signed 1-bit value made by a truncating resize, whose type is also flagged Boolean."""
    return fit_width(_s(e), SInt(1))


def _k(value, width):
    return Const(value, UInt(width))


def _table(s, a, b):
    """A full 4-entry cascade, the shape `balance_mux_trees` rewrites, with arms of both signednesses."""
    return mux(s == 0, a, mux(s == 1, a - b, mux(s == 2, _s(b), mux(s == 3, b, a))))


# Inputs: a, b are UInt(3), s is UInt(2).
SHAPES = {
    # the driver of a retyping wire has another value
    "retype_widened": lambda a, b, s: fit_width(_s(a), SInt(8)),
    "retype_const_widened": lambda a, b, s: fit_width(_s(_k(7, 3)), SInt(8)),
    "retype_const_arm": lambda a, b, s: mux(s[0], _s(_k(7, 3)), a),
    "retype_same_bits_mux": lambda a, b, s: mux(s[0], _s(a), a),
    "retype_same_bits_compare": lambda a, b, s: _s(a) == a,
    "retype_same_bits_sub": lambda a, b, s: _s(a) - a,
    "retype_truncated_const": lambda a, b, s: with_type(_k(13, 4), SInt(3)) + a,
    # a full-width slice of a signed value is unsigned
    "full_slice_of_signed": lambda a, b, s: fit_width((a - b)[0:4], UInt(8)),
    # identities whose operand is narrower than the result, under parents that see the width
    "add0_top_bit": lambda a, b, s: (a + 0)[3],
    "sub0_top_bit": lambda a, b, s: (a - 0)[3],
    "add0_not": lambda a, b, s: ~(a + 0),
    "sub0_not": lambda a, b, s: ~(a - 0),
    "sub0_cat": lambda a, b, s: cat(a - 0, b),
    "mul1_cat": lambda a, b, s: cat(a * 1, b),
    "signed_add0_shr": lambda a, b, s: (_s(a) + 0) >> 1,
    "signed_and_self": lambda a, b, s: fit_width(_s(a) & _s(a), UInt(8)),
    "signed_or_const": lambda a, b, s: (_s(a) | -2) + b,
    "signed_xor0": lambda a, b, s: (_s(a) ^ (as_expr(-1) - as_expr(-1))) + b,
    "signed_and_all_ones": lambda a, b, s: (_s(a) & -1) + b,
    "mixed_and_all_ones": lambda a, b, s: (_s(a) & 7) + b,
    "signed_xor_shr": lambda a, b, s: ((_s(a) ^ _s(b)) >> 1) + b,
    "const_selector_cat": lambda a, b, s: cat(mux(as_expr(1), a, a + b), b),
    "const_selector_signed": lambda a, b, s: ~mux(as_expr(0), a - b, a),
    # shift amounts are unsigned patterns
    "shl_by_negative_const": lambda a, b, s: (_k(1, 8) << (as_expr(3) - as_expr(5))) + a,
    "shr_by_negative_const": lambda a, b, s: (_k(200, 8) >> (as_expr(3) - as_expr(5))) + a,
    "shl_by_retyped_const": lambda a, b, s: (_k(1, 8) << _s(_k(3, 2))) + a,
    "shl_past_width": lambda a, b, s: (_k(3, 8) << _s(_k(17, 5))) + a,
    "shr_signed_const": lambda a, b, s: (as_expr(-100) >> _s(_k(3, 2))) + a,
    # guard substitution with a signed 1-bit selector
    "signed_selector_guard": lambda a, b, s: mux(_s(s[0]), mux(_s(s[0]) | s[1], a - b, a), mux(_s(s[0]), a, b)),
    "signed_resized_guard": lambda a, b, s: mux(_g(a), mux(_g(a) < _s(b[0]), a, b), s),
    "signed_resized_guard_arith": lambda a, b, s: mux(_g(a), mux((_g(a) + _s(b)) < 0, a, b), s),
    "mux_table": lambda a, b, s: _table(s, a, b),
    "mux_table_not": lambda a, b, s: ~_table(s, a, b),
}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("balance", [False, True], ids=["plain", "balanced"])
def test_simplify_keeps_values(shape, balance):
    m = fresh_ir(f"simp_{shape}")
    a, b, s = m.input(UInt(3), "a"), m.input(UInt(3), "b"), m.input(UInt(2), "s")
    e = SHAPES[shape](a, b, s)
    output_like(m, e, "y0")
    output_like(m, fit_width(e, SInt(e.typ.width + 3)), "y1")       # the parent sees the type, not only the bits
    bad = diff_simplify(m, "abs", exhaustive(3, 3, 2), balance_mux_trees=balance, balance_mux_min_n=4)
    assert not bad, f"{len(bad)} mismatches; first: {bad[0]}"


def test_folding_a_huge_shift_amount():
    for op in ("<<", ">>"):
        assert _fold_op2(_k(3, 8), _k(1 << 40, 41), op, UInt(8)).value == 0


@pytest.mark.parametrize("signed_ok", [False, True], ids=["unsigned", "signed"])
@pytest.mark.parametrize("block", range(4))
def test_fuzz_simplify(block, signed_ok):
    for k in range(25):
        seed = 6000 + 1000 * signed_ok + 25 * block + k
        m, inputs = gen_random_module(seed, n_ops=8, signed_ok=signed_ok, rewrites=True)
        bad = diff_simplify(m, inputs, random_vectors(random.Random(seed ^ 0xBEEF), m, inputs, 40))
        assert not bad, f"seed {seed}: {len(bad)} mismatches; first: {bad[0]}"
