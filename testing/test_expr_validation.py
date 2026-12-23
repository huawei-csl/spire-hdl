"""Construction-time validation of constants and shift amounts, and boundary-literal emission."""
import pytest

from differential.harness import diff_sim_vs_verilog, exhaustive, fresh_ir
from spire.backends.verilog import expr_to_verilog
from spire.expr import Bool, Const, HDLType, Resize, SInt, UInt


@pytest.mark.parametrize("value,typ", [
    (16, UInt(4)), (-1, UInt(4)), (8, SInt(4)), (-9, SInt(4)), (2, Bool()), (-1, Bool()),
])
def test_const_out_of_range_raises(value, typ):
    with pytest.raises(ValueError, match="not representable"):
        Const(value, typ)


def test_const_range_bounds_accepted():
    Const(15, UInt(4))
    Const(0, UInt(4))
    Const(7, SInt(4))
    Const(-8, SInt(4))
    Const(1, Bool())
    Const(0, HDLType(0, signed=False))  # zero-width Concat placeholder


def test_negative_shift_amount_raises():
    m = fresh_ir("shift_neg")
    a = m.input(UInt(4), "a")
    with pytest.raises(ValueError, match="Shift amount"):
        a << -1
    with pytest.raises(ValueError, match="Shift amount"):
        a >> -1


def test_boundary_literal_emission():
    assert expr_to_verilog(Const(-8, SInt(4))) == "$signed(4'd8)"
    assert expr_to_verilog(Const(-1, SInt(1))) == "$signed(1'd1)"
    assert expr_to_verilog(Const(-7, SInt(4))) == "-4'sd7"


def test_literal_slices_and_resizes_emit_without_bit_selects():
    value = Const(-3, SInt(4))
    assert expr_to_verilog(value[1:3]) == "2'd2"
    assert expr_to_verilog(Resize(value, 2)) == "2'sd1"
    assert expr_to_verilog(Resize(value, 8)) == "-8'sd3"


def test_structured_concat_skips_empty_parts_and_preserves_bit_order():
    from spire.design_db.lean.structured import IRComposite

    packed = IRComposite([[True], [], [False]])
    assert expr_to_verilog(packed) == "{{1'b0}, {1'b1}}"
    with pytest.raises(ValueError, match="zero-width aggregate"):
        expr_to_verilog(IRComposite([[]]))


def test_symbolic_leaf_rejected_at_emission():
    from spire.design_db.lean.structured.symbolic import SymLeaf, var

    with pytest.raises(RuntimeError, match="symbolic leaf"):
        expr_to_verilog(SymLeaf(Bool(), var("x")))


def test_rendered_names_are_local_to_one_emission():
    m = fresh_ir("renamed")
    a = m.input(UInt(4), "a")
    y = m.output(UInt(4), "y")
    y <<= a
    assert "assign y = a;" in m.to_verilog()
    a.name = "renamed_input"
    assert "assign y = renamed_input;" in m.to_verilog()


def test_inferred_keyword_name_is_sanitized():
    from spire.expr import Register, Wire

    reg = Register(UInt(4), init=0)  # the Python variable name is a Verilog keyword
    wire = Wire(UInt(4))
    assert reg.name == "reg_"
    assert wire.name == "wire_"


@pytest.mark.parametrize("bad", ["output", "wire", "", "3bad", "has space", "unié"])
def test_explicit_illegal_signal_name_rejected_at_emission(bad):
    from spire.expr import UInt

    m = fresh_ir("bad_names")
    a = m.input(UInt(4), bad)
    y = m.output(UInt(4), "y")
    y <<= a
    with pytest.raises(ValueError, match="not a legal Verilog identifier"):
        m.to_verilog()


@pytest.mark.parametrize("bad", ["my design", "module", "3mod", ""])
def test_illegal_module_name_rejected(bad):
    with pytest.raises(ValueError, match="not a legal Verilog identifier"):
        fresh_ir(bad)


@pytest.mark.parametrize("cval,cw", [(-8, 4), (-1, 1), (-7, 4)])
def test_boundary_const_conformance(cval, cw):
    # A most-negative (or ordinary negative) literal as an arithmetic operand must survive context extension.
    m = fresh_ir(f"bconst_{cw}_{abs(cval)}")
    c = m.input(SInt(8), "c")
    y = m.output(SInt(9), "y")
    y <<= Const(cval, SInt(cw)) + c
    bad, text = diff_sim_vs_verilog(m, ["c"], exhaustive(8))
    assert not bad, f"{len(bad)} mismatches; first {bad[0]}\n{text}"
