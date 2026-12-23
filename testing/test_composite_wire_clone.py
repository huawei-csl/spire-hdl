"""Cloning makes fresh wires from the descriptor and preserves hardware names."""
from dataclasses import dataclass

import pytest

from spire.arithmetic.int_arithmetic_config import AdderConfig, MultiplierConfig
from spire.composite.array import Array
from spire.composite.base import HDLComposite
from spire.composite.fixed_point import FixedPoint, FixedPointType
from spire.composite.floating_point import FloatingPoint, FloatingPointType
from spire.composite.record import CompositeRecord
from spire import CompositeRegister, IORecord, pipeline
from spire.expr import Bool, Const, Input, Output, Signal, SInt, UInt, Wire, reset_shared_cache
from spire.hdl_traits import HDLValue

Q8_8 = FixedPointType(width_total=16, width_frac=8, signed=True)
FT16 = FloatingPointType(exponent_width=5, fraction_width=10)


class _Packet(CompositeRecord):
    def __init__(self, lanes: int = 2, width: int = 8):
        super().__init__(flag=Wire(Bool()),
                         data=Array([Wire(UInt(width)) for _ in range(lanes)]))

    @property
    def lanes(self):
        return len(self.data)


@dataclass
class _DataclassRec(CompositeRecord):
    a: Wire
    b: Wire
    c: Wire


# ---------------------------------------------------------------------------
# Generic clone
# ---------------------------------------------------------------------------

def test_record_clone_preserves_layout_and_derived_properties():
    reset_shared_cache()
    src = _Packet(lanes=3, width=12)
    src.flag <<= 1
    clone = src.get_wire_clone()

    assert isinstance(clone, _Packet)
    assert clone.lanes == 3
    assert clone.width == src.width == 1 + 3 * 12
    assert clone.flag is not src.flag            # structure rebuilt
    assert clone.data is not src.data
    assert all(a is not b for a, b in zip(clone.to_list(), src.to_list()))
    assert clone.flag.kind == "wire" and clone.flag._driver is None  # a shape, not the wiring


def test_local_attributes_do_not_affect_layout_or_follow_rebuilt_values():
    class Row(Array):
        def __init__(self, index):
            self.index = index
            super().__init__([Wire(UInt(4)), Wire(UInt(4))])

    class Frame(CompositeRecord):
        def __init__(self, index):
            self.debug = bool(index)
            super().__init__(row=Row(index), label=f"frame{index}")

    a, b = Frame(0), Frame(1)
    assert a.label != b.label and a.row.index != b.row.index
    assert a.typ == b.typ
    assert Array([a, b]).width == 16
    for view in (Wire(a.typ), a.get_wire_clone(), CompositeRegister(a.typ).value, pipeline(a)):
        assert isinstance(view, Frame) and isinstance(view.row, Row)
        assert view.typ is a.typ and view.row.typ is a.row.typ
        assert not hasattr(view, "debug") and not hasattr(view, "label")
        assert not hasattr(view.row, "index")


def test_clone_recurses_through_nested_composites():
    reset_shared_cache()
    src = CompositeRecord(
        vec=Array([Array([Wire(UInt(4)), Wire(UInt(4))]), Array([Wire(UInt(4)), Wire(UInt(4))])]),
        fp=FixedPoint(Q8_8),
        flag=Wire(Bool()),
    )
    clone = src.get_wire_clone()

    assert isinstance(clone.vec[0], Array) and isinstance(clone.fp, FixedPoint)
    assert clone.vec[0][0] is not src.vec[0][0]
    assert clone.fp.typ is src.fp.typ  # the format is a description: shared, not copied
    assert [leaf.typ.width for leaf in clone.to_list()] == [4, 4, 4, 4, 16, 1]


def test_array_clone_needs_no_override():
    reset_shared_cache()
    src = Array([Array([Wire(SInt(4))]) for _ in range(3)])
    clone = src.get_wire_clone()

    assert Array.get_wire_clone is HDLComposite.get_wire_clone
    assert isinstance(clone, Array) and len(clone) == 3
    assert clone[0] is not src[0]
    assert all(isinstance(row, Array) for row in clone)
    assert [leaf.typ.width for leaf in clone.to_list()] == [4, 4, 4]
    assert clone.to_list()[2].typ.signed


def test_dataclass_record_clone_keeps_field_order():
    reset_shared_cache()
    src = _DataclassRec(a=Wire(UInt(1)), b=Wire(UInt(2)), c=Wire(UInt(3)))
    clone = src.get_wire_clone()

    assert [leaf.typ.width for leaf in clone.to_list()] == [1, 2, 3]  # bit order is field order
    assert [l.name for l in clone.to_list()] == [l.name for l in src.to_list()]  # names carried


def test_clone_of_a_view_owns_its_bits():
    reset_shared_cache()
    view = FixedPoint(Q8_8, bits=Const(0x0180, Q8_8.to_hdl_type()))
    clone = view.get_wire_clone()

    assert isinstance(clone.bits, Signal) and clone.bits.kind == "wire"
    assert clone.bits._driver is None
    assert clone.typ is view.typ


def test_port_leaves_clone_as_wires():
    reset_shared_cache()
    src = CompositeRecord(i=Input(UInt(8)), o=Output(UInt(8)))
    clone = src.get_wire_clone()
    assert [leaf.kind for leaf in clone.to_list()] == ["wire", "wire"]


def test_wire_clone_distinguishes_explicit_names_from_resolved_paths():
    nested = CompositeRecord(value=Output(UInt(8)), flag=Output(Bool(), name="last"))
    shape = IORecord(header=nested).get_wire_clone()
    assert [leaf.name for leaf in shape.signals()] == ["header_value", "header_last"]
    io = IORecord(rx=shape)
    assert [leaf.name for leaf in io.signals()] == ["rx_header_value", "rx_header_last"]


def test_signals_rejects_expressions_without_restricting_packed_values():
    value = CompositeRecord(flag=Wire(Bool()), count=Const(3, UInt(8)))
    assert value.width == 9
    assert len(value.to_list()) == 2
    with pytest.raises(TypeError, match="Signal leaf, got Const"):
        list(value.signals())


@pytest.mark.parametrize("cls, typ", [(FixedPoint, Q8_8), (FloatingPoint, FT16)])
def test_wire_from_numeric_descriptor(cls, typ):
    reset_shared_cache()
    built = Wire(typ)  # a format fully describes the shape — no value needed
    assert isinstance(built, cls) and built.typ is typ
    assert built.width == typ.width_total

    from_template = built.get_wire_clone()
    assert isinstance(from_template, cls) and from_template.bits is not built.bits


def test_floating_point_clone_carries_arithmetic_configs():
    reset_shared_cache()
    add_cfg, mul_cfg = AdderConfig(use_operator=True), MultiplierConfig()
    src = FloatingPoint(FT16, name="fp", adder_cfg=add_cfg, mult_cfg=mul_cfg)

    clone = src.get_wire_clone()
    for rebuilt in (clone, Wire(src.typ), CompositeRegister(src.typ).value):
        assert rebuilt.adder_cfg is add_cfg and rebuilt.mult_cfg is mul_cfg

    assert src.typ.same_format(FT16)
    with pytest.raises(TypeError, match="declared type"):
        Array([src, Wire(FT16)])


def test_named_wire_preserves_numeric_format():
    chosen = Wire(Q8_8, name="chosen")
    assert chosen.typ is Q8_8
    assert chosen.bits.name == "chosen"


def test_composite_register_refuses_to_be_cloned():
    reset_shared_cache()
    creg = CompositeRegister(Q8_8, name="acc")

    with pytest.raises(TypeError, match="is storage, not a shape"):
        creg.get_wire_clone()

    clone = creg.value.get_wire_clone()  # the documented way round
    assert isinstance(clone, FixedPoint) and clone.bits is not creg.bits


def test_subclass_override_wins():
    reset_shared_cache()

    class _Odd(CompositeRecord):
        def __init__(self, width: int = 5):
            super().__init__(sig=Wire(UInt(width)))
            self.cloned_by_hand = False

        def to_list_first_level(self):
            return [self.sig]

        def get_wire_clone(self):
            made = _Odd(self.sig.typ.width)
            made.cloned_by_hand = True
            return made

    src = _Odd(7)
    clone = src.get_wire_clone()
    assert clone.cloned_by_hand and clone.width == 7


def test_clone_is_assignable_and_packs_like_the_template():
    reset_shared_cache()
    src = _Packet(lanes=2, width=8)
    clone = src.get_wire_clone()
    clone <<= src.to_bits()  # packed assignment across the fresh leaves

    assert isinstance(clone, HDLValue)
    assert all(leaf._driver is not None for leaf in clone.to_list())
