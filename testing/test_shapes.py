"""A descriptor holds layout information. Values own all signals and drivers."""
import re
import warnings
from dataclasses import dataclass
from unittest.mock import patch

import pytest

from spire import (
    ArrayType, Bool, Component, Flipped, HDLCompositeType, HDLShape, HDLValue, IORecord, Input,
    Output, Record, RecordType, Register, SInt, Signal, Simulator, UInt, Wire, connect, pipeline,
)
from spire.composite.array import Array
from spire.composite.base import HDLComposite, Numeric
from spire.composite.fixed_point import FixedPoint, FixedPointType
from spire.composite.floating_point import FloatingPoint, FloatingPointType
from spire.composite.record import CompositeRecord
from spire.composite.register import CompositeRegister
from spire.expr import Expr, reset_shared_cache
from spire.interfaces import Flow, MemPort, Stream
from spire.primitives import FIFOPrimitive, MemoryPrimitive, RamPrimitive, RomPrimitive
from spire.primitives.primitive_memory import _elem_bit_width


class Header(Record):
    tag = UInt(3)
    last = Bool()


class Packet(Record):
    header = Header
    samples = ArrayType(SInt(6), 2)

    def is_last(self):
        return self.header.last


def test_scalar_and_composite_layouts_are_read_only():
    class CustomExpr(Expr):
        def __init__(self, typ):
            super().__init__(typ)

    packet = Wire(Packet)
    for scalar in (CustomExpr(UInt(3)), packet.header.tag):
        assert isinstance(scalar, HDLValue)
        with pytest.raises(AttributeError):
            scalar.typ = SInt(5)
        assert scalar.typ == UInt(3) and scalar.width == 3

    assert isinstance(packet, HDLValue)
    with pytest.raises(AttributeError):
        packet.typ = Header.type()
    assert packet.typ is Packet.type()


@pytest.mark.parametrize("channel", [Stream, Flow])
def test_channels_accept_types_only(channel):
    for value in (Wire(UInt(8)), Input(UInt(8)), Output(UInt(8)), Register(UInt(8)), Wire(Packet), CompositeRecord):
        with pytest.raises(TypeError, match="Record class"):
            channel(value)


def test_record_requires_explicit_wire_construction():
    with pytest.raises(TypeError, match="Wire"):
        Packet()


def test_layout_and_memory_width_do_not_allocate_signals():
    with patch.object(Signal, "__init__", side_effect=AssertionError("allocated a signal")):
        class Extended(Packet):
            coords = ArrayType(ArrayType(FixedPointType(8, 4), 2), 3)
            weight = FloatingPointType(5, 10)

        shape = Extended.type()
        assert isinstance(shape, HDLShape) and isinstance(shape, HDLCompositeType)
        assert tuple(shape.fields) == ("header", "samples", "coords", "weight")
        assert Header.type().width == 4
        assert shape.width == _elem_bit_width(Extended) == _elem_bit_width(shape) == 80
        assert _elem_bit_width(Packet.type()) == 16


def test_record_declaration_retains_methods_and_never_shares_hardware():
    shape = Packet.type()
    a, b = Wire(Packet), Wire(Packet)
    a.header.tag <<= 5
    assert b.header.tag._driver is None
    assert a.samples[0] is not a.samples[1]
    assert isinstance(a.header, Header) and isinstance(b.samples, Array)
    assert a.is_last() is a.header.last
    assert a.width == b.width == shape.width == 16
    assert a.header.tag.name != b.header.tag.name
    for packet in (a, b):
        root = packet.header.tag.name.removesuffix("_header_tag")
        assert re.fullmatch(r"wire_\d+", root)
        assert [s.name for s in packet.signals()] == [
            f"{root}_header_tag", f"{root}_header_last", f"{root}_samples_0", f"{root}_samples_1"]
    assert Header.type() is shape.fields["header"]
    assert all(s.kind == "wire" for s in b.signals())


def test_parameterized_and_inline_layouts():
    class VectorType(RecordType[CompositeRecord]):
        def __init__(self, lanes):
            super().__init__(mask=UInt(lanes), lanes=ArrayType(UInt(4), lanes))

    vector = VectorType(3)
    assert vector.width == 15
    shape = RecordType(v=vector, busy=Bool())
    assert shape.width == 16
    view = Input(shape)
    assert isinstance(view, CompositeRecord)
    assert [s.name for s in view.signals()] == [
        "view_v_mask", "view_v_lanes_0", "view_v_lanes_1", "view_v_lanes_2", "view_busy"]


def test_record_subclass_changes_one_field_and_preserves_methods():
    class WidePacket(Packet):
        samples = ArrayType(SInt(6), 3)

    assert WidePacket.type().width == 22 and Packet.type().width == 16
    view = Output(WidePacket.type())
    assert len(view.samples) == 3
    assert view.is_last() is view.header.last
    assert tuple(view.typ.fields) == ("header", "samples")


@pytest.mark.parametrize("shape, cls, width", [
    (ArrayType(Packet.type(), 2), Array, 32),
    (FixedPointType(12, 6), FixedPoint, 12),
    (FloatingPointType(5, 10), FloatingPoint, 16),
    (Packet.type(), CompositeRecord, 16),
])
def test_descriptor_constructors(shape, cls, width):
    wire, source, sink = Wire(shape), Output(shape), Input(shape)
    assert all(isinstance(v, cls) and v.width == shape.width == width for v in (wire, source, sink))
    assert all(s.kind == "wire" for s in wire.signals())
    assert all(s.kind == "output" for s in source.signals())
    assert all(s.kind == "input" for s in sink.signals())
    connect(source, sink)
    for a, b in zip(source.signals(), sink.signals(), strict=True):
        assert b._driver is a
    assert all(s.kind == "output" for s in Stream(shape).data.signals())
    register = Register(shape, name="r")
    assert isinstance(register, cls) and all(s.kind == "reg" for s in register.signals())
    assert isinstance(CompositeRegister(shape, name="r").value, cls)


def test_scalar_and_composite_registers():
    signed = SInt(8)
    assert isinstance(signed, HDLShape)
    assert Input(signed).kind == "input"
    assert Output(signed).kind == "output"
    assert Wire(signed).kind == "wire"
    assert Register(signed).kind == "reg"
    assert Register(signed, init=-2)._init.value == -2
    assert Register(FixedPointType(8, 4), init=-1).bits.typ.signed
    shape = Packet.type()
    with patch.object(Packet, "__init__", side_effect=AssertionError("created a template")):
        reg = CompositeRegister(Packet, name="pkt", reset=False)
    assert isinstance(reg, CompositeRegister)
    assert reg.bits._no_reset
    assert reg.bits.typ == UInt(16)
    assert reg.value.header.last.name == "pkt_header_last"
    assert reg.value.header.last is not reg.value.header.last
    with pytest.raises(ValueError, match="reset"):
        CompositeRegister(shape, init=3, reset=False)


@pytest.mark.parametrize("make_register, view_type", [
    (lambda: CompositeRegister(Header, name="held"), Header),
    (lambda: CompositeRegister(Header.type(), name="held"), Header),
    (lambda: CompositeRegister(RecordType(tag=UInt(3), last=Bool()), name="held"), CompositeRecord),
], ids=["record", "layout", "inline"])
def test_register_reads_build_independent_views_of_the_same_storage(make_register, view_type):
    reg = make_register()
    bits = reg.bits
    first, second = reg.value, reg.value
    assert reg.bits is bits
    assert type(first) is type(second) is view_type
    assert first.width == second.width == bits.width == 4
    assert [leaf.name for leaf in first.signals()] == ["held_tag", "held_last"]
    for a, b in zip(first.signals(), second.signals(), strict=True):
        assert a is not b
        assert a.name == b.name
        assert a._driver is not None and b._driver is not None


@pytest.mark.parametrize("channel", [Stream, Flow])
def test_packet_through_packed_register_and_channel(channel):
    class Stage(Component):
        def __init__(self):
            packet = Packet.type()
            self.io = IORecord(word=Input(UInt(packet.width)), tx=channel(Packet), last=Output(Bool()))
            self.elaborate()

        def elaborate(self):
            reg = CompositeRegister(Packet, name="held", init=0)
            reg <<= self.io.word
            q = reg.value
            self.io.tx.valid <<= 1
            self.io.tx.data <<= q
            self.io.last <<= q.is_last()

    reset_shared_cache()
    dut = Stage()
    sim = Simulator(dut)
    sim.deassert_reset()
    sim.set("word", 5 | (1 << 3) | (61 << 4) | (12 << 10)).step().eval()
    assert sim.get("tx_data_header_tag") == 5
    assert sim.get("tx_data_header_last") == sim.get("last") == 1
    assert sim.get("tx_data_samples_0", signed=True) == -3
    assert sim.get("tx_data_samples_1") == 12
    rtl = dut.to_verilog("Stage")
    assert "reg [15:0] held;" in rtl
    assert "output signed [5:0] tx_data_samples_0;" in rtl
    rx = Flipped(channel(Packet))
    assert isinstance(rx.data, Packet)
    assert all(s.kind == "input" for s in rx.data.signals())


def test_memory_family_keeps_the_packed_boundary():
    shape = Packet.type()
    assert MemoryPrimitive(shape, depth=4).io.write_data.typ == UInt(16)
    assert RamPrimitive(shape, depth=4).io.r0_data.typ == UInt(16)
    assert RomPrimitive(shape, depth=4, init=[0]*4).io.read_data.typ == UInt(16)
    assert FIFOPrimitive(shape, depth=4).io.din.typ == UInt(16)


def test_memory_port_uses_the_same_layout_in_both_directions():
    master = MemPort(4, Packet)
    slave = Flipped(MemPort(4, Packet))
    connect(master, slave)
    assert isinstance(master.wdata, Packet) and isinstance(master.rdata, Packet)
    assert slave.wdata.header.tag._driver is master.wdata.header.tag
    assert master.rdata.samples[1]._driver is slave.rdata.samples[1]
    assert "master_wdata_header_tag" in [s.name for s in master.signals()]
    assert "slave_rdata_header_tag" in [s.name for s in slave.signals()]


def test_record_construction_preserves_order_and_requires_complete_fields():
    header = Header(last=Wire(Bool()), tag=Wire(UInt(3)))
    assert [s.typ for s in header.signals()] == [UInt(3), Bool()]
    with pytest.raises(TypeError, match="each declared field"):
        Header(tag=Wire(UInt(3)))
    with pytest.raises(TypeError, match="non-shape"):
        class BadHeader(Header):
            tag = 3


def test_reject_live_fields_and_bad_shapes():
    with pytest.raises(TypeError, match="shape"):
        class Bad(Record):
            x = Wire(UInt(4))
    with pytest.raises(TypeError, match="HDLShape"):
        RecordType(payload=Wire(Packet))
    with pytest.raises(TypeError, match="HDLShape"):
        ArrayType(Input(UInt(4)), 2)
    with pytest.raises(ValueError, match="positive"):
        ArrayType(UInt(4), 0)
    with pytest.raises(ValueError, match="reserved"):
        RecordType(width=UInt(4))
    with pytest.raises(TypeError):
        Packet.type(samples=ArrayType(SInt(6), 3))
    with pytest.raises(ValueError, match="reserved"):
        Wire(RecordType(signals=UInt(1)))


def test_record_class_and_descriptor_preserve_the_same_methods():
    port = Input(Packet, name="rx")
    assert isinstance(port, Packet) and isinstance(port.header, Header)
    assert port.is_last().name == "rx_header_last"
    assert all(s.kind == "input" for s in port.signals())
    rebuilt = Input(port.typ)
    assert isinstance(rebuilt, Packet) and isinstance(rebuilt.header, Header)
    assert rebuilt.is_last() is rebuilt.header.last
    assert rebuilt.typ is port.typ
    assert rebuilt.header.last is not port.header.last


def test_structured_memory_port_round_trip():
    class PacketMemory(Component):
        def __init__(self):
            self.io = IORecord(bus=Flipped(MemPort(2, Packet.type())))
            self.elaborate()

        def elaborate(self):
            mem = MemoryPrimitive(Packet.type(), depth=4, init=[0] * 4)
            port = self.io.bus
            mem.io.write_addr <<= port.addr
            mem.io.write_data <<= port.wdata
            mem.io.write_enable <<= port.wen
            mem.io.read_addr <<= port.addr
            port.rdata <<= mem.io.read_data

    reset_shared_cache()
    dut = PacketMemory()
    sim = Simulator(dut)
    sim.set("bus_addr", 2).set("bus_wen", 1)
    sim.set("bus_wdata_header_tag", 5).set("bus_wdata_header_last", 1)
    sim.set("bus_wdata_samples_0", -8).set("bus_wdata_samples_1", 29).step()
    sim.set("bus_addr", 0).set("bus_wen", 0).eval()
    assert sim.get("bus_rdata_header_tag") == 0
    sim.set("bus_addr", 2).eval()
    assert sim.get("bus_rdata_header_tag") == 5
    assert sim.get("bus_rdata_header_last") == 1
    assert sim.get("bus_rdata_samples_0", signed=True) == -8
    assert sim.get("bus_rdata_samples_1") == 29


def test_fallback_names_depend_on_construction_order_only():
    reset_shared_cache()
    first, second = Input(UInt(4)), Input(UInt(4))
    assert (first.name, second.name) == ("input_0", "input_1")
    reset_shared_cache()
    assert Input(UInt(4)).name == first.name
    assert Input(UInt(4)).name == second.name


def test_constructor_names_survive_dispatch_and_nesting():
    request = Input(UInt(4))
    lanes = Wire(ArrayType(UInt(4), 2))
    held = CompositeRegister(Packet)
    assert request.name == "request"
    assert [leaf.name for leaf in lanes.signals()] == ["lanes_0", "lanes_1"]
    assert held.bits.name == "held"
    io = IORecord(bus=IORecord(payload=Input(Packet, name="rx")))
    assert io.bus.payload.header.tag.name == "bus_rx_header_tag"


@pytest.mark.parametrize("make", [Wire, Input, Output, Register, lambda spec: CompositeRegister(spec).value])
def test_nested_named_record_types_preserve_methods(make):
    class Batch(Record):
        packets = ArrayType(Packet, 2)
        tail = RecordType(packet=Packet)

    with patch.object(Signal, "__init__", side_effect=AssertionError("allocated hardware")):
        layout = RecordType(batch=Batch, rows=ArrayType(ArrayType(Packet, 2), 3))
        assert layout.width == (3 + 6) * Packet.type().width
    view = make(layout)
    assert isinstance(view.batch, Batch)
    first = view.batch.packets[0]
    assert first.is_last() is first.header.last
    assert first.header.tag is not view.batch.packets[1].header.tag
    tail = view.batch.tail.packet
    assert tail.is_last() is tail.header.last
    assert isinstance(view.rows[2, 1], Packet)
    assert view.width == layout.width


@pytest.mark.parametrize("invalid", [lambda: Wire(Packet), lambda: CompositeRecord, lambda: Record, lambda: Wire(UInt(8))])
def test_storage_rejects_values_and_undeclared_classes(invalid):
    value = invalid()
    for make in (Register, CompositeRegister, lambda s: MemoryPrimitive(s, depth=4),
                 lambda s: FIFOPrimitive(s, depth=4), lambda s: RamPrimitive(s, depth=4),
                 lambda s: RomPrimitive(s, depth=4, init=[0]*4)):
        with pytest.raises(TypeError, match="HDLShape"):
            make(value)


@pytest.mark.parametrize("layout", [
    Packet.type(), RecordType(seq=UInt(8), payload=Packet), ArrayType(Packet, 2, 3),
    FixedPointType(8, 3), FloatingPointType(5, 10),
])
def test_declared_values_share_the_layout_but_own_fresh_hardware(layout):
    value = Wire(layout)
    clone = value.get_wire_clone()
    reg = CompositeRegister(layout)
    for other in (Input(layout), Output(layout), Stream(layout).data, clone, reg.value):
        assert other.typ is layout
        assert all(a is not b for a, b in zip(value.signals(), other.signals(), strict=True))
    assert reg.typ is layout
    assert reg.bits.typ == layout.to_hdl_type()


def test_record_layout_controls_traversal_and_register_storage():
    value = Wire(Packet)
    value.debug = Wire(UInt(32))
    assert value.typ is Packet.type()
    assert value.header.typ is Header.type()
    assert value.samples.typ is Packet.samples
    assert value.width == value.to_bits().width == 16
    assert value._leaf_paths() == ["header.tag", "header.last", "samples.0", "samples.1"]
    with patch.object(Packet, "to_list", side_effect=AssertionError("flattened to discover layout")):
        clone = value.get_wire_clone()
        reg = CompositeRegister(value.typ)
        assert clone.width == reg.width == 16
    assert reg.typ is clone.typ is Packet.type()
    assert isinstance(reg.value, Packet)
    assert reg.value.header.typ is Header.type()


def test_records_reject_mismatched_fields_and_reserved_names():
    for tag in (Wire(UInt(32)), Wire(SInt(3)), None):
        with pytest.raises(TypeError, match="tag"):
            Header(tag=tag, last=Wire(Bool()))
    value = Wire(Packet)
    with pytest.raises(TypeError, match="tag"):
        value.header.tag = Wire(UInt(4))
    with pytest.raises(TypeError, match="Header"):
        value.header = Wire(RecordType(tag=UInt(3), last=Bool()))
    value.samples = Array([Wire(SInt(6)), Wire(SInt(6))])
    with pytest.raises(TypeError, match="samples"):
        value.samples = Array([Wire(SInt(6))])
    assert value.width == value.to_bits().width == 16
    with pytest.raises(ValueError, match="reserved"):
        CompositeRecord(signals=Wire(UInt(1)))
    with pytest.raises(ValueError, match="reserved"):
        RecordType(typ=UInt(3))


def test_record_type_equality_includes_field_order():
    layout = RecordType(x=UInt(8), y=Bool())
    assert layout == RecordType(x=UInt(8), y=Bool())
    assert layout != RecordType(y=Bool(), x=UInt(8))
    value = Wire(RecordType(pair=layout))
    with pytest.raises(TypeError, match="pair"):
        value.pair = Wire(RecordType(y=Bool(), x=UInt(8)))


def test_dynamic_groups_keep_a_stable_layout_through_nested_updates():
    def port():
        return IORecord(x=Input(UInt(3)))

    row = Array([port(), port()])
    group = CompositeRecord(row=row)
    layout = group.typ
    group.debug = Wire(UInt(32))
    assert layout.fields["row"] is row.typ
    with pytest.raises(TypeError, match="declared type"):
        row[0].x = Wire(SInt(4))
    row[1] = port()
    assert group.typ is layout
    assert group.width == group.to_bits().width == 6
    reg = CompositeRegister(group.typ)
    assert reg.typ is layout and reg.bits.width == 6
    assert isinstance(reg.value.row[0], IORecord)


def test_slices_and_registers_preserve_named_elements():
    source = Array([Wire(Packet), Wire(Packet)])
    view = source[::-1]
    assert source.typ == view.typ == ArrayType(Packet, 2)
    for value in (Wire(view.typ), Register(view.typ), CompositeRegister(view.typ).value):
        assert isinstance(value[0], Packet)
        assert value[0].is_last() is value[0].header.last


def test_register_does_not_allocate_a_temporary_clone():
    source = Wire(Packet)
    with patch.object(Packet, "get_wire_clone", side_effect=AssertionError("allocated a clone")):
        reg = CompositeRegister(source.typ)
    assert reg.typ is source.typ
    assert isinstance(reg.value, Packet)


def test_declared_array_replacements_preserve_layout_and_are_atomic():
    layout = ArrayType(SInt(5), 2, 2)
    matrix = Wire(layout)
    assert matrix.typ is layout and matrix[0].typ is layout.element
    matrix[:, 1] = [-1, 3]
    assert matrix[0, 1].typ == matrix[1, 1].typ == SInt(5)
    first = matrix[0, 0]
    with pytest.raises(TypeError, match="declared type"):
        matrix[:, 0] = [Wire(SInt(5)), Wire(UInt(5))]
    assert matrix[0, 0] is first
    assert matrix.width == matrix.to_bits().width == 20


def test_numeric_type_is_the_format_and_bits_have_the_packed_type():
    for fmt in (FixedPointType(8, 4), FloatingPointType(5, 10)):
        value = Wire(fmt)
        assert value.typ is fmt
        assert value.bits.typ == fmt.to_hdl_type()
        assert Wire(value.typ).typ is fmt


def test_custom_composite_rebuilds_from_its_descriptor():
    @dataclass(frozen=True)
    class WordType(HDLCompositeType["Word"]):
        width: int
        unit: str

        @property
        def value_class(self):
            return Word

    class Word(HDLComposite[WordType]):
        def __init__(self, layout, word):
            super().__init__(layout)
            self.word = word

        @classmethod
        def from_layout(cls, layout, port):
            return cls(layout, port(UInt(layout.width)))

        def to_list_first_level(self):
            return [self.word]

    layout = WordType(7, unit="cycles")
    assert layout != WordType(7, unit="bytes")
    source = Input(layout)
    assert source.word.kind == "input"
    for view in (Wire(layout), source.get_wire_clone(), CompositeRegister(layout).value, pipeline(source)):
        assert isinstance(view, Word)
        assert view.typ is layout and view.width == 7
        assert view.typ.unit == "cycles"
        assert view.word.kind == "wire" and view.word is not source.word


@dataclass(frozen=True)
class PositType(HDLCompositeType["Posit"]):
    width: int
    es: int

    @property
    def value_class(self):
        return Posit


class Posit(Numeric[PositType]):
    pass


@pytest.mark.parametrize("fmt", [PositType(8, es=1), FixedPointType(8, 4), FloatingPointType(5, 2)],
                         ids=["custom", "fixed", "float"])
def test_custom_numeric_format_behaves_like_a_built_in_one(fmt):
    class Pair(Record):
        a = fmt
        b = UInt(2)

    source = Input(fmt)
    named = Output(fmt, name="given")
    assert (source.bits.name, source.bits.kind, source._given_name) == ("source", "input", None)
    assert (named.bits.name, named.bits.kind, named._given_name, named.bits._given_name) == (
        "given", "output", "given", "given")
    unassigned = [Wire(fmt)][0]
    assert unassigned.bits.name.startswith("wire_")
    assert [s.name for s in Wire(ArrayType(fmt, 2), name="v").signals()] == ["v_0", "v_1"]
    assert [s.name for s in Wire(Pair, name="p").signals()] == ["p_a", "p_b"]
    pair = Wire(Pair)
    assert [s.name for s in pair.signals()] == ["pair_a", "pair_b"]
    assert type(Register(fmt)) is fmt.value_class and Register(fmt).bits.kind == "reg"
    for view in (source.get_wire_clone(), CompositeRegister(fmt).value, pipeline(source), Wire(ArrayType(fmt, 2))[1],
                 Wire(Pair).a):
        assert type(view) is fmt.value_class and view.typ is fmt
        assert view.bits.typ == fmt.to_hdl_type() and view.bits.kind == "wire"


def test_incomplete_custom_type_says_what_is_missing():
    class NoValueClass(HDLCompositeType):
        width = 4

    class NoFromLayout(HDLComposite):
        def to_list_first_level(self):
            return []

    class Unbuildable(HDLCompositeType):
        width = 4
        value_class = NoFromLayout

    with pytest.raises(TypeError, match="NoValueClass: it must define value_class"):
        Wire(NoValueClass())
    with pytest.raises(TypeError, match="NoFromLayout must implement from_layout"):
        Wire(Unbuildable())


@pytest.mark.parametrize("shape", [UInt(8), PositType(8, 1), FixedPointType(8, 4), FloatingPointType(5, 10)])
@pytest.mark.parametrize("make", [Wire, Register])
def test_an_empty_name_is_rejected_at_emission(make, shape):
    class Dut(Component):
        def __init__(self):
            self.io = IORecord(x=Input(shape), y=Output(shape))
            self.elaborate()

        def elaborate(self):
            value = make(shape, name="")
            value <<= self.io.x
            self.io.y <<= value

    with pytest.raises(ValueError, match="Signal name ''"):
        Dut().to_verilog()


class PairType(HDLCompositeType["Pair"]):
    """Two children, stored as attributes `a` and `b`, or in a list. `names` are their explicit names."""

    width = 8

    def __init__(self, names=(None, None), listed=False):
        self.names, self.listed = names, listed

    @property
    def value_class(self):
        return Pair


class Pair(HDLComposite[PairType]):
    items: list[HDLValue]
    alias: HDLValue
    a: HDLValue
    b: HDLValue

    @classmethod
    def from_layout(cls, layout, port):
        value = cls._allocate(layout)
        value.items = [port(UInt(4), name) for name in layout.names]
        if not layout.listed:
            value.a, value.b = value.items
        return value

    def to_list_first_level(self):
        return self.items

    def _named_children(self):
        if self.typ.listed:
            return super()._named_children()
        return [("a", self.a), ("b", self.b)]


def test_composites_are_named_after_their_name_or_variable():
    def names(value):
        return [signal.name for signal in value.signals()]

    for layout, keys in [(PairType(), ["a", "b"]), (PairType(("aa", "bb")), ["aa", "bb"]),
                         (Header, ["tag", "last"]), (ArrayType(UInt(4), 2), ["0", "1"]),
                         (PairType(listed=True), ["0", "1"])]:
        bus = Input(layout)
        prefixed = [f"bus_{key}" for key in keys]
        assert names(bus) == names(Input(layout, name="bus")) == names(IORecord(bus=Input(layout))) == prefixed
        inline = names(CompositeRecord(bus=Input(layout)))
        root = inline[0].rsplit("_", 1)[0]
        assert re.fullmatch(r"input_\d+", root)
        assert inline == [f"{root}_{key}" for key in keys]
    for make in (Wire, Output, Register):    # each passes from_layout the same child constructor
        assert names(make(PairType(("aa", "bb")), name="bus")) == ["bus_aa", "bus_bb"]
    bus = Register(Header)
    assert names(bus) == names(Wire(Header, name="bus")) == ["bus_tag", "bus_last"]
    assert names(IORecord(bus=Input(Header, name="rx"))) == ["rx_tag", "rx_last"]


def test_array_paths_stay_positional_when_an_attribute_refers_to_an_element():
    lanes, other = Input(ArrayType(UInt(2), 2)), Output(ArrayType(UInt(2), 2))
    lanes.first = lanes[0]
    assert lanes._leaf_paths() == ["0", "1"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        connect(other, lanes)


def test_nested_construction_resolves_only_the_root_name():
    layout = ArrayType(Packet, 2, 2)
    with patch("spire.signal_name_inference._user_frame", return_value=None) as lookup:
        stage = Register(layout, name="stage", init=5)
        lookup.assert_not_called()
        assert "stage_1_0_samples_1" in [s.name for s in stage.signals()]
        Input(layout)
        lookup.assert_called_once()
        lookup.reset_mock()
        view = CompositeRegister(layout, name="word").value
        lookup.assert_not_called()
        assert "word_1_0_header_last" in [s.name for s in view.signals()]


def test_named_stream_prefix_survives_grouping_with_nested_payload():
    tx = Stream(ArrayType(Packet, 2, 2), name="tx")
    assert "tx_data_1_0_header_last" in [s.name for s in tx.signals()]
    io = IORecord(bus=IORecord(link=tx))
    assert "bus_tx_data_1_0_header_last" in [s.name for s in io.signals()]


def test_custom_keys_are_independent_of_aliases_and_explicit_names():
    layout = PairType(("left", "right"), listed=True)
    pair = Input(layout, name="pair")
    pair.alias = pair.items[0]
    assert pair._leaf_paths() == ["0", "1"]
    assert [s.name for s in IORecord(bus=pair).signals()] == ["pair_left", "pair_right"]
    assert Input(PairType())._leaf_paths() == ["a", "b"]
