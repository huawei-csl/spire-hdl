"""Run with Pyright to check inference and pytest to check the same declaration at runtime."""
from typing import assert_type

from spire import (
    ArrayType, Bool, Flipped, FloatingPointType, HDLShape, HDLType, HDLValue, Input,
    IORecord, Output, Record, RecordType, Register, Shape, Signal, UInt, Wire, pipeline,
)
from spire import construction, expr, io_record
from spire.composite.floating_point import FloatingPoint
from spire.composite.record import CompositeRecord
from spire.composite.array import Array
from spire.composite.register import CompositeRegister
from spire.expr import Expr
from spire.interfaces import Flow, Stream


class Header(Record):
    tag = UInt(4)
    last = Bool()


class Packet(Record):
    header = Header
    samples = ArrayType(UInt(8), 2)

    def is_last(self) -> Signal:
        return self.header.last


def test_constructor_imports():
    assert expr.Input is io_record.Input is Input is construction.Input
    assert expr.Output is io_record.Output is Output is construction.Output
    assert expr.Register is Register is construction.Register
    assert expr.Wire is Wire is construction.Wire

    assert_type(expr.Input(Packet), Packet)
    assert_type(expr.Output(UInt(4)), Signal)
    assert_type(expr.Register(Packet), Packet)
    assert_type(expr.Wire(UInt(4)), Signal)


def test_descriptor_and_value_types():
    shape = assert_type(Packet.type(), RecordType[Packet])
    assert_type(Header.tag, HDLType)
    assert_type(Packet.header, type[Header])
    assert_type(Input(UInt(8)), Signal)
    assert_type(Wire(FloatingPointType(5, 10)), FloatingPoint)
    assert_type(Wire(FloatingPointType(5, 10)).typ, FloatingPointType)
    assert_type(Wire(FloatingPointType(5, 10)).bits.typ, HDLType)
    assert_type(shape.value_class, type[Packet])
    assert_type(Input(shape), Packet)
    assert_type(Output(Packet), Packet)
    assert_type(Register(UInt(8)), Signal)
    assert_type(Register(Packet), Packet)
    assert_type(Register(shape, init=0, reset=True), Packet)
    assert_type(Register(ArrayType(Packet, 3)), Array)
    assert_type(Register(FloatingPointType(5, 10)), FloatingPoint)
    assert_type(CompositeRegister(Packet), CompositeRegister[Packet])
    assert_type(CompositeRegister(ArrayType(Packet, 3)).value, Array)
    assert_type(Stream(UInt(8)).data, Signal)
    assert_type(Flow(UInt(8)).data, Signal)
    assert_type(Stream(ArrayType(UInt(4), 2)).data, Array)
    assert_type(Flow(FloatingPointType(5, 10)).data, FloatingPoint)
    assert_type(Flipped(Flow(Packet)).data, Packet)
    from_layout = assert_type(Stream(shape).data, Packet)
    assert isinstance(from_layout, Packet)
    assert from_layout.is_last() is from_layout.header.last

    packet = assert_type(Stream(Packet).data, Packet)
    assert packet.typ is from_layout.typ is shape
    assert packet.header.last is not from_layout.header.last
    assert_type(packet.typ, RecordType[Packet])
    assert_type(Stream(packet.typ).data, Packet)
    assert_type(Flow(shape).data, Packet)
    assert_type(CompositeRegister(shape).value, Packet)
    assert_type(Wire(shape).is_last(), Signal)
    assert_type(Stream(RecordType(tag=UInt(4))).data, CompositeRecord)
    assert_type(packet.samples, Array)
    assert_type(packet.samples.typ, ArrayType)
    assert_type(packet.header, Header)
    assert_type(packet.header.tag, Signal)
    packet.header.tag <<= 5
    assert packet.is_last() is packet.header.last


def test_value_layout_and_pipeline_types():
    def layout[D: HDLShape](value: HDLValue[D]) -> D:
        return value.typ

    scalar = Input(UInt(8))
    assert_type(layout(scalar), HDLType)
    assert_type(layout(Wire(FloatingPointType(5, 10))), FloatingPointType)
    assert_type(pipeline(scalar), Expr)
    assert_type(pipeline(scalar, 0), Expr)
    assert_type(pipeline(1), Expr)
    assert_type(pipeline(Wire(Packet)), Packet)
    assert_type(pipeline(Register(Packet)), Packet)
    reg = CompositeRegister(Packet)
    assert_type(pipeline(reg), Packet)
    assert_type(pipeline(reg).typ, RecordType[Packet])
    current = assert_type(pipeline(reg, 0), Packet)
    assert isinstance(current, Packet) and current.typ is reg.typ


def test_annotated_port_fields_have_their_value_type():
    class Ports(IORecord):
        enable: Input
        packet: Input[Packet]
        result: Output[FloatingPoint]

        def __init__(self):
            super().__init__(enable=Input(Bool()), packet=Input(Packet), result=Output(FloatingPointType(5, 10)))
            self.packet = Input(Packet, name="rx")   # an annotated field accepts its value type

    io = Ports()
    assert_type(io.enable, Signal)
    assert_type(io.packet, Packet)
    assert_type(io.packet.header.tag, Signal)
    assert_type(io.result, FloatingPoint)
    assert [io.enable.kind, io.packet.header.tag.kind] == ["input", "input"]
    assert [signal.kind for signal in io.result.signals()] == ["output"]
    assert io.packet.is_last() is io.packet.header.last


def test_shared_channel_shape():
    def make_stream(payload: Shape[Packet]) -> Stream[Packet]:
        return Stream(payload)

    tx = make_stream(Packet)
    assert_type(tx.data, Packet)
    assert_type(make_stream(Packet.type()).data, Packet)
    assert tx.data.is_last() is tx.data.header.last
