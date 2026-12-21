"""Run with Pyright to check inference and pytest to check the same declaration at runtime."""
from typing import assert_type

from spire import (
    ArrayType, Bool, Flipped, FloatingPointType, HDLShape, HDLType, HDLValue, Input,
    Output, Record, RecordType, Register, Shape, Signal, UInt, Wire, pipeline,
)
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


def test_descriptor_and_value_types():
    shape = assert_type(Packet.type(), RecordType[Packet])
    assert_type(Header.tag, HDLType)
    assert_type(Packet.header, type[Header])
    assert_type(Input(UInt(8)), Input)
    assert_type(Wire(FloatingPointType(5, 10)), FloatingPoint)
    assert_type(Wire(FloatingPointType(5, 10)).typ, FloatingPointType)
    assert_type(Wire(FloatingPointType(5, 10)).bits.typ, HDLType)
    assert_type(shape.value_class, type[Packet])
    assert_type(Input(shape), Packet)
    assert_type(Output(Packet), Packet)
    assert_type(Register(UInt(8)), Register)
    assert_type(Register(Packet), CompositeRegister[Packet])
    assert_type(Register(shape), CompositeRegister[Packet])
    assert_type(Register(ArrayType(Packet, 3)), CompositeRegister[Array])
    assert_type(Register(FloatingPointType(5, 10)), CompositeRegister[FloatingPoint])
    assert_type(Register(Packet).value, Packet)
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
    assert_type(Register(shape).value, Packet)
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
    reg = Register(Packet)
    assert_type(pipeline(reg), Packet)
    assert_type(pipeline(reg).typ, RecordType[Packet])
    current = assert_type(pipeline(reg, 0), Packet)
    assert isinstance(current, Packet) and current.typ is reg.typ


def test_shared_channel_shape():
    def make_stream(payload: Shape[Packet]) -> Stream[Packet]:
        return Stream(payload)

    tx = make_stream(Packet)
    assert_type(tx.data, Packet)
    assert_type(make_stream(Packet.type()).data, Packet)
    assert tx.data.is_last() is tx.data.header.last
