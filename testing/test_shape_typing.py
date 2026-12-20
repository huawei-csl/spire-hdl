"""Run with Pyright to check inference and pytest to check the same declaration at runtime."""
from typing import assert_type

from spire import (
    ArrayType, Bool, Flipped, FloatingPointType, HDLType, Input, Output, Record,
    RecordType, Register, Shape, Signal, UInt, Wire,
)
from spire.composite.floating_point import FloatingPoint
from spire.composite.record import CompositeRecord
from spire.composite.array import Array
from spire.composite.register import CompositeRegister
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
    shape = assert_type(Packet.type(), RecordType)
    assert_type(Header.tag, HDLType)
    assert_type(Packet.header, type[Header])
    assert_type(Input(UInt(8)), Input)
    assert_type(Wire(FloatingPointType(5, 10)), FloatingPoint)
    assert_type(Wire(FloatingPointType(5, 10)).typ, FloatingPointType)
    assert_type(Wire(FloatingPointType(5, 10)).bits.typ, HDLType)
    assert_type(Input(shape), CompositeRecord)
    assert_type(Output(Packet), Packet)
    assert_type(Register(Packet), CompositeRegister[Packet])
    assert_type(Register(Packet).value, Packet)
    assert_type(Stream(UInt(8)).data, Signal)
    assert_type(Flow(UInt(8)).data, Signal)
    assert_type(Stream(ArrayType(UInt(4), 2)).data, Array)
    assert_type(Flow(FloatingPointType(5, 10)).data, FloatingPoint)
    assert_type(Flipped(Flow(Packet)).data, Packet)
    assert_type(Stream(shape).data, CompositeRecord)

    packet = assert_type(Stream(Packet).data, Packet)
    assert_type(packet.typ, RecordType)
    assert_type(packet.samples, Array)
    assert_type(packet.samples.typ, ArrayType | None)
    assert_type(packet.header, Header)
    assert_type(packet.header.tag, Signal)
    packet.header.tag <<= 5
    assert packet.is_last() is packet.header.last


def test_shared_channel_shape():
    def make_stream(payload: Shape[Packet]) -> Stream[Packet]:
        return Stream(payload)

    tx = make_stream(Packet)
    assert_type(tx.data, Packet)
    assert tx.data.is_last() is tx.data.header.last
