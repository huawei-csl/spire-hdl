"""Channel declarations use types. Each endpoint owns its payload signals."""
import pytest

from spire import (
    ArrayType, Bool, Component, Flipped, Input, IORecord, Output, Record, Register,
    SInt, Simulator, UInt, Wire, connect,
)
from spire.composite.record import CompositeRecord
from spire.expr import reset_shared_cache
from spire.interfaces import Flow, Stream


class Header(Record):
    tag = UInt(4)
    last = Bool()


def packet_type(lanes):
    class Packet(Record):
        header = Header
        samples = ArrayType(SInt(8), lanes)

        def first(self):
            return self.samples[0]

    return Packet


Packet = packet_type(2)


@pytest.mark.parametrize("channel", [Stream, Flow])
@pytest.mark.parametrize("lanes", [2, 5])
def test_reusing_a_type_does_not_share_ports_or_drivers(channel, lanes):
    spec = packet_type(lanes)
    tx = channel(spec)
    rx = Flipped(channel(spec))
    assert isinstance(tx.data, spec)
    assert len(tx.data.samples) == lanes
    assert tx.data.first() is tx.data.samples[0]
    assert tx.data.width == spec.type().width == 5 + 8 * lanes
    assert tx.data.header.last.typ == Bool()
    assert tx.data.samples[0].typ == SInt(8)
    for source, sink in zip(tx.data.signals(), rx.data.signals(), strict=True):
        assert source.kind == "output" and sink.kind == "input"
        assert source is not sink
        assert source._driver is sink._driver is None
    connect(tx, rx)
    assert rx.data.header.tag._driver is tx.data.header.tag
    assert rx.data.samples[1]._driver is tx.data.samples[1]
    if channel is Stream:
        assert tx.ready._driver is rx.ready


@pytest.mark.parametrize("channel", [Stream, Flow])
def test_array_of_records_uses_nested_names(channel):
    class Entry(Record):
        index = UInt(3)
        mark = Bool()

    io = IORecord(link=channel(ArrayType(Entry, 2)))
    assert isinstance(io.link.data[0], Entry)
    assert [leaf.name for leaf in io.link.data.signals()] == [
        "link_data_0_index", "link_data_0_mark", "link_data_1_index", "link_data_1_mark",
    ]
    assert all(leaf.kind == "output" for leaf in io.link.data.signals())


class Relay(Component):
    def __init__(self, channel):
        self.io = IORecord(rx=Flipped(channel(Packet)), tx=channel(Packet), fired=Output(Bool()))
        self.elaborate()

    def elaborate(self):
        connect(self.io.rx.view_as_flipped(), self.io.tx.view_as_flipped())
        self.io.fired <<= self.io.rx.fire()


@pytest.mark.parametrize("channel", [Stream, Flow])
def test_structured_transfer_and_emitted_ports(channel):
    reset_shared_cache()
    dut = Relay(channel)
    sim = Simulator(dut)
    sim.set("rx_valid", 1).set("rx_data_header_tag", 9).set("rx_data_header_last", 1)
    sim.set("rx_data_samples_0", -3).set("rx_data_samples_1", 42)
    if channel is Stream:
        sim.set("tx_ready", 0).eval()
        assert sim.get("rx_ready") == sim.get("fired") == 0
        assert sim.get("tx_valid") == 1
        sim.set("tx_ready", 1)
    sim.eval()
    assert sim.get("tx_valid") == sim.get("fired") == 1
    assert sim.get("tx_data_header_tag") == 9
    assert sim.get("tx_data_header_last") == 1
    assert sim.get("tx_data_samples_0", signed=True) == -3
    assert sim.get("tx_data_samples_1") == 42
    sim.set("rx_valid", 0).eval()
    assert sim.get("tx_valid") == sim.get("fired") == 0

    rtl = dut.to_verilog(name="Relay")
    assert "input signed [7:0] rx_data_samples_0;" in rtl
    assert "output [3:0] tx_data_header_tag;" in rtl
    assert ("tx_ready" in rtl) == (channel is Stream)


def test_packed_word_maps_to_fields_in_declaration_order():
    class Unpack(Component):
        def __init__(self):
            self.io = IORecord(word=Input(UInt(Packet.type().width)), tx=Stream(Packet))
            self.elaborate()

        def elaborate(self):
            self.io.tx.valid <<= 1
            self.io.tx.data <<= self.io.word

    reset_shared_cache()
    sim = Simulator(Unpack())
    word = 9 | (1 << 4) | (0xFD << 5) | (42 << 13)
    sim.set("word", word).set("tx_ready", 1).eval()
    assert sim.get("tx_data_header_tag") == 9
    assert sim.get("tx_data_header_last") == 1
    assert sim.get("tx_data_samples_0", signed=True) == -3
    assert sim.get("tx_data_samples_1") == 42


def test_composite_ports_keep_their_shape_and_simulate():
    class Echo(Component):
        def __init__(self):
            self.io = IORecord(rx=Input(Packet), tx=Output(Packet))
            self.elaborate()

        def elaborate(self):
            self.io.tx <<= self.io.rx

    reset_shared_cache()
    dut = Echo()
    assert isinstance(dut.io.rx, Packet) and isinstance(dut.io.tx, Packet)
    assert all(isinstance(leaf, Input) for leaf in dut.io.rx.signals())
    assert all(isinstance(leaf, Output) for leaf in dut.io.tx.signals())
    sim = Simulator(dut)
    sim.set("rx_header_tag", 9).set("rx_samples_0", -3).eval()
    assert sim.get("tx_header_tag") == 9
    assert sim.get("tx_samples_0", signed=True) == -3


@pytest.mark.parametrize("constructor", [Input, Output, Wire, Stream, Flow])
@pytest.mark.parametrize("field", [Input, Output, Wire, Register])
def test_declarations_reject_existing_hardware(constructor, field):
    leaf = field(UInt(4))
    for value in (leaf, CompositeRecord(data=leaf), Wire(Packet), Stream(UInt(8)), leaf + 1, 8):
        with pytest.raises(TypeError, match="HDLType"):
            constructor(value)
