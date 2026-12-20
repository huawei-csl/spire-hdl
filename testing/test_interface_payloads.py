"""Structured payloads use the ordinary record, array, and interface operations."""
import pytest

from spire import Bool, Component, Flipped, Input, IORecord, Output, Register, SInt, Simulator, UInt, Wire, connect
from spire.composite.array import Array
from spire.composite.base import HDLComposite
from spire.composite.record import CompositeRecord
from spire.composite.register import CompositeRegister
from spire.expr import reset_shared_cache
from spire.interfaces import Flow, Stream


class Packet(CompositeRecord):
    def __init__(self, lanes):
        self.lane_count = lanes
        super().__init__(header=CompositeRecord(tag=Wire(UInt(4)), last=Wire(Bool())),
                         samples=Array([Wire(SInt(8)) for _ in range(lanes)]))

    def first(self):
        return self.samples[0]


@pytest.mark.parametrize("channel", [Stream, Flow])
def test_reusing_a_shape_does_not_share_ports_or_drivers(channel):
    shape = Packet(2)
    shape.header.tag <<= 5
    tx = channel(shape)
    rx = Flipped(channel(shape))
    assert isinstance(tx.data, Packet)
    assert tx.data.lane_count == 2
    assert tx.data.first() is tx.data.samples[0]
    assert tx.data.width == shape.width == 21
    assert tx.data.header.last.typ == Bool()
    assert tx.data.samples[0].typ == SInt(8)
    for original, source, sink in zip(shape.signals(), tx.data.signals(), rx.data.signals(), strict=True):
        assert original.kind == "wire" and source.kind == "output" and sink.kind == "input"
        assert isinstance(source, Output)
        assert source._driver is None and sink._driver is None
    assert shape.header.tag._driver is not None
    connect(tx, rx)
    assert rx.data.header.tag._driver is tx.data.header.tag
    assert rx.data.samples[1]._driver is tx.data.samples[1]
    if channel is Stream:
        assert tx.ready._driver is rx.ready


@pytest.mark.parametrize("channel", [Stream, Flow])
def test_array_of_records_uses_new_paths_and_keeps_explicit_names(channel):
    shape = Array([CompositeRecord(index=Wire(UInt(3)), flag=Wire(Bool(), name="mark")) for _ in range(2)])
    original = [(leaf.name, leaf.kind) for leaf in shape.signals()]
    io = IORecord(link=channel(shape))
    assert [leaf.name for leaf in io.link.data.signals()] == [
        "link_data_0_index", "link_data_0_mark", "link_data_1_index", "link_data_1_mark",
    ]
    assert all(leaf.kind == "output" for leaf in io.link.data.signals())
    assert [(leaf.name, leaf.kind) for leaf in shape.signals()] == original


class Relay(Component):
    def __init__(self, channel):
        packet = Packet(2)
        self.io = IORecord(rx=Flipped(channel(packet)), tx=channel(packet), fired=Output(Bool()))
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
            packet = Packet(2)
            self.io = IORecord(word=Input(UInt(packet.width)), tx=Stream(packet))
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
            packet = Packet(2)
            self.io = IORecord(rx=packet.as_input(), tx=packet.as_output())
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


@pytest.mark.parametrize("constructor", [HDLComposite.as_input, HDLComposite.as_output, Stream, Flow])
@pytest.mark.parametrize("field", [Input, Output, Register])
def test_rejects_directed_or_registered_fields_even_when_nested(constructor, field):
    leaf = field(UInt(4))
    shape = CompositeRecord(items=Array([CompositeRecord(value=leaf)]))
    with pytest.raises(TypeError, match="wire-only"):
        constructor(shape)


@pytest.mark.parametrize("constructor", [HDLComposite.as_input, HDLComposite.as_output, Stream, Flow])
def test_rejects_mixed_directions_and_expressions(constructor):
    with pytest.raises(TypeError, match="wire-only"):
        constructor(Stream(UInt(8)))
    with pytest.raises(TypeError, match="wire-only"):
        constructor(CompositeRecord(value=Wire(UInt(4)) + 1))
    with pytest.raises(TypeError, match="wire-only"):
        constructor(CompositeRegister.like(Packet(2)))


def test_invalid_payload_fails_at_construction():
    with pytest.raises(TypeError, match="HDLType"):
        Stream(8)


@pytest.mark.parametrize("scalar", [Input, Output, Wire])
def test_scalar_constructors_reject_composite_shapes(scalar):
    with pytest.raises(TypeError, match="HDLType"):
        scalar(Packet(2))


def test_port_methods_create_independent_ports_without_changing_the_template():
    packet = Packet(2)
    packet.header.tag <<= 7
    rx = packet.as_input()
    tx = packet.as_output()
    assert isinstance(rx, Packet) and isinstance(tx, Packet)
    assert rx.first() is rx.samples[0]
    assert rx.header.tag.name == tx.header.tag.name == "header_tag"
    assert packet.header.tag._driver is not None
    assert all(leaf.kind == "wire" for leaf in packet.signals())
    assert all(leaf._driver is None for leaf in rx.signals())
    assert all(leaf._driver is None for leaf in tx.signals())
    connect(tx, rx)
    assert rx.header.tag._driver is tx.header.tag
