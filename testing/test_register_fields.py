"""Register(shape) makes each signal of a composite its own register."""
import random

import pytest

from spire import (
    ArrayType, Bool, Component, CompositeRegister, FixedPointType, IORecord, Input, Output, Record, Register, SInt,
    Signal, Simulator, UInt, pipeline,
)
from spire.control_structures import if_
from spire.expr import reset_shared_cache


class Header(Record):
    tag = UInt(3)
    last = Bool()


class Packet(Record):
    header = Header
    samples = ArrayType(SInt(6), 2)


FIELDS = {"header_tag": 8, "header_last": 2, "samples_0": 64, "samples_1": 64}


class Hold(Component):
    """Hold a packet while `en` is low, in per-field or packed registers."""

    def __init__(self, packed: bool, init: int):
        self.io = IORecord(rx=Input(Packet), en=Input(Bool()), tx=Output(Packet))
        self.packed, self.init = packed, init
        self.elaborate()

    def elaborate(self):
        held = (CompositeRegister if self.packed else Register)(Packet, init=self.init, name="held")
        with if_(self.io.en):
            held <<= self.io.rx
        self.io.tx <<= held.value if self.packed else held


def test_fields_become_registers_named_after_the_value():
    reset_shared_cache()
    stage = Register(Packet, name="stage")
    assert isinstance(stage, Packet) and all(s.kind == "reg" for s in stage.signals())
    assert [s.name for s in stage.signals()] == [f"stage_{field}" for field in FIELDS]
    acc = Register(FixedPointType(8, 4))
    assert [(s.name, s.kind) for s in acc.signals()] == [("acc", "reg")]
    text = Hold(False, 0).to_verilog()
    assert "reg [2:0] held_header_tag;" in text and "reg signed [5:0] held_samples_1;" in text


def test_init_is_split_across_the_fields_from_the_low_bits():
    reg = Register(Packet, init=5 | 1 << 3 | (-3 & 63) << 4 | 12 << 10)
    assert [s._init.value for s in reg.signals()] == [5, 1, -3, 12]
    assert Register(FixedPointType(8, 4), init=-1).bits._init.value == -1
    assert all(s._init is None for s in Register(Packet).signals())
    with pytest.raises(ValueError):
        Register(Packet, init=1 << 16)          # does not fit the packed word
    for init in (reg, reg.header.tag + 1):
        with pytest.raises(ValueError, match="constant packed value"):
            Register(Packet, init=init)


def test_reset_free_fields():
    assert all(s._no_reset for s in Register(Packet, reset=False).signals())
    assert not any(s._no_reset for s in Register(Packet).signals())
    with pytest.raises(ValueError, match="reset"):
        Register(Packet, init=3, reset=False)


def test_per_field_and_packed_registers_behave_the_same():
    sims = []
    for packed in (False, True):
        reset_shared_cache()
        sims.append(Simulator(Hold(packed, init=0xBEEF)))
    rng = random.Random(0)

    def outputs():
        values = [[sim.eval().get(f"tx_{field}") for field in FIELDS] for sim in sims]
        assert values[0] == values[1]
        return values[0]

    for sim in sims:
        sim.reset()
    assert outputs() == [7, 1, -18, -17]     # the fields of 0xBEEF
    for sim in sims:
        sim.deassert_reset()
    for _ in range(100):
        inputs = {f"rx_{field}": rng.randrange(size) for field, size in FIELDS.items()} | {"en": rng.randrange(2)}
        for sim in sims:
            for name, value in inputs.items():
                sim.set(name, value)
            sim.step()
        outputs()


def test_one_field_can_have_its_own_next_state():
    class Count(Component):
        def __init__(self):
            self.io = IORecord(rx=Input(Packet), tx=Output(Packet))
            self.elaborate()

        def elaborate(self):
            stage = Register(Packet)
            stage <<= self.io.rx
            stage.header.tag <<= stage.header.tag + 1
            self.io.tx <<= stage

    reset_shared_cache()
    sim = Simulator(Count())
    sim.deassert_reset()
    sim.set("rx_header_tag", 6).set("rx_samples_1", 9)
    for _ in range(3):
        sim.step()
    sim.eval()
    assert sim.get("tx_header_tag") == 3 and sim.get("tx_samples_1") == 9


def test_pipeline_delays_a_composite_of_registers():
    reset_shared_cache()
    delayed = pipeline(Register(Packet, name="stage"))
    assert isinstance(delayed, Packet)


def test_reset_is_configured_once_per_signal(monkeypatch):
    configured = []
    original = Signal._set_reset
    monkeypatch.setattr(Signal, "_set_reset", lambda self, *args: (configured.append(self), original(self, *args)))
    signals = list(Register(Packet, init=5).signals())
    assert len(configured) == len(signals) and all(a is b for a, b in zip(configured, signals))
