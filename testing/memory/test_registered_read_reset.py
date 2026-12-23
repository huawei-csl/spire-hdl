"""A registered read has no reset arm in the emitted Verilog, so the simulator must hold it through reset too
(docs/README_semantics.md §3.2): on a bare reset pulse and on steps while reset is held."""
from __future__ import annotations

import pytest

from spire import Component, IORecord, Input, Output, UInt
from spire.expr import Bool, Const, reset_shared_cache
from spire.primitives.primitive_memory import MemoryPrimitive
from spire.primitives.primitive_memory_via_reg import MemoryPrimitive_via_reg
from spire.primitives.primitive_ram import RamPrimitive
from spire.primitives.primitive_rom import RomPrimitive
from spire.simulator import Simulator

INIT = [0x11, 0x22, 0x33, 0x44]


class Top(Component):
    def __init__(self, kind):
        self.io = IORecord(addr=Input(UInt(2)), en=Input(Bool()), dout=Output(UInt(8)))
        self._kind = kind
        self.elaborate()

    def elaborate(self):
        mem = self._kind(UInt(8), depth=4, init=INIT, registered_read=True)
        ram = self._kind is RamPrimitive
        addr, en, data = ("r0_addr", "r0_en", "r0_data") if ram else ("read_addr", "read_enable", "read_data")
        if self._kind is not RomPrimitive:
            names = ("w0_addr", "w0_data", "w0_en") if ram else ("write_addr", "write_data", "write_enable")
            for n, w in zip(names, (2, 8, 1)):
                port = getattr(mem.io, n)
                port <<= Const(0, UInt(w))
        read_addr, read_en = getattr(mem.io, addr), getattr(mem.io, en)
        read_addr <<= self.io.addr
        read_en <<= self.io.en
        self.io.dout <<= getattr(mem.io, data)


@pytest.fixture(params=[RamPrimitive, MemoryPrimitive, RomPrimitive, MemoryPrimitive_via_reg], ids=lambda k: k.__name__)
def sim(request):
    reset_shared_cache()
    s = Simulator(Top(request.param).to_ir("top", with_clock=True, with_reset=True))
    s.deassert_reset()
    s.set("en", 1).set("addr", 1).step()
    assert s.get("dout") == 0x22
    return s


def test_reset_pulse_holds_the_read_register(sim):
    sim.set("en", 0).reset()
    assert sim.get("dout") == 0x22
    sim.deassert_reset()
    assert sim.get("dout") == 0x22


def test_steps_under_reset_hold_when_disabled_and_capture_when_enabled(sim):
    sim.set("en", 0).set("addr", 3).reset().step(2)
    assert sim.get("dout") == 0x22
    sim.set("en", 1).step()
    assert sim.get("dout") == 0x44
