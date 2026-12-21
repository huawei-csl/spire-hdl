"""Composite IO leaf naming: field-path port names at any nesting depth; explicit names survive.

Every enclosing record rebuilds its subtree's names from scratch, so a leaf port is always
`<field path to parent>_<field key or explicit name>` with each segment appearing exactly once —
regardless of nesting depth or construction order. An explicit `name=` survives as the last
segment: records also merely group existing signals (operand bundles), so wrapping must not
rename what the user named.
"""
from spire import Bool, Component, Input, IORecord, Output, UInt, Wire
from spire.composite.array import Array
from spire.composite.record import CompositeRecord
from spire.expr import Signal, reset_shared_cache
from spire.interfaces import Stream


def _leaf_names(composite):
    return [leaf.name for leaf in composite.to_list()]


def test_depth1_field_and_explicit_names():
    reset_shared_cache()
    io = IORecord(addr=Input(UInt(4)), q=Output(UInt(4)), named=Input(UInt(4), name="my_addr"))
    assert _leaf_names(io) == ["addr", "q", "my_addr"]


def test_depth2_single_path_segments():
    reset_shared_cache()
    io = IORecord(bus=CompositeRecord(hdr=CompositeRecord(addr=Input(UInt(4)), my=Input(UInt(4), name="my_addr")),
                                      data=Input(UInt(8))))
    assert _leaf_names(io) == ["bus_hdr_addr", "bus_hdr_my_addr", "bus_data"]


def test_depth3_single_path_segments():
    reset_shared_cache()
    io = IORecord(top=CompositeRecord(mid=CompositeRecord(low=CompositeRecord(x=Input(UInt(2))))))
    assert _leaf_names(io) == ["top_mid_low_x"]


def test_stream_in_record():
    reset_shared_cache()
    io = IORecord(link=CompositeRecord(tx=Stream(UInt(8))))
    assert _leaf_names(io) == ["link_tx_valid", "link_tx_ready", "link_tx_data"]


def test_record_in_array_in_record():
    reset_shared_cache()
    io = IORecord(lanes=Array([CompositeRecord(v=Input(Bool()), d=Input(UInt(4))) for _ in range(2)]))
    assert _leaf_names(io) == ["lanes_0_v", "lanes_0_d", "lanes_1_v", "lanes_1_d"]


def test_explicit_name_replaces_leaf_key_only():
    reset_shared_cache()
    io = IORecord(bus=CompositeRecord(addr=Input(UInt(4), name="my_addr")))
    assert _leaf_names(io) == ["bus_my_addr"]


def test_wire_fields_get_field_path_names():
    reset_shared_cache()
    rec = IORecord(top=Wire(UInt(4)), sub=CompositeRecord(inner=Wire(UInt(4))),
                          named=Wire(UInt(4), name="kept"))
    assert _leaf_names(rec) == ["top", "sub_inner", "kept"]

def test_grouping_existing_hardware_never_renames_ports():
    from spire import ArrayType
    from spire.interfaces import Flow
    matrix = Input(ArrayType(UInt(4), 2, 2), name="a")
    bus = Flow(UInt(3))
    IORecord(source=bus)
    for leaf in matrix.signals():
        CompositeRecord(a=leaf)
    CompositeRecord(other=bus)
    assert _leaf_names(matrix) == ["a_0_0", "a_0_1", "a_1_0", "a_1_1"]
    assert _leaf_names(bus) == ["source_valid", "source_data"]


def test_wrapping_existing_named_signals_does_not_rename_them():
    reset_shared_cache()
    port = Signal(typ=UInt(4), kind="input", name="a_0_0")  # e.g. a parent's port fed to an operand bundle
    _ = CompositeRecord(a=port)
    assert port.name == "a_0_0"


class _Depth2Comp(Component):
    def __init__(self):
        self.io = IORecord(bus=CompositeRecord(hdr=CompositeRecord(addr=Input(UInt(4))), data=Input(UInt(4))),
                           q=Output(UInt(4)))
        self.elaborate()

    def elaborate(self):
        self.io.q <<= self.io.bus.hdr.addr + self.io.bus.data


def test_depth2_component_emits_path_ports():
    reset_shared_cache()
    v = _Depth2Comp().to_verilog("depth2")
    assert "bus_hdr_addr" in v and "bus_data" in v
    assert "hdr_hdr" not in v and "bus_bus" not in v


def test_get_ios_passes_composite_io_through_so_reads_never_rename():
    reset_shared_cache()
    c = _Depth2Comp()
    io = c.get_ios()
    assert c.get_ios() is io and c.io is io  # IORecord io is returned as-is, never re-wrapped
    leaf = io.to_list()[0]
    leaf.name = "bus_hdr_addr_1"  # emitter-style uniquification
    assert c.get_ios().to_list()[0].name == "bus_hdr_addr_1"  # a later read must not clobber it
