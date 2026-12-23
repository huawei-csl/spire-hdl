"""Dimensions, indexing, replacement and hardware assignment for nested arrays."""
import pytest

from spire import ArrayType, Bool, Component, CompositeRegister, IORecord, Input, Output, Record, SInt, Signal, Simulator, UInt, Wire
from spire.composite.array import Array
from spire.expr import Const, reset_shared_cache
from spire.interfaces import Stream


def test_variadic_dimensions_normalize_to_nested_arrays():
    byte = UInt(8)
    spec = ArrayType(byte, 2, 3, 4)
    vector = ArrayType(element=byte, length=4)
    matrix = ArrayType(vector, 3)
    assert spec == ArrayType(matrix, 2)
    assert spec.length == 2
    assert matrix.shape == (3, 4)
    assert vector.shape == (4,)
    assert vector.ndim == 1

    tensor = Wire(spec)
    assert tensor.shape == spec.shape == (2, 3, 4)
    assert tensor.ndim == spec.ndim == 3
    assert tensor.width == spec.width == 192
    plane = tensor[1]
    assert isinstance(plane, Array)
    row = plane[2]
    assert isinstance(row, Array)
    cell = tensor[1, 2, 3]
    assert isinstance(cell, Signal) and cell.kind == "wire" and cell is row[3]
    assert cell.name == "tensor_1_2_3"
    for view, shape in ((tensor[:, -1, 1::2], (2, 2)),
                        (tensor[::-1, 0, :], (2, 4)),
                        (tensor[0, :, -1], (3,))):
        assert isinstance(view, Array) and view.shape == shape


@pytest.mark.parametrize("dimensions", [(0,), (2, -1), (1, 2, 0), (2, True), (2, 3.5)])
def test_each_dimension_must_be_a_positive_integer(dimensions):
    with pytest.raises(ValueError, match="positive integer"):
        ArrayType(UInt(8), *dimensions)


def test_named_record_arrays_keep_methods_and_port_paths():
    class Packet(Record):
        tag = UInt(3)
        last = Bool()

        def is_last(self):
            return self.last

    packets = ArrayType(Packet, 2, 3)
    tx = Stream(packets)
    IORecord(tx=tx)
    data = tx.data
    assert data.shape == (2, 3)
    outgoing = data[1, 2]
    assert isinstance(outgoing, Packet)
    assert outgoing.is_last().name == "tx_data_1_2_last"
    assert data[0, 0] is not data[1, 2]
    held = CompositeRegister(packets, name="held")
    assert held.bits.width == 24
    q = held.value
    assert q.shape == (2, 3)
    stored = q[1, 2]
    assert isinstance(stored, Packet)
    assert stored.is_last().name == "held_1_2_last"


def test_plain_assignment_replaces_in_place_and_handles_overlapping_slices():
    matrix = Wire(ArrayType(UInt(4), 2, 3))
    row = matrix[1]
    assert isinstance(row, Array)
    new = Wire(UInt(4))
    matrix[-1, 1] = new
    assert row[1] is new
    old = matrix.to_nested_list()
    matrix[:, ::-1] = matrix
    for i in range(2):
        for j in range(3):
            assert matrix[i, j] is old[i][2 - j]
    matrix[:, 0] = [2, 3]
    matrix[0, 1:] = (4, 5)
    a, b = matrix[1, 0], matrix[0, 2]
    assert isinstance(a, Const) and a.value == 3
    assert isinstance(b, Const) and b.value == 5
    assert matrix.shape == (2, 3)


def test_slice_errors_do_not_partially_modify_the_array():
    matrix = Wire(ArrayType(UInt(4), 2, 3))
    before = list(matrix.signals())
    with pytest.raises(ValueError, match="slice"):
        matrix[:, :] = [[1, 2, 3], [4, 5]]
    with pytest.raises(TypeError, match="slice"):
        matrix[:, 1] = 7
    with pytest.raises(TypeError, match="Too many indices"):
        matrix[0, 1, 2] = 3
    with pytest.raises(IndexError):
        matrix[0, 3] = 2
    assert all(a is b for a, b in zip(before, matrix.signals(), strict=True))


def test_manual_arrays_reject_ragged_rows_and_mismatched_replacements():
    def row(n):
        return Array([Wire(UInt(2)) for _ in range(n)])

    rows = Array([row(2), row(2)])
    assert rows.shape == (2, 2)
    with pytest.raises(TypeError, match="declared type"):
        rows[1] = row(1)
    with pytest.raises(TypeError, match="declared type"):
        Array([row(2), row(1)])
    with pytest.raises(TypeError, match="declared type"):
        rows[0, 0] = Wire(SInt(2))
    assert rows.typ == ArrayType(UInt(2), 2, 2)
    assert rows.width == rows.to_bits().width == 8


@pytest.mark.parametrize("literal", [True, 0, -1, 7])
def test_array_constructor_requires_typed_elements(literal):
    x = Wire(UInt(4))
    for values in ([literal], [literal, x], [x, literal]):
        with pytest.raises(TypeError):
            Array(values)


def test_array_literals_need_a_destination_type():
    x = Wire(UInt(4))
    array = Array([x, Const(1, x.typ)])
    assert array.typ == ArrayType(UInt(4), 2)
    array[0] <<= 3
    assert array[0] is x and x._driver is not None
    array[1] = 7
    assert array[1].typ == x.typ
    with pytest.raises(ValueError, match="representable"):
        array[1] = 16
    with pytest.raises(TypeError, match="declared type"):
        Array([x, Wire(SInt(4))])


def test_indexed_drives_keep_signal_identity_and_pack_last_axis_first():
    class Ports(IORecord):
        column: Array
        word: Output

    class Matrix(Component):
        io: Ports

        def __init__(self):
            self.io = Ports(column=Input(ArrayType(UInt(4), 2)), word=Output(UInt(24)))
            self.elaborate()

        def elaborate(self):
            values = Wire(ArrayType(UInt(4), 2, 3))
            before = list(values.signals())
            column = values[:, 0]
            assert isinstance(column, Array)
            column @= self.io.column
            values[:, 1] <<= 0x52
            values[0, 2] <<= 3
            values[1, 2] <<= 6
            assert all(a is b for a, b in zip(before, values.signals(), strict=True))
            self.io.word <<= values

    reset_shared_cache()
    dut = Matrix()
    sim = Simulator(dut)
    sim.set("column_0", 1).set("column_1", 4).eval()
    assert sim.get("word") == 0x654321
    rtl = dut.to_verilog("Matrix")
    assert "input [3:0] column_1;" in rtl
    assert "output [23:0] word;" in rtl
