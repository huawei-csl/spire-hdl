# Composite data types

Spire-HDL ships a small family of *composites*: structured Python objects that wrap one or
more HDL `Expr` leaves and behave as a single, bit-packable value.  All composites derive from
`HDLComposite` and share a common API for flattening to bits, packed assignment (`<<=`), and
element-wise assignment (`@=`).

For new layouts, start with [the type architecture](README_type_system.md). A `Record`
declares fields using descriptors. Use `Packet.type()` to inspect the layout, `Wire(Packet)`
to build wires and `Output(Packet)` to build an output. This page covers
the resulting values and the existing value-based APIs.

Source: [`src/spire/composite/`](../src/spire/composite).

| Type | Purpose | Source |
|---|---|---|
| `HDLComposite` | Abstract base — `to_bits`, `assign`, `<<=`, `@=` (see [Common API](#common-api)) | [`base.py`](../src/spire/composite/base.py) |
| [`Array`](#array) | N-dimensional vector of `Expr` or nested composites | [`array.py`](../src/spire/composite/array.py) |
| [`CompositeRecord`](#compositerecord) | Bundle of named fields — inline, subclass `__init__`, or `@dataclass` | [`record.py`](../src/spire/composite/record.py) |
| [`FixedPoint`](#fixedpoint) | Fixed-point view of a bitvector with arithmetic + quantization | [`fixed_point.py`](../src/spire/composite/fixed_point.py) |
| [`FloatingPoint`](#floatingpoint) | Floating-point view with `add` / `mul` helpers | [`floating_point.py`](../src/spire/composite/floating_point.py) |
| [`CompositeRegister`](#registers-of-composites) | One packed register holding any composite | [`register.py`](../src/spire/composite/register.py) |

## Common API

Every composite exposes:

- `to_list_first_level()` — first-level children (`Expr` or nested composite).
- `to_list()` — fully flattened list of `Expr` leaves.
- `signals()` — iterate over `Signal` leaves in packing order. A constant or computed expression
  raises `TypeError` when reached.
- `to_bits()` — single `Expr` bitvector (concat of all leaves).
- `typ` holds the layout descriptor. `width` reads its packed bit width.
- `assign(rhs)` / `<<= rhs` — *packed* assignment: pack rhs to bits, slice across leaves.
- `@= rhs` — *element-wise* assignment: drive each leaf from the matching rhs leaf.
- `get_wire_clone()` creates fresh wires from the descriptor and preserves hardware
  names. Numeric formats and arithmetic settings travel with the descriptor.
  The clone omits instance attributes such as debug labels.
  For a register, clone its structured `.value` view.
- `pipeline(value, cycles)` — see [Delaying a composite](#delaying-a-composite).

---

## `Array`

`ArrayType(element, rows, columns, ...)` declares dimensions from outermost to
innermost. Each dimension must be a positive integer. The last index varies fastest
when packing, with the all-zero index in the low bits.

```python
from spire import ArrayType, UInt, Wire

spec = ArrayType(UInt(8), 3, 4)
assert spec == ArrayType(ArrayType(UInt(8), 4), 3)
matrix = Wire(spec)
assert matrix.typ is spec
assert matrix.shape == spec.shape == (3, 4)
assert matrix.ndim == spec.ndim == 2
assert matrix.width == 96

matrix[0, 1] <<= 7
matrix[:, 2] <<= 0x030201  # rows 0, 1, 2 receive 1, 2, 3
assert matrix[:, 2].shape == (3,)

tensor = Wire(ArrayType(UInt(8), 2, 3, 4))
assert tensor[:, 1, ::2].shape == (2, 2)
tensor[1, :, :] @= matrix
```

Use `<<=` to drive packed bits and `@=` to drive corresponding leaves. Plain
`=` replaces elements in the Python collection. For example, `matrix[:, 0] = [a, b, c]`
replaces the three elements in column zero. Each slice needs an `Array`, list or
tuple with the selected length. A mismatched length raises `ValueError` before
any elements change.

Each array is nonempty and has a single element type. Nested arrays must agree
on their shape and element type. Construction and replacement reject mismatched
types, including differences in signedness. Spire validates the entire slice
before changing any entry. Use `<<=` to drive an existing row from packed bits.

Build an array from typed values. Use `Const(n, UInt(8))` for a byte constant.
When assigning to an existing scalar element, the destination supplies the type.
For example, `matrix[0, 1] <<= 7` drives the existing signal, while
`matrix[0, 1] = 7` replaces that element with a typed constant.

```python
from spire.composite.array import Array
from spire.expr import UInt, Const, Wire

# 1D vector of constants
v = Array([Const(1, UInt(8)), Const(2, UInt(8)), Const(3, UInt(8))])
print(v[0])         # first element (Expr)
print(v[1:3])       # Array of length 2

# 2D matrix — element access, row, column
mat = Array([
    Array([Const(1, UInt(8)), Const(2, UInt(8))]),
    Array([Const(3, UInt(8)), Const(4, UInt(8))]),
])
mat[0, 1]   # scalar at row 0 col 1
mat[0, :]   # row 0  (1D Array)
mat[:, 1]   # column 1  (1D Array)

# Element-wise assignment between two same-shape Arrays of wires
dst = Array([Wire(UInt(8)) for _ in range(4)])
src = Array([Wire(UInt(8)) for _ in range(4)])
dst @= src
```

---

## `CompositeRecord`

A `CompositeRecord` groups existing signals, expressions or nested composites
without changing names or directions. The field order determines packing.
Use `IORecord` to name ports and `Record` to declare a reusable layout.

```python
from spire import ArrayType, IORecord, Input, Output, Record, SInt, UInt, Wire
from spire.composite.record import CompositeRecord

class Packet(Record):
    addr = UInt(8)
    payload = SInt(16)
    lanes = ArrayType(UInt(4), 4)

io = IORecord(rx=Input(Packet), tx=Output(Packet))
io.tx <<= io.rx
scratch = Wire(Packet)
assert scratch.typ is Packet.type()
assert scratch.width == 40
assert scratch.addr is not io.rx.addr

# Group two existing fields for a packed operation.
operands = CompositeRecord(addr=scratch.addr, payload=scratch.payload)
assert operands.width == 24
```

The enclosing `IORecord` supplies prefixes such as `rx_addr` and `tx_lanes_0`.
Declared fields check their types at construction and on replacement. A field
declared as a named record requires an instance of that class so its methods
remain available. A field declared as an array accepts any array with
the matching descriptor, including a manually assembled one.

For a parameterized payload, use a [layout or class factory](README_type_system.md#parameterized-layouts).
For a mixed-direction interface, give an `IORecord` subclass an explicit constructor.
Annotate dynamic fields when the IDE needs to follow the enclosing IO path.

---

## `FixedPoint`

Bitvector view with an explicit total width, fractional width, and sign.  Provides
`add` / `sub` / `mul` with optional output type and quantization mode (`ARITHQuant`).

```python
from spire.composite.fixed_point import (
    ARITHQuant, FixedPoint, FixedPointType,
)
from spire.expr import Const

q8_8 = FixedPointType(width_total=16, width_frac=8, signed=True)

a = FixedPoint(q8_8, bits=Const(0x0180, q8_8.to_hdl_type()))   # 1.5
b = FixedPoint(q8_8, bits=Const(0x0040, q8_8.to_hdl_type()))   # 0.25

s_full = a + b                                  # full-precision sum (wider)
s_q88  = a.add(b, out_type=q8_8,                # quantized back to Q8.8
               q=ARITHQuant.WrpRnd)             # round, wrap on overflow
p_q88  = a.mul(b, out_type=q8_8, q=ARITHQuant.WrpTrc)
```

Supported quantization modes today: `WrpTrc` (wrap + truncate) and `WrpRnd` (wrap + round).
`Clp*` / `Sat*` modes are reserved.

---

## `FloatingPoint`

IEEE-style floating-point view (1 sign bit + exponent + fraction), parameterized by
`FloatingPointType(exponent_width, fraction_width)`.  Optional `subnormal_support`
selects a subnormal-aware multiplier.

```python
from spire.composite.floating_point import (
    FloatingPoint, FloatingPointType,
)
from spire.expr import Const

# binary16 (half precision)
ft = FloatingPointType(exponent_width=5, fraction_width=10)

raw_1p0 = 0x3C00
fp = FloatingPoint(ft, bits=Const(raw_1p0, ft.to_hdl_type()))

# field accessors
sign     = fp.sign        # 1-bit Expr
exponent = fp.exponent    # 5-bit Expr
fraction = fp.fraction    # 10-bit Expr

# Arithmetic preserves the floating-point format
a = FloatingPoint(ft, name="a")
b = FloatingPoint(ft, name="b")
y_mul = a * b
y_add = a + b
```

---

## Registers of composites

`Register(shape)` returns a value of the shape's own class in which every signal is a register.
Read its fields and call its methods directly:

```python
from spire import Register

stage = Register(a.typ, name="stage")
stage <<= a             # next state of every field
b = stage               # a's type, one cycle later
```

The registers are named after `name`, such as `stage_valid` and `stage_data` for a record or
`stage_0` and `stage_1` for an array. A `FixedPoint` or `FloatingPoint` is one register called `stage`.
Without `name`, the variable name is used, as with `Wire`.

- `init=` takes one packed constant, with the first field in the low bits.
- `reset=False` leaves every field out of the reset.
- Every field needs a next state. After assigning the whole value you can override one field, as
  in `stage.valid <<= 0`.

```python
from spire import Component, IORecord, Input, Output, UInt
from spire import Register
from spire.composite.fixed_point import FixedPoint, FixedPointType
from spire.expr import as_expr

q8_8 = FixedPointType(width_total=16, width_frac=8, signed=False)

class AccDemo(Component):
    def __init__(self):
        self.io = IORecord(x=Input(UInt(8)), y=Output(UInt(q8_8.width_total)))
        self.elaborate()

    def elaborate(self):
        acc = Register(q8_8, name="acc_reg", init=0)
        x_q = FixedPoint(q8_8, bits=as_expr(self.io.x) << q8_8.width_frac)

        acc <<= acc.add(x_q, out_type=q8_8)   # next-state assignment
        self.io.y <<= acc                      # driving an output collects the register automatically
```

### `CompositeRegister`

Use `CompositeRegister(shape)` to keep the whole composite in one packed register, for example to
have a single storage signal to inspect. Read `.value` for a structured view and `.bits` for the
storage signal. It takes the same `init`, `reset` and `name`.

```python
from spire import CompositeRegister

word = CompositeRegister(a.typ, name="a_reg")
word <<= a
b = word.value          # a's type, one cycle later
```

The view uses the register name as its explicit prefix. For example, a record has wires
`a_reg_valid` and `a_reg_data`, an array has `a_reg_0` and `a_reg_1`, and a single-leaf
composite has `a_reg_q`. Grouping the view in an `IORecord` preserves the register prefix.
Each read of `.value` builds a fresh view, so bind it once and assign the next state to
the register itself.

---

## Delaying a composite

Registers are for state you read and write. To simply *delay* a composite — retiming a
datapath, matching latency across two paths — use `pipeline`: it returns a new instance of the
same composite type, so field access, indexing and arithmetic keep working on the delayed value.

```python
from spire import pipeline

lanes = pipeline(vec, 2)                 # Array, two cycles later
held = pipeline(pkt)                     # record, one cycle later
result = pipeline(acc, 2)                # CompositeRegister, read as its .value type
sample = pipeline(fp, 2, enable=fire)    # stalls while enable is low
```

Each composite stage is one packed `CompositeRegister`. For any input type, `pipeline`
uses `name=`, then the result variable, then a generated prefix such as `pipe_0`.
For example, `lanes` above uses `lanes_d1` and `lanes_d2`.

For a payload with a separate valid bit, use `pipeline(pkt, 2, reset=False)`
and `pipeline(valid, 2, init=0)`. Give both pipelines the same enable signal.
Only read the delayed payload when its delayed valid bit is high.
The result is the last stage's `.value`, with leaf names such as `held_d1_valid`,
`lanes_d2_0` or `sample_d2_q`. Passing a `CompositeRegister` delays its contents.
See [`testing/test_pipeline.py`](../testing/test_pipeline.py).

---

Working tests demonstrate the full simulation flow:
[`testing/test_fixed_point.py`](../testing/test_fixed_point.py),
[`testing/test_floating_point.py`](../testing/test_floating_point.py),
[`testing/test_record.py`](../testing/test_composite_record.py),
[`testing/test_array2.py`](../testing/test_array2.py).
