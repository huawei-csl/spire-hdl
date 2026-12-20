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
| [`CompositeRegister`](#compositeregister) | Single register holding any packed composite | [`register.py`](../src/spire/composite/register.py) |

## Common API

Every composite exposes:

- `to_list_first_level()` — first-level children (`Expr` or nested composite).
- `to_list()` — fully flattened list of `Expr` leaves.
- `signals()` — iterate over `Signal` leaves in packing order. A constant or computed expression
  raises `TypeError` when reached.
- `to_bits()` — single `Expr` bitvector (concat of all leaves).
- `width` — total bit width.
- `assign(rhs)` / `<<= rhs` — *packed* assignment: pack rhs to bits, slice across leaves.
- `@= rhs` — *element-wise* assignment: drive each leaf from the matching rhs leaf.
- `get_wire_clone()` creates fresh wires for an existing value. Nested composites clone
  recursively and retain metadata such as numeric formats and arithmetic settings.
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

For arrays built from a descriptor, replacements must match the declared element
type. Integer literals use that element's width and signedness. Replacing a row
requires an array with a matching declared layout. Use `<<=` to drive an existing
row from packed bits.

You can also build an `Array` from existing expressions and composites. A record
counts as one element regardless of its fields. If rows differ in length or
nesting depth, the array still supports indexing, but `.shape` and `.ndim` raise
`ValueError`. A manually assembled array infers `.typ` from its current elements.
For mixed types or ragged rows, `.typ` returns `None` and `.width` still reports
the total packed width.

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

A bundle of named fields. Field names become signal names and direction is explicit
(`Input` / `Output`); fields may be `Signal` ports or nested composites (`Array`, fixed/float,
other records). `width`, `to_bits`, `<<=` (packed) and `@=` (element-wise) come from `HDLComposite`.

Use `CompositeRecord` to group existing signals and expressions. For a reusable type,
declare a `Record` with descriptors. This gives editors field names and keeps hardware
allocation at the call site.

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

The enclosing field names supply prefixes such as `rx_addr` and `tx_lanes_0`.
Declared fields check their types at construction and on replacement. A field
declared as a named record requires an instance of that class so its methods
remain available. A field declared as an array requires an array built from
the matching descriptor. A manually assembled array can change shape later.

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

# Arithmetic produces another FloatingPoint of the same ftype
a = FloatingPoint(ft, name="a")
b = FloatingPoint(ft, name="b")
y_mul = a * b
y_add = a + b
```

---

## `CompositeRegister`

Wraps any composite type in a single register: one packed `Signal(kind="reg")` underneath, a
structured `.value` view on top.  Use it when you want a register whose contents you read and
write as a structured composite, not raw bits.

For a descriptor, use `Register(shape, name="held")` or `CompositeRegister(shape, name="held")`.
Both compute storage width directly and build a structured view when you read `.value`.
For an existing value, use `CompositeRegister.like(value)`.

```python
from spire.composite.register import CompositeRegister

pipr = CompositeRegister.like(a, name="a_reg")   # same shape as `a`, whatever its type
pipr <<= a                                        # one pipeline stage, by hand
b = pipr.value                                    # a's type, one cycle later
```

The register is named `name`; the view's leaves are named after it — `a_reg_valid`, `a_reg_data`
for a record, `a_reg_0`, `a_reg_1` for an array, `a_reg_q` for a single-leaf composite. `.value`
builds a new view on every read, so bind it once.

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
        acc_val = acc.value           # FixedPoint view on the register
        x_q     = FixedPoint(q8_8, bits=as_expr(self.io.x) << q8_8.width_frac)

        acc <<= acc_val.add(x_q, out_type=q8_8)   # next-state assignment
        self.io.y <<= acc.bits        # driving an output collects the register automatically
```

---

## Delaying a composite

`CompositeRegister` is for state you read and write. To simply *delay* a composite — retiming a
datapath, matching latency across two paths — use `pipeline`: it returns a new instance of the
same composite type, so field access, indexing and arithmetic keep working on the delayed value.

```python
from spire import pipeline

vec_d  = pipeline(vec, 2)                  # Array  -> Array,  2 cycles later
pkt_d  = pipeline(pkt)                      # record -> record, 1 cycle (default)
acc_d  = pipeline(acc, 2)                   # CompositeRegister -> its .value type, delayed
fp_d   = pipeline(fp, 2, enable=fire)       # stalls while `enable` is low
```

Each stage is a `CompositeRegister.like(value)` named `<name>_d1`, `<name>_d2`, …, and the result
is the last stage's `.value` (leaves `pkt_d2_valid`, `vec_d2_0`, or `fp_d2_q` for one leaf) — so
`pipeline(a)` is exactly the by-hand stage shown above. Any composite works, custom ones included.
A `CompositeRegister` input is delayed via its `.value`.
See [`testing/test_pipeline.py`](../testing/test_pipeline.py).

---

Working tests demonstrate the full simulation flow:
[`testing/test_fixed_point.py`](../testing/test_fixed_point.py),
[`testing/test_floating_point.py`](../testing/test_floating_point.py),
[`testing/test_record.py`](../testing/test_composite_record.py),
[`testing/test_array2.py`](../testing/test_array2.py).
