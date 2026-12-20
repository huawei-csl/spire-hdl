# Composite data types

Spire-HDL ships a small family of *composites*: structured Python objects that wrap one or
more HDL `Expr` leaves and behave as a single, bit-packable value.  All composites derive from
`HDLComposite` and share a common API for flattening to bits, packed assignment (`<<=`), and
element-wise assignment (`@=`).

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
- `as_input()` and `as_output()` — create fresh ports from a wire-only shape, preserving
  the composite type and leaving the original untouched.
- `to_bits()` — single `Expr` bitvector (concat of all leaves).
- `width` — total bit width.
- `assign(rhs)` / `<<= rhs` — *packed* assignment: pack rhs to bits, slice across leaves.
- `@= rhs` — *element-wise* assignment: drive each leaf from the matching rhs leaf.
- `get_wire_clone()` — a fresh, wire-backed value with the same *shape* and no wiring. Generic:
  implemented once on `HDLComposite`, so a new composite type gets it for free. Leaves become new
  `Wire`s and nested composites clone recursively; descriptions (widths, a `FixedPointType`, an
  adder config) are shared with the template. Override only where construction genuinely differs —
  a type-driven factory (`FixedPoint`), a class-fixed shape (`TemplateRecord`), or a value that
  must not be cloned (`CompositeRegister` — clone its `.value` instead).
- `wire_like(template)` — classmethod shim onto `get_wire_clone()`. `FixedPoint` / `FloatingPoint`
  also accept their *type* (`FixedPoint.wire_like(q8_8)`), which needs no template value.
- `pipeline(value, cycles)` — see [Delaying a composite](#delaying-a-composite).

---

## `Array`

`Array` is an ordered, possibly nested, sequence of `Expr` or other composites.  It supports
N-dimensional indexing with `tuple`/`slice` keys.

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

There is a single record type — build it whichever way fits:

```python
from dataclasses import dataclass
from spire.composite.record import CompositeRecord
from spire.composite.array import Array
from spire.expr import UInt, SInt, Wire, Input, Output

# 1. inline / dynamic — the field set is decided at the call site
io = CompositeRecord(addr=Input(UInt(8)), data=Output(SInt(16)))

# 2. a subclass whose __init__ calls super().__init__(...) — reusable / parameterized
class Packet(CompositeRecord):
    def __init__(self, n=4):
        super().__init__(
            addr=Wire(UInt(8)),
            payload=Wire(SInt(16)),
            lanes=Array([Wire(UInt(4)) for _ in range(n)]),   # nested composite
        )

# 3. a @dataclass subclass — declarative; fields are passed at construction
@dataclass
class MMAcIO(CompositeRecord):
    A: Array
    Y: Array

p0, p1 = Packet(), Packet()
assert p0.addr is not p1.addr          # each instance builds its own wires
assert p0.width == 8 + 16 + 4 * 4      # = 40 bits
p0 @= p1                                # element-wise (field-by-field) copy
p0 <<= p1.to_bits()                     # packed: slice the 40-bit vector across all leaves
```

### Reusing a packet as a port

Use a record of wires to describe the fields once. Each port gets fresh signals of the
requested direction. The record type, field order and methods stay the same.

```python
from spire import IORecord

packet = Packet()
io = IORecord(rx=packet.as_input(), tx=packet.as_output())
io.tx <<= io.rx
scratch = packet.get_wire_clone()
```

The enclosing field names supply the prefixes, for example `rx_addr` and `tx_lanes_0`.
Use `name=` on individual leaves. For internal wires use `Packet()` or
`packet.get_wire_clone()`. Keep `Input(UInt(8))`, `Output(UInt(8))` and `Wire(UInt(8))`
for individual signals. The same wire-only rule applies to [stream payloads](README_interfaces.md#structured-payloads).

### Autocomplete / type hints

Fields set through `super().__init__(**kwargs)` are invisible to the IDE. To autocomplete
`rec.<field>`, *declare* the fields as class-level **annotations** (type hints only — not values,
so nothing is shared between instances) and build them in `__init__`:

```python
class Packet(CompositeRecord):
    addr:    Wire          # annotations -> autocomplete on packet.addr / packet.payload
    payload: Wire
    def __init__(self):
        super().__init__(addr=Wire(UInt(8)), payload=Wire(SInt(16)))
```

The `@dataclass` form gives the same autocomplete for free (its fields are declared). To also
autocomplete `component.io.<field>`, annotate the attribute on the component class (`io: Packet`) —
see `FifoIO` / `MemoryIO` in `spire/primitives` for the pattern.

> **Deprecated:** declaring fields as class-attribute *values* (`addr = Wire(UInt(8))`) is the old
> `TemplateRecord`, kept only for its tests — it reads as shared class state but silently clones per
> instance. Prefer the forms above.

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

Build it from a class plus its constructor arguments, or from a value you already have with
`CompositeRegister.like(value)` — the latter needs no arguments restated, so it works for
records and arrays too:

```python
pipr = CompositeRegister.like(a, name="a_reg")   # same shape as `a`, whatever its type
pipr <<= a                                        # one pipeline stage, by hand
b = pipr.value                                    # a's type, one cycle later
```

The register is named `name`; the view's leaves are named after it — `a_reg_valid`, `a_reg_data`
for a record, `a_reg_0`, `a_reg_1` for an array, `a_reg_q` for a single-leaf composite. `.value`
builds a new view on every read, so bind it once.

```python
from spire import Component, IORecord, Input, Output, UInt
from spire.composite.register import CompositeRegister
from spire.composite.fixed_point import FixedPoint, FixedPointType
from spire.expr import as_expr

q8_8 = FixedPointType(width_total=16, width_frac=8, signed=False)

class AccDemo(Component):
    def __init__(self):
        self.io = IORecord(x=Input(UInt(8)), y=Output(UInt(q8_8.width_total)))
        self.elaborate()

    def elaborate(self):
        acc = CompositeRegister(FixedPoint, q8_8, name="acc_reg", init=0)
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
