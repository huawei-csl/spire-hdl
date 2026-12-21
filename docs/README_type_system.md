# Spire type architecture

A **descriptor** describes a layout. A **value** carries hardware signals or expressions.
For example, `Packet.type()` gives you the width and field layout before any signals exist.
`Wire(Packet)` creates wires that you can drive.

## Define a record once

```python
from spire import ArrayType, Bool, IORecord, Input, Output, Record, SInt, UInt, Wire
from spire.interfaces import Flow, Stream

class Header(Record):
    tag = UInt(3)
    last = Bool()

class Packet(Record):
    header = Header
    samples = ArrayType(SInt(6), 2)

    def is_last(self):
        return self.header.last

packet = Packet.type()
assert packet.width == 16
assert Header.tag.width == 3

io = IORecord(rx=Input(Packet), tx=Output(Packet))
io.tx <<= io.rx
assert isinstance(io.rx, Packet)
assert io.tx.is_last() is io.tx.header.last
```

The field declarations belong to the class. Every instance has its own hardware in the
same order. `Header.tag` describes three bits, while `io.rx.header.tag` is an input
named `rx_header_tag`. Record methods work on wires, ports, channel data and register views.

The first declared field occupies the low bits. Arrays pack index zero first. This packet has
the following layout.

| Packed bits | Field | Interpretation |
|---|---|---|
| 2–0 | `header.tag` | unsigned |
| 3 | `header.last` | Boolean |
| 9–4 | `samples[0]` | signed |
| 15–10 | `samples[1]` | signed |

## Type descriptors and value classes

A descriptor gives the layout before any signals exist. The two base classes
describe opposite directions of the same relationship.

- `HDLShape[T]` describes the value a constructor builds. For example,
  `Wire(Packet.type())` produces a `Packet`.
- [`HDLValue[Layout]`](../src/spire/hdl_traits.py) carries the descriptor you
  read through `.typ`. For example, `Wire(Packet).typ` is a `RecordType[Packet]`.

| Family | Descriptor base | Value base | Implements `Assignable` |
|---|---|---|---|
| Scalar | `HDLType` | `Expr` | `Signal` |
| Composite | `HDLCompositeType[T]` | `HDLComposite` | `HDLComposite` |

A scalar expression such as `a + b` has an `HDLType`. To drive a scalar, use a
`Signal` such as a `Wire`. A composite can be driven when its leaves are assignable.

### Concrete types

The [constructors](../src/spire/construction.py) create fresh hardware from a
descriptor. For a composite, `Wire`, `Input` and `Output` select the kind of each
signal leaf. The outer value keeps its composite class.

| Family | Descriptor class | Example descriptor `T` | Construction | Value class |
|---|---|---|---|---|
| Boolean | `HDLType` | `Bool()` | `Wire(T)` | `Wire` |
| Unsigned integer | `HDLType` | `UInt(8)` | `Input(T)` | `Input` |
| Signed integer | `HDLType` | `SInt(8)` | `Output(T)` | `Output` |
| Named record | `RecordType[Packet]` | `Packet.type()` | `Input(T)` or `Input(Packet)` | `Packet` |
| Inline record | `RecordType[CompositeRecord]` | `RecordType(addr=UInt(8), last=Bool())` | `Output(T)` | `CompositeRecord` |
| Array | `ArrayType` | `ArrayType(Packet, 3, 4)` | `Wire(T)` | `Array` |
| Fixed point | `FixedPointType` | `FixedPointType(16, 8)` | `Wire(T)` | `FixedPoint` |
| Floating point | `FloatingPointType` | `FloatingPointType(5, 10)` | `Wire(T)` | `FloatingPoint` |

`Bool`, `UInt` and `SInt` are factory functions that return `HDLType`. Any of
the three can be used with any signal constructor. For a named record,
`Packet.type()` and `io.rx.typ` both have type `RecordType[Packet]`, so
`Wire(Packet)`, `Wire(Packet.type())` and `Wire(io.rx.typ)` all produce a
`Packet` with its methods.

### Descriptor and value hierarchies

The two trees show inheritance within each family. The [value hierarchy](#value-hierarchy)
also shows which classes implement the assignment interface.

```text
Type descriptors                    Hardware values

HDLShape[T]                         HDLValue[Layout]
├── HDLType                         ├── Expr (Layout = HDLType)
│                                   │   ├── Const
│                                   │   ├── Signal
│                                   │   │   ├── Wire
│                                   │   │   ├── Input
│                                   │   │   ├── Output
│                                   │   │   └── Register
│                                   │   └── Other expressions
└── HDLCompositeType                └── HDLComposite[Layout]
    ├── RecordType                      ├── CompositeRecord
    │                                   │   ├── Record
    │                                   │   └── IORecord
    ├── ArrayType                       ├── Array
    │                                   ├── Numeric
    ├── FixedPointType                  │   ├── FixedPoint
    └── FloatingPointType               │   └── FloatingPoint
                                        └── CompositeRegister
```

[`shape.py`](../src/spire/shape.py) defines the shared bases and scalar types. Each
composite descriptor lives with its value class in [array.py](../src/spire/composite/array.py),
[record.py](../src/spire/composite/record.py), [fixed_point.py](../src/spire/composite/fixed_point.py)
or [floating_point.py](../src/spire/composite/floating_point.py).

All descriptors expose a packed `width`. Composite descriptors also describe their
storage word through `to_hdl_type()`. Built-in descriptors are immutable, so values
can share the same layout and still have independent signals and drivers.

## Where a value keeps its type

`HDLValue` stores the descriptor and reads `width` directly from `self.typ.width`.
This works for expressions and composites without traversing any leaves.
Scalar and composite values expose a read-only `.typ`. In custom `Expr`
constructors, replace `self.typ = typ` with `super().__init__(typ)`.

A named record shares its class layout.
An anonymous record or array keeps the descriptor passed to its constructor.
For a numeric value or composite register, `value.bits.typ` describes the packed
word. For fixed-point and floating-point values, `value.typ` describes the numeric format.

```python
from spire import FixedPointType, RecordType, Register

rx = Input(Packet)
assert rx.typ is Packet.type()
assert rx.header.typ is Header.type()
assert rx.samples.typ is Packet.samples

layout = RecordType(tag=UInt(4), amount=FixedPointType(12, 4))
word = Wire(layout)
assert word.typ is layout
assert word.amount.typ.width_frac == 4
assert word.amount.bits.typ == SInt(12)
held = Register(word.typ)
assert held.typ is held.value.typ is layout
assert held.bits.typ == UInt(16)
```

Field order and child types come from the composite descriptor. A register can
allocate its packed word from the descriptor even when the source contains expressions.

```python
from spire import pipeline
from spire.composite.array import Array
from spire.composite.record import CompositeRecord
from spire.expr import Const

copy = Wire(rx.typ)
assert isinstance(copy, Packet) and copy.header.tag is not rx.header.tag
assert copy.is_last() is copy.header.last
counts = Array([Const(n, UInt(3)) for n in (1, 2, 7)])
group = CompositeRecord(packet=rx, counts=counts)
assert group.typ.fields["counts"] == ArrayType(UInt(3), 3)
assert group.width == 25
assert pipeline(group).typ is group.typ
```

`CompositeRecord` groups existing hardware and preserves its names. `IORecord`
assigns hierarchical port names. A group infers its fields once, so attaching a
debug signal later leaves its layout unchanged. Replacing a declared field requires
the same descriptor, including field order and the value class. Directions belong
to the leaves. Use `get_wire_clone()` when you also want the original names.

### Arrays and numeric formats

An [array](README_composite_types.md#array) and its descriptor both expose
`.shape` and `.ndim`. For `ArrayType(Packet, 3, 4)` these are `(3, 4)` and `2`.
The last index varies fastest, so `packets[0, 1]` follows `packets[0, 0]`
in the packed word.

[`Numeric[Format]`](../src/spire/composite/base.py) shares the packed signal,
assignment and port naming code for `FixedPoint` and `FloatingPoint`.
The type parameter keeps `.typ` precise. For example, `FixedPoint` inherits
from `Numeric[FixedPointType]`, so a type checker can follow `x.typ.width_frac`.
Each subclass implements its own arithmetic.

[`FloatingPointType`](../src/spire/composite/floating_point.py) carries the numeric
format and optional adder and multiplier settings. Rebuilt views share these
configuration objects, so treat them as read-only. Array elements must agree on
both format and settings. Arithmetic between matching formats uses the left
operand's implementation settings.

### Parameterized layouts

Use `RecordType` directly for an inline layout or one that depends on arguments.
`Packet.type()` always returns the descriptor declared by `Packet`.

```python
from spire import RecordType
from spire.composite.record import CompositeRecord

class BurstType(RecordType[CompositeRecord]):
    def __init__(self, count):
        super().__init__(addr=UInt(32), beats=ArrayType(Packet, count))

burst = BurstType(4)
assert burst.width == 96
assert isinstance(Wire(burst).beats[0], Packet)
```

To keep methods with a different layout, subclass `Packet` and redeclare the
changed fields. Inherited fields keep their positions and new fields come last.
A factory can return the class for a particular configuration. Bind the class
once and reuse it across endpoints.

```python
def packet_type(lanes):
    class SizedPacket(Packet):
        samples = ArrayType(SInt(6), lanes)

    return SizedPacket

Packet4 = packet_type(4)
tx4 = Stream(Packet4)
assert tx4.data.is_last() is tx4.data.header.last
assert Packet4.type().width == 28 and Packet.type().width == 16
```

## Ports, channels and storage

[`Shape[T]`](../src/spire/shape.py) is the common annotation for a descriptor
or a named `Record` class that produces values of type `T`. The same declaration
works in `Wire`, `Input`, `Output`, `Register`, `Stream`, `Flow` and memory primitives.
Use `HDLShape[T]` for descriptor objects alone.

### Scalar and composite construction

The table shows the Python type inferred for each expression. In both examples,
`T` is the descriptor in the column heading and `value = Wire(T)`.

| Operation | Expression | Scalar example (`T = UInt(8)`) | Record example (`T = Packet.type()`) |
|---|---|---|---|
| Create a wire | `Wire(T)` | `Wire` | `Packet` |
| Create an input | `Input(T)` | `Input` | `Packet` |
| Create an output | `Output(T)` | `Output` | `Packet` |
| Create a register | `Register(T)` | `Register` | `CompositeRegister[Packet]` |
| Create a stream | `Stream(T)` | `Stream[Signal]` | `Stream[Packet]` |
| Create a flow | `Flow(T)` | `Flow[Signal]` | `Flow[Packet]` |
| Read the descriptor | `value.typ` | `HDLType` | `RecordType[Packet]` |
| Read the packed width | `value.width` | `int` | `int` |
| Pack to bits | `value.to_bits()` | `Expr` | `Expr` |
| Delay a value | `pipeline(value)` | `Expr` | `Packet` |

The scalar packs into 8 bits and the record into 16 bits. `Wire`, `Input` and
`Output` each produce a `Packet` whose leaves have the requested signal kind.

At runtime, a one-cycle scalar delay returns a `Register`. The inferred type is
`Expr` because a zero-cycle delay can return the original expression.
Both `pipeline(Wire(Packet))` and
`pipeline(Register(Packet))` return a `Packet`, even with zero cycles.

For a channel, the type parameter tells you the type of `.data`. Both
`Stream(Packet)` and `Stream(Packet.type())` expose a `Packet`. For an existing
hardware value, pass `value.typ` to the constructor. Passing the live value
itself raises `TypeError`.

```python
from spire import Flipped, Register, connect
from spire.interfaces import MemPort
from spire.primitives import MemoryPrimitive

tx = Stream(Packet)
rx = Flipped(Stream(Packet))
connect(tx, rx)
trace = Flow(Packet)
assert isinstance(tx.data, Packet) and isinstance(rx.data, Packet)

held = Register(Packet, name="held", init=0)
held <<= tx.data
q = held.value
assert q.width == held.bits.width == 16
assert q.is_last() is q.header.last

port = MemPort(4, Packet)
memory = MemoryPrimitive(Packet, depth=16)
memory.io.write_data <<= port.wdata
port.rdata <<= memory.io.read_data
```

- `Stream` and `Flow` build a fresh output payload.
  `Flipped` reverses port directions and preserves the Python type.
- A scalar register participates directly in expressions. A
  [`CompositeRegister`](../src/spire/composite/register.py) stores one packed word
  in `held.bits`. Each read of `held.value` constructs a fresh structured view, so
  bind the view once when reusing it. `reset=False` omits reset and disallows `init`.
- `MemPort` accepts a bit width, a descriptor or a record class. It gives `wdata`
  and `rdata` the same structure with opposite directions. `MemoryPrimitive`,
  `RamPrimitive`, `RomPrimitive` and `FIFOPrimitive` accept descriptors as element
  types and expose packed words. The example shows the data connections only.
  In an actual design also connect the address, enables and any handshake signals.

### Migrating existing code

| Previous use | How to express it now |
|---|---|
| `BitSerializable` | Import `HDLValue` from `spire`. Direct subclasses provide a descriptor via `super().__init__(typ)` and implement `to_list()` |
| `BitSerializableLike` | Import `HDLValueLike` from `spire.hdl_traits` |
| Mixed widths or signedness in an array | Convert to one element type or use a record with distinct fields |
| Rows of different lengths | Use a record of rows for packed hardware or a Python list for elaboration |
| `Array([1, 2, 7])` | `Array([Const(n, UInt(3)) for n in (1, 2, 7)])` |
| `CompositeRegister.like(value)` | `Register(value.typ)` |
| `number.ftype` | `number.typ` |
| `Packet.type(samples=...)` | Redeclare `samples` in a subclass of `Packet` |
| Rebinding a field to change the layout | Construct a new record or array |
| Grouping existing values to assign port names | Use `IORecord` at the interface boundary |
| Testing `value.typ is None` | Read `value.typ` directly. Invalid groups fail during construction |

### Metadata on custom composites

Rebuilding a `CompositeRecord` or `Array` from its layout restores the class and
hardware fields. It skips the subclass constructor. Python attributes such as
debug labels stay local to the original instance and have no effect on type
equality. Derive properties from the hardware when possible.

```python
class Samples(CompositeRecord):
    def __init__(self, lanes):
        super().__init__(data=Wire(ArrayType(SInt(6), lanes)))

    @property
    def lanes(self):
        return len(self.data)

samples = Samples(4)
assert Register(samples.typ).value.lanes == 4
assert pipeline(samples).lanes == 4
```

When a setting such as a unit of measurement must survive reconstruction,
declare it as a field on a custom descriptor and read it through `self.typ`.

For a direct `HDLComposite` subclass, pass the descriptor to `super().__init__`
and implement `to_list_first_level()` in packing order. The descriptor's
`value_class` supplies `from_layout(layout, port)`. Use `port(child_type)` to
create each child with the requested direction. See the
[custom composite test](../testing/test_shapes.py) for an example.

### Migrating from value templates

| Previous spelling | Type-only declaration |
|---|---|
| `class Packet(TemplateRecord)` with `tag = Wire(UInt(4))` | `class Packet(Record)` with `tag = UInt(4)` |
| `Packet()` for a declared record | `Wire(Packet)` |
| `Stream(Packet())`, `Flow(packet)` | `Stream(Packet)`, `Flow(Packet)` |
| `packet.as_input()`, `packet.as_output()` | `Input(Packet)`, `Output(Packet)` |
| `CompositeRegister(FixedPoint, fmt)` | `Register(fmt)` |
| `number.typ` for a fixed-point or floating-point value's raw bits | `number.bits.typ` |
| `MemoryPrimitive(packet, depth=16)` with a live value | `MemoryPrimitive(Packet, depth=16)` |
| `Array.wire_like(value)` | `value.get_wire_clone()` |

- `CompositeRecord` groups existing fields into a value. Declare reusable layouts with `Record` or `RecordType`.
- For operations on existing values, use `pipeline(value)`, `Register(value.typ)`
  or `value.get_wire_clone()`. Each preserves the structure of that value.
- A `Record` declaration accepts descriptors and nested record classes. Keep live signals and expressions out of
  class fields. For a mixed-direction interface, use `IORecord` and `Flipped` as in
  [the interface guide](README_interfaces.md). `forward(parent, child)` re-exports a child port.
- Dynamic `IORecord(**fields)` names are available at runtime. Declare fields on a
  typed `IORecord` subclass when the IDE also needs to follow the enclosing IO path.

See the [descriptor tests](../testing/test_shapes.py) for simulation and Verilog examples,
the [typing checks](../testing/test_shape_typing.py) for inferred field and channel types,
and the [composite reference](README_composite_types.md) for operations on values.

## Value capabilities

Use `HDLValue` when a function only reads the descriptor or packs a value.
A generic parameter preserves the descriptor type for callers.

```python
from spire import HDLShape, HDLValue

def layout_of[D: HDLShape](value: HDLValue[D]) -> D:
    return value.typ

assert layout_of(Wire(UInt(3))) == UInt(3)
assert layout_of(word.amount).width_frac == 4
```

`Assignable` adds the ability to drive a value with `<<=`. A `Signal` and a
composite with assignable leaves can be driven. A constant or a computed
expression such as `a + b` can only be read.

Signal direction lives in `Signal.kind`. Use `flip()` or `view_as_flipped()`
to reverse the directions of composite ports.

## Value hierarchy

```mermaid
classDiagram
    class HDLValue {
        <<abstract>>
        +typ Layout
        +to_list() List~Expr~
        +width int
        +to_bits() Expr
    }
    class Assignable {
        <<write trait>>
        +assign(rhs)
        +__ilshift__(rhs)
    }
    class Expr {
        scalar bit-vector
        +as_expr() Expr
    }
    class Signal {
        +name +kind +_driver
    }
    class HDLComposite {
        structured value
        +flip() +connect()
    }

    HDLValue <|-- Expr
    HDLValue <|-- HDLComposite
    Assignable <|-- Signal
    Assignable <|-- HDLComposite

    Expr <|-- Const
    Expr <|-- Op1
    Expr <|-- Op2
    Expr <|-- Ternary
    Expr <|-- Concat
    Expr <|-- Slice
    Expr <|-- Resize
    Expr <|-- Signal

    Signal <|-- Wire
    Signal <|-- Register
    Signal <|-- Input
    Signal <|-- Output

    HDLComposite <|-- CompositeRecord
    HDLComposite <|-- Array
    HDLComposite <|-- CompositeRegister
    HDLComposite <|-- Numeric
    Numeric <|-- FixedPoint
    Numeric <|-- FloatingPoint
    CompositeRecord <|-- Record
    CompositeRecord <|-- IORecord
```

| Base class | Subclasses provide | Inherited API |
|---|---|---|
| `HDLValue[Layout]` | A descriptor and `to_list()` returning ordered `Expr` leaves | `typ`, `width`, `to_bits()` |
| `Assignable` | `assign(rhs)` | `__ilshift__` (`<<=`) |

## The two value families

**`Expr` (`spire/expr.py`)** — a scalar bit-vector node; `to_list()` is `[self]`. Carries the
operators (`+ & | ^ == < << …`, slicing). Computed nodes (`Const`, `Op1/Op2`, `Ternary`, `Concat`,
`Slice`, `Resize`) are values only. **`Signal`** adds `Assignable` + a `name`, a `kind`, and a
`_driver`; its subclasses are `Wire`, `Register`, `Input`, `Output`.

**`HDLComposite` (`spire/composite/base.py`)** — a structured value built from `to_list_first_level()`
(its bit-serializable children). Supports packed assignment (`<<=`, flatten-and-slice), element-wise
assignment (`@=`), and interface ops (`flip()`, `view_as_flipped()`, `connect()`). Subclasses:
`CompositeRecord` (→ `IORecord`), `Array`, `CompositeRegister`, `FixedPoint`, `FloatingPoint`.

## Type aliases — the `…Like` convention

`XLike` means "an `X`, or a Python literal coercible to one":

| Alias | Definition | Used for |
|---|---|---|
| `ExprLike` | `Union[Expr, int, bool]` | operator operands, `as_expr()` — scalar coercion |
| `HDLValueLike` | `Union[HDLValue, int, bool]` | assignment RHS (`assign` / `<<=`) — also allows composites |
| `Connectable` | `Union[HDLComposite, _FlippedView]` | `connect()` operands |

Since `Expr ⊆ HDLValue`, `HDLValueLike` is just `ExprLike` widened to also accept a
composite RHS. An `ArrayElem` is an `Expr` or `HDLComposite`. Array construction requires
typed elements. Assignments to an existing array can use integer and Boolean literals.

## Coercion — narrow at the edges, pack only at assignment

```
ExprLike            ──as_expr()──►  Expr        (literal→Const, Expr→shared; rejects composites)
HDLValue            ──to_bits()──►  Expr        (pack leaves into one Concat; leaf = identity)
Expr, HDLType       ──fit_width()─►  Expr        (resize / sign-extend / truncate)
```

`as_expr()` stays deliberately **scalar** — it rejects composites so `a + bundle` is a clear error,
not a silent packing. Composites are flattened to bits **only at the assignment boundary**:

```
signal <<= rhs            # rhs: HDLValueLike
   └─ if HDLValue: rhs = rhs.to_bits()          # composite packed to one Expr (leaf Expr unchanged)
   └─ fit_width(as_expr(rhs), signal.typ)        # then scalar coercion + width fit
```

## Rules of thumb

- Need a **layout**? Use an `HDLShape`. For a **value** of either family, use `HDLValue`.
- Need something you can **drive** (`<<=`)? It's a `Signal` or an `HDLComposite`.
- Need **bits** out of anything? `to_bits()` / `width` (from `HDLValue`).
- Building a **scalar expression** API? Take `ExprLike`. Building an **assignment** target's RHS?
  Take `HDLValueLike`.
- For reusable data, declare a `Record`. For component ports and protocols, use `IORecord`.
