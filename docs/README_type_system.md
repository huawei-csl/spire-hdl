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

## Descriptor hierarchy

```mermaid
classDiagram
    HDLShape <|-- HDLType
    HDLShape <|-- HDLCompositeType
    HDLCompositeType <|-- RecordType
    HDLCompositeType <|-- ArrayType
    HDLCompositeType <|-- FixedPointType
    HDLCompositeType <|-- FloatingPointType
```

[`shape.py`](../src/spire/shape.py) defines the shared bases and scalar types. Each
composite descriptor lives with its value class in [array.py](../src/spire/composite/array.py),
[record.py](../src/spire/composite/record.py), [fixed_point.py](../src/spire/composite/fixed_point.py)
or [floating_point.py](../src/spire/composite/floating_point.py).

All descriptors expose a packed `width`. Composite descriptors also describe their
storage word through `to_hdl_type()`. Built-in descriptors are immutable, so values
can share the same layout and still have independent signals and drivers.

## Where a value keeps its type

Read `value.typ` to get the descriptor. A named record shares its class layout.
An anonymous record or array keeps the descriptor passed to its constructor.
For a numeric value or composite register, `value.bits.typ` describes the packed
word. Fixed-point and floating-point values also expose `ftype` as an alias for `typ`.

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

`Wire(rx.typ)` creates a generic record with the same fields. Use `Wire(Packet)`
or `rx.get_wire_clone()` to keep the Python methods. Packing, naming and cloning
follow the declared field order. Attaching a helper signal later leaves that
order and the width unchanged.

For a manually assembled `Array([...])` or `CompositeRecord(...)`, `typ` is a
snapshot inferred from the current children. A heterogeneous array or a group
containing one returns `None` because it has no single matching descriptor.
You can still pack, clone or pipeline the group.

## How constructors choose a value

The [construction module](../src/spire/construction.py) maps each declaration to a
value. `Wire`, `Input` and `Output` remain signal classes. For structured arguments,
they build the appropriate value with fresh leaves of the requested kind.

| Argument | Example | Result |
|---|---|---|
| Scalar descriptor | `Input(UInt(8))` | An `Input` signal |
| Named record class | `Input(Packet)` | A `Packet` with its methods and a nested `Header` |
| Record descriptor | `Input(Packet.type())` | A generic `CompositeRecord` with the same layout |
| Inline layout | `Output(RecordType(addr=UInt(8), last=Bool()))` | A generic `CompositeRecord` |
| Array descriptor | `Wire(ArrayType(Packet, 3, 4))` | A 3×4 `Array` of independent `Packet` values |
| Fixed-point format | `Wire(FixedPointType(16, 8))` | A `FixedPoint` |
| Floating-point format | `Wire(FloatingPointType(5, 10))` | A `FloatingPoint` |

Pass the class when you need methods. Use `Wire(Packet)` for internal signals.
The same choice applies to nested fields. Declaring `header = Header` preserves
the class. Declaring `header = Header.type()` keeps only the field layout.

An [array](README_composite_types.md#array) and its descriptor both expose
`.shape` and `.ndim`. For `ArrayType(Packet, 3, 4)` these are `(3, 4)` and `2`.
The last index varies fastest, so `packets[0, 1]` follows `packets[0, 0]`
in the packed word.

For example, [FloatingPoint](../src/spire/composite/floating_point.py) uses
`FloatingPointType` to interpret its bits. The descriptor knows only the format.
The type hint `HDLCompositeType["FloatingPoint"]` tells editors what
`Wire(fp16)` returns. Computing the format's width allocates no hardware.

### Parameterized layouts

Use `Packet.type(...)` to replace a field descriptor while keeping its position.
Use `RecordType` directly for an inline layout or one that depends on arguments.

```python
from spire import RecordType
from spire.composite.record import CompositeRecord

wide = Packet.type(samples=ArrayType(SInt(6), 4))
assert wide.width == 28 and Packet.type().width == 16
assert type(Wire(wide)) is CompositeRecord

class BurstType(RecordType):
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
assert Packet4.type().width == 28
```

## Ports, channels and storage

[`Shape[T]`](../src/spire/shape.py) is the common annotation for a descriptor
or a named `Record` class that produces values of type `T`. The same declaration
works in `Wire`, `Input`, `Output`, `Register`, `Stream`, `Flow` and memory primitives.
Use `HDLShape[T]` for descriptor objects alone.

| Channel argument | Example | Inferred type of `.data` |
|---|---|---|
| Scalar descriptor | `UInt(8)` | `Signal` |
| Record class | `Packet` | `Packet` |
| Structural layout | `Packet.type()` | `CompositeRecord` |
| Array descriptor | `ArrayType(UInt(8), 2)` | `Array` |

Passing a live value raises `TypeError`. The constructors allocate fresh
signals directly from the declaration. A named class must derive from `Record`.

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
- A scalar descriptor creates a `Register`. A composite descriptor creates one packed
  [`CompositeRegister`](../src/spire/composite/register.py). `held.bits` is the
  storage signal. Each read of `held.value` constructs a fresh structured view, so
  bind the view once when reusing it. `reset=False` omits reset and disallows `init`.
- `MemPort` accepts a bit width, a descriptor or a record class. It gives `wdata`
  and `rdata` the same structure with opposite directions. `MemoryPrimitive`,
  `RamPrimitive`, `RomPrimitive` and `FIFOPrimitive` accept descriptors as element
  types and expose packed words. The example shows the data connections only.
  In an actual design also connect the address, enables and any handshake signals.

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
- For operations on existing values, use `pipeline(value)`, `CompositeRegister.like(value)`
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

Spire splits "what an HDL value can do" into **two orthogonal capability traits**, so the type
of a value tells you exactly how it may be used:

- **`BitSerializable`** — the *read* side. "I can be flattened to an ordered list of bit leaves."
  Everything that carries bits is `BitSerializable`.
- **`Assignable`** — the *write* side. "I can be the target of `<<=` (driven)." An l-value.
  A `Const` or `a + b` is a value but **not** assignable; a `Signal` is.

Orthogonal to *capability* is *shape*. A value is either:

- **scalar** — a single bit-vector node: `Expr` (and its named l-value `Signal`), or
- **structured** — a tree of named fields/elements: `HDLComposite` (records, arrays, …).

Both shapes are `BitSerializable`, so anything can be viewed as a flat bit-vector via `to_bits()`.
Only `Signal` and `HDLComposite` are `Assignable`.

Each scalar expression carries an `HDLType` in `expr.typ`. Its fields describe the width, signedness and Boolean interpretation.

Direction (`input`/`output`/`wire`/`reg`) is **not** a type — it lives in `Signal.kind`, and
composites reverse it with `flip()` / `view_as_flipped()`. This keeps the type lattice small.

## Value hierarchy

```mermaid
classDiagram
    class BitSerializable {
        <<read trait>>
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

    BitSerializable <|-- Expr
    BitSerializable <|-- HDLComposite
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
    HDLComposite <|-- FixedPoint
    HDLComposite <|-- FloatingPoint
    CompositeRecord <|-- Record
    CompositeRecord <|-- IORecord
```

(`Signal` and `HDLComposite` inherit from **both** a read trait and the write trait — they are the
only assignable things.)

## The traits (`spire/hdl_traits.py`)

| Trait | Side | Subclasses supply | Derived for free |
|---|---|---|---|
| `BitSerializable` | read | `to_list()` → ordered `Expr` leaves | `width`, `to_bits()` |
| `Assignable` | write | `assign(rhs)` | `__ilshift__` (`<<=`) |

`to_bits()` packs the ordered leaves from `to_list()`. Declared values read
`width` directly from the descriptor. Dynamic groups sum their children's widths.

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
| `BitSerializableLike` | `Union[BitSerializable, int, bool]` | assignment RHS (`assign` / `<<=`) — also allows composites |
| `Connectable` | `Union[HDLComposite, _FlippedView]` | `connect()` operands |

Since `Expr ⊆ BitSerializable`, `BitSerializableLike` is just `ExprLike` widened to also accept a
composite RHS. An `ArrayElem` is an `Expr` or `HDLComposite`. An `InputElem` also
accepts integer and Boolean literals.

## Coercion — narrow at the edges, pack only at assignment

```
ExprLike            ──as_expr()──►  Expr        (literal→Const, Expr→shared; rejects composites)
BitSerializable     ──to_bits()──►  Expr        (pack leaves into one Concat; leaf = identity)
Expr, HDLType       ──fit_width()─►  Expr        (resize / sign-extend / truncate)
```

`as_expr()` stays deliberately **scalar** — it rejects composites so `a + bundle` is a clear error,
not a silent packing. Composites are flattened to bits **only at the assignment boundary**:

```
signal <<= rhs            # rhs: BitSerializableLike
   └─ if BitSerializable: rhs = rhs.to_bits()   # composite packed to one Expr (leaf Expr unchanged)
   └─ fit_width(as_expr(rhs), signal.typ)        # then scalar coercion + width fit
```

## Rules of thumb

- Need a **layout**? Use an `HDLShape`. For a scalar or structured **value**, use `Expr` or `HDLComposite`.
- Need something you can **drive** (`<<=`)? It's a `Signal` or an `HDLComposite`.
- Need **bits** out of anything? `to_bits()` / `width` (from `BitSerializable`).
- Building a **scalar expression** API? Take `ExprLike`. Building an **assignment** target's RHS?
  Take `BitSerializableLike`.
- For reusable data, declare a `Record`. For component ports and protocols, use `IORecord`.
