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
`Signal`, such as the one `Wire(UInt(8))` creates. A composite can be driven when its leaves are assignable.

### Concrete types

Import `Wire`, `Input`, `Output` and `Register` from `spire`. The same classes
are available from `spire.construction` and `spire.expr`. You can also import
`Input` and `Output` from `spire.io_record`.

The [constructors](../src/spire/construction.py) create fresh hardware from a
descriptor. `Wire`, `Input`, `Output` and `Register` select the kind of each signal:
a scalar gives a `Signal`, and a composite keeps its own class with signals of that kind
inside. Check a direction with `signal.kind`, which is `"wire"`, `"input"`, `"output"` or
`"reg"`. `isinstance(signal, Input)` is always `False`.

| Family | Descriptor class | Example descriptor `T` | Construction | Value class |
|---|---|---|---|---|
| Boolean | `HDLType` | `Bool()` | `Wire(T)` | `Signal` |
| Unsigned integer | `HDLType` | `UInt(8)` | `Input(T)` | `Signal` |
| Signed integer | `HDLType` | `SInt(8)` | `Output(T)` | `Signal` |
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

## Reuse a layout with `.typ`

Every hardware value has a read-only `.typ` property. Pass it to `Wire` to
create a value with the same layout and its own signals. Here, `scratch`
has all the fields and methods of `Packet` and starts undriven.

```python
scratch = Wire(io.rx.typ)
assert scratch.typ is Packet.type()
assert scratch.width == 16
assert scratch.header.tag is not io.rx.header.tag
```

### Arrays and numeric formats

An [array](README_composite_types.md#array) and its descriptor both expose
`.shape` and `.ndim`. For `ArrayType(Packet, 3, 4)` these are `(3, 4)` and `2`.
The last index varies fastest, so `packets[0, 1]` follows `packets[0, 0]`
in the packed word.

For fixed-point and floating-point values, `x.typ` describes the numeric format
and `x.bits.typ` describes the packed word. For example, if
`x = Wire(FixedPointType(12, 4))`, then `x.typ.width_frac` is `4` and
`x.bits.typ` is `SInt(12)`.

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

### Define your own type

A new composite needs no change inside Spire. Its descriptor names the value class
through `value_class`, and `Wire`, `Input`, `Output`, `Register`, arrays, records and
`pipeline` then accept it. For a number format, derive the value class from `Numeric`,
which stores the packed word in `.bits`:

```python
from dataclasses import dataclass
from spire import HDLCompositeType
from spire.composite.base import Numeric

@dataclass(frozen=True)
class PositType(HDLCompositeType["Posit"]):
    width: int
    es: int

    @property
    def value_class(self):
        return Posit

class Posit(Numeric[PositType]):
    @property
    def sign(self):
        return self.bits[self.width - 1]

x = Input(PositType(8, es=1))
assert isinstance(x, Posit) and x.bits.name == "x"
assert isinstance(Wire(ArrayType(x.typ, 4))[0], Posit)
```

Add arithmetic as methods or operators of the value class. Override `to_hdl_type()`
in the descriptor if the packed word is signed.

Often an existing type is enough: bfloat16 is `FloatingPointType(8, 7)`, and a complex
number can be a `Record` with two fields. For a value with several children that is
not a record, derive from `HDLComposite` and implement `to_list_first_level()` and
`from_layout(layout, port)`, where `port(typ, name=None)` creates each child. The default
structural keys are positions. To give children field names, override `_named_children()`
and return pairs in packing order, for example `[("a", self.a), ("b", self.b)]`.
Adding an attribute that refers to a child leaves its key unchanged.

### How signals are named

The constructor uses `name=`, then the assignment target, then a generated root such as
`wire_0`. A shared counter supplies the suffix, so moving a call to another line preserves
its name if the construction order stays the same.
After allocating all children, Spire walks the tree once to name the signals.
Each record adds its field name, each array adds its index, and a number shares its
name with its packed signal.
For registers, reset configuration follows naming.

| Code | Signals |
|---|---|
| `en = Input(Bool())` | `en` |
| `rx = Input(Packet)` or `Input(Packet, name="rx")` | `rx_header_tag`, `rx_header_last`, ... |
| `[Wire(Packet)]` | `wire_0_header_tag`, `wire_0_header_last`, ... |
| `lanes = Wire(ArrayType(UInt(8), 2))` | `lanes_0`, `lanes_1` |
| `IORecord(rx=Input(Packet))` | `rx_header_tag`, `rx_header_last`, ... |
| `tx = Stream(UInt(8))` | `tx_valid`, `tx_ready`, `tx_data` |
| `rx = Flipped(Flow(Packet))` | `rx_valid`, `rx_data_header_tag`, ... |
| `port = MemPort(4, 8)` | `port_addr`, `port_wdata`, `port_wen`, `port_rdata` |
| `y = pipeline(x, 2)` | `y_d1`, `y_d2` |
| `y = pipeline(x, 2, name="stage")` | `stage_d1`, `stage_d2` |

Spire can infer the variable only when the source line starts with the assignment.
When you group ports in an `IORecord`, its field names replace inferred and generated
names. An explicit `name=` replaces the corresponding path segment and leaves
the structural key used by `connect` unchanged.

## Ports, channels and storage

[`Shape[T]`](../src/spire/shape.py) is the common annotation for a descriptor
or a named `Record` class that produces values of type `T`. The same declaration
works in `Wire`, `Input`, `Output`, `Register`, `Stream`, `Flow` and memory primitives.
Use `HDLShape[T]` for descriptor objects alone.

### Annotate the fields of an `IORecord`

`IORecord(a=Input(UInt(8)))` needs no annotations. In a named subclass you can add them, so
that editors and type checkers know each field. Brackets describe a field, parentheses
create the port:

```python
from spire import Bool, FixedPointType, IORecord, Input, Output, Record, UInt
from spire.composite.fixed_point import FixedPoint

class Sample(Record):
    tag = UInt(4)
    value = FixedPointType(16, 8)

class FilterIO(IORecord):
    enable: Input                # the same as Input[Signal]
    sample: Input[Sample]
    result: Output[FixedPoint]

    def __init__(self):
        super().__init__(enable=Input(Bool()), sample=Input(Sample), result=Output(FixedPointType(16, 8)))

ports = FilterIO()
assert isinstance(ports.sample, Sample)       # a type checker also sees a Sample
assert ports.enable.kind == "input"
```

The name in brackets is the value class from the table above. Widths belong in the call.
The direction in an annotation is not checked against the call. For parameters and
variables, use the value type itself, such as `x: Signal` or `x: Sample`.

### Scalar and composite construction

The table shows the Python type inferred for each expression. In both examples,
`T` is the descriptor in the column heading and `value = Wire(T)`.

| Operation | Expression | Scalar example (`T = UInt(8)`) | Record example (`T = Packet.type()`) |
|---|---|---|---|
| Create a wire | `Wire(T)` | `Signal` | `Packet` |
| Create an input | `Input(T)` | `Signal` | `Packet` |
| Create an output | `Output(T)` | `Signal` | `Packet` |
| Create a register | `Register(T)` | `Signal` | `Packet` |
| Store in one packed register | `CompositeRegister(T)` | not available | `CompositeRegister[Packet]` |
| Create a stream | `Stream(T)` | `Stream[Signal]` | `Stream[Packet]` |
| Create a flow | `Flow(T)` | `Flow[Signal]` | `Flow[Packet]` |
| Read the descriptor | `value.typ` | `HDLType` | `RecordType[Packet]` |
| Read the packed width | `value.width` | `int` | `int` |
| Pack to bits | `value.to_bits()` | `Expr` | `Expr` |
| Delay a value | `pipeline(value)` | `Expr` | `Packet` |

The scalar packs into 8 bits and the record into 16 bits. `Wire`, `Input`,
`Output` and `Register` each produce a `Packet` whose leaves have the requested signal kind.

At runtime, a one-cycle scalar delay returns a `Signal`. The inferred type is
`Expr` because a zero-cycle delay can return the original expression.
Both `pipeline(Wire(Packet))` and
`pipeline(CompositeRegister(Packet))` return a `Packet`, even with zero cycles.

For a channel, the type parameter tells you the type of `.data`. Both
`Stream(Packet)` and `Stream(Packet.type())` expose a `Packet`. For an existing
hardware value, pass `value.typ` to the constructor. Passing the live value
itself raises `TypeError`.

```python
from spire import CompositeRegister, Flipped, Register, connect
from spire.interfaces import MemPort
from spire.primitives import MemoryPrimitive

tx = Stream(Packet)
rx = Flipped(Stream(Packet))
connect(tx, rx)
trace = Flow(Packet)
assert isinstance(tx.data, Packet) and isinstance(rx.data, Packet)

held = Register(Packet, name="held", init=0)
held <<= tx.data
assert held.is_last() is held.header.last

word = CompositeRegister(Packet, name="word", init=0)
word <<= tx.data
q = word.value
assert q.width == word.bits.width == 16

port = MemPort(4, Packet)
memory = MemoryPrimitive(Packet, depth=16)
memory.io.write_data <<= port.wdata
port.rdata <<= memory.io.read_data
```

- `Stream` and `Flow` build a fresh output payload.
  `Flipped` reverses port directions and preserves the Python type.
- `Register(Packet)` is a `Packet` with one register per field, so you read it directly. A
  [`CompositeRegister`](../src/spire/composite/register.py) stores one packed word
  in `word.bits`. Each read of `word.value` constructs a fresh structured view, so
  bind the view once when reusing it. In both, `init` is one packed constant, and
  `reset=False` omits reset and disallows `init`.
- `MemPort` accepts a bit width, a descriptor or a record class. It gives `wdata`
  and `rdata` the same structure with opposite directions. `MemoryPrimitive`,
  `RamPrimitive`, `RomPrimitive` and `FIFOPrimitive` accept descriptors as element
  types and expose packed words. The example shows the data connections only.
  In an actual design also connect the address, enables and any handshake signals.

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
assert layout_of(io.rx) is Packet.type()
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
`_driver`. `Wire(...)`, `Input(...)`, `Output(...)` and `Register(...)` create signals of that kind.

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
