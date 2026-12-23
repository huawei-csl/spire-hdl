# Interfaces

Reusable IO bundles for Component ports — handshakes, dataflow, and addressed memory ports —
living in [`spire/interfaces`](../src/spire/interfaces). An interface is just an
[`IORecord`](README_composite_types.md) subclass, so it composes, flips, connects, and simulates
like any other composite.

```python
from spire.interfaces import Flow, Stream, MemPort
```

## Philosophy in one minute

Declare an interface **once**, in its natural *source* / *master* polarity (the producer drives
the data). From that single definition you get the rest:

- **`Flipped(Interface(...))`** — the sink/slave side, with every leaf direction mirrored. One word
  flips a whole bundle.
- **`connect(a, b)`** — peer wiring: the `output` side drives the `input` side per leaf, in either
  argument order (so a backward `ready` wires itself).
- **`forward(parent, child)`** exposes a child port through its parent. Pass the parent first.
- **`iface.view_as_flipped()`** views a port from inside its component without changing its
  declared direction. Use two views to wire two ports on the same component.
- **behaviour as methods** — because an interface *is* a class, helpers like `Stream.fire()` live on
  it.

## Interface names

`Stream`, `Flow` and `MemPort` use the explicit `name=` or the Python assignment target as
their prefix. This works through `Flipped` too. If neither is available, Spire generates a
prefix such as `stream_42_0`.

| Construction | Port names |
|---|---|
| `tx = Stream(UInt(8))` | `tx_valid`, `tx_ready`, `tx_data` |
| `rx = Flipped(Flow(UInt(8)))` | `rx_valid`, `rx_data` |
| `bus = MemPort(4, 8, name="ram")` | `ram_addr`, `ram_wdata`, `ram_wen`, `ram_rdata` |

An enclosing `IORecord` replaces an inferred or generated prefix with the field name.
For example, `self.io = IORecord(out=tx, port=bus)` gives `out_valid` and `ram_addr`.
The explicit `ram` survives grouping, and `self.io` adds no prefix.

## The built-in interfaces

| Interface | Canonical (source/master) leaves | Notes |
|---|---|---|
| `Flow(payload)` | `valid`↑ `data`↑ | valid-only, no backpressure; `fire()` = `valid` |
| `Stream(payload)` | `valid`↑ `ready`↓ `data`↑ | ready/valid handshake; `fire()` = `valid & ready` |
| `MemPort(addr_w, data_w)` | `addr`↑ `wdata`↑ `wen`↑ `rdata`↓ | addressed access; `is_write()` = `wen` |

(↑ = driven by the source/master, ↓ = driven by the sink/slave. `Flipped(...)` swaps them.)

## Stream: declare, drive, transform

```python
from spire import Component, IORecord, Input, Output, UInt, Bool, Flipped, connect
from spire.interfaces import Stream

# A source — this module drives the stream.
class Producer(Component):
    def __init__(self, w=8):
        self.io = IORecord(out=Stream(UInt(w)))
        self.elaborate()
    def elaborate(self):
        self.io.out.valid <<= 1
        self.io.out.data  <<= 0xA5

# A transform stage — SINK on `inp` (declared Flipped), SOURCE on `out`.
class AddOne(Component):
    def __init__(self, w=8):
        self.io = IORecord(inp=Flipped(Stream(UInt(w))),   # one word mirrors every direction
                           out=Stream(UInt(w)))
        self.elaborate()
    def elaborate(self):
        i, o = self.io.inp, self.io.out      # Flipped lined the directions up: read inp.*, drive out.*
        o.data  <<= i.data + 1
        o.valid <<= i.valid
        i.ready <<= o.ready                   # backpressure passes straight through
```

## Structured payloads

For a plain composite port, use `Input(Packet)` or `Output(Packet)`.
For a handshake, pass the same record class to `Stream` or `Flow`. Each channel gets its own
signals and one handshake for the entire payload, including all array elements.

```python
from spire import ArrayType, Bool, Flipped, IORecord, Input, Output, Record, SInt, UInt, connect
from spire.interfaces import Flow, Stream

class Header(Record):
    tag = UInt(4)
    last = Bool()

class Packet(Record):
    header = Header
    samples = ArrayType(SInt(8), 2)

# Plain ports retain the record's fields and have no handshake.
ports = IORecord(request=Input(Packet), response=Output(Packet))
ports.response <<= ports.request

# A stream wraps the same shape in a ready/valid handshake.
tx = Stream(Packet)
rx = Flipped(Stream(Packet))
connect(tx, rx)

tx.valid <<= 1
tx.data.header.tag <<= 3
tx.data.header.last <<= 1
tx.data.samples[0] <<= -5
tx.data.samples[1] <<= 7
rx.ready <<= 1

# A separate valid-only port can reuse the same shape.
io = IORecord(trace=Flow(Packet))
io.trace.valid <<= rx.fire()
io.trace.data <<= rx.data
```

Each operation builds fresh signals. `tx.data` and `rx.data` are independent `Packet`
values with the same methods and element types. A top-level array works too, for example
`Stream(ArrayType(UInt(8), 4))`.

`Stream(Packet)` and `Stream(Packet.type())` both give `.data` the type `Packet`.
Use the class directly when you know it. Generic code can pass `value.typ` to
build a stream from an existing value's descriptor.

Use the same [type declaration](README_type_system.md#ports-channels-and-storage) for
ports and channels. `Stream(ArrayType(Packet, 4))` keeps the methods on each packet.
Channels reject live values, including undriven wires. For an interface that already
declares directions, instantiate it directly and use `Flipped` for its peer.

In the example above, the emitted names include `trace_data_header_tag` and
`trace_data_samples_0`. Explicit leaf names replace the last path segment as usual.

## Peer connect — wire a source to a sink in one line

```python
producer, stage = Producer(), AddOne()
connect(stage.io.inp, producer.io.out)        # valid/data forward + ready backward, automatically
```

## Feedthrough — passthrough with no manual field wiring

When both ports are this module's own IO, view both as flipped (the "inside" orientation):

```python
from spire.interfaces import Stream

class Passthrough(Component):
    def __init__(self, w=8):
        self.io = IORecord(inp=Flipped(Stream(UInt(w))), out=Stream(UInt(w)))
        self.elaborate()
    def elaborate(self):
        connect(self.io.inp.view_as_flipped(), self.io.out.view_as_flipped())
```

`view_as_flipped()` does **not** mutate the declared port directions — the emitted module keeps
`inp_*` as inputs and `out_*` as outputs; only the connect-time orientation is flipped.

## Forward a child port through its parent

Declare the parent and child ports with the same directions. Here both are stream sources.
`forward` carries data and valid from the stage to the parent and ready back to the stage.
It also works for two sinks, where data flows from the parent to the child.

```python
from spire import Simulator, forward

class Top(Component):
    def __init__(self):
        self.io = IORecord(y=Stream(UInt(8)), fired=Output(Bool()))
        self.elaborate()
    def elaborate(self):
        producer, stage = Producer(), AddOne()
        connect(stage.io.inp, producer.io.out)        # connect the two components' interfaces
        forward(self.io.y, stage.io.out)
        self.io.fired      <<= stage.io.out.fire()     # behaviour on the interface: valid & ready

sim = Simulator(Top())
sim.set("y_ready", 1).eval()
out = sim.peek_outputs()
assert out["y_data"] == 0xA6 and out["y_valid"] == 1 and out["fired"] == 1
```

`forward(parent, child)` calls `connect(parent.view_as_flipped(), child)`. It inherits the
same wiring checks and leaves both ports' declared directions unchanged.

## MemPort: an interface carrying an address

The master drives `addr` and the slave drives `rdata`. Pass a bit width for an unsigned
word or a descriptor or record class for structured data. For example, `MemPort(4, Packet)` has a
four-bit address, a `Packet` output for `wdata` and a `Packet` input for `rdata`.

```python
from spire.interfaces import MemPort

class MemSlave(Component):                       # a tiny combinational "memory": rdata = addr + 1
    def __init__(self, aw=4, dw=8):
        self.io = IORecord(port=Flipped(MemPort(aw, dw)))
        self.elaborate()
    def elaborate(self):
        self.io.port.rdata <<= self.io.port.addr + 1   # receives addr, drives rdata

class MemTop(Component):                          # the master
    def __init__(self, aw=4, dw=8):
        self.io = IORecord(addr=Input(UInt(aw)), rdata=Output(UInt(dw)))
        self.elaborate()
    def elaborate(self):
        slave = MemSlave()
        slave.io.port.addr  <<= self.io.addr
        slave.io.port.wdata <<= 0
        slave.io.port.wen   <<= 0
        self.io.rdata <<= slave.io.port.rdata

sim = Simulator(MemTop()); sim.set("addr", 5).eval()
assert sim.peek_outputs()["rdata"] == 6           # addr + 1
```

## Defining your own

Subclass `IORecord`, declare leaves in source polarity, and add behaviour as methods:

```python
class AddrStream(IORecord):
    """A Stream whose payload is an address + data word."""
    def __init__(self, addr_w, data_w):
        super().__init__(valid=Output(Bool()), ready=Input(Bool()),
                         addr=Output(UInt(addr_w)), data=Output(UInt(data_w)))
    def fire(self):
        return self.valid & self.ready
```

`Flipped`, `connect`, `forward`, and `view_as_flipped` also work on this custom interface.

## See also

- [Structured payload tests](../testing/test_interface_payloads.py)
- Interface examples: [`testing/test_interfaces.py`](../testing/test_interfaces.py)
- The trait/type hierarchy these build on: [`README_type_system.md`](README_type_system.md)
- The composite primitives (records, arrays, fixed/float): [`README_composite_types.md`](README_composite_types.md)
