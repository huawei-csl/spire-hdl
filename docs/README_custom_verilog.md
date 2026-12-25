# Custom Verilog Components

Spire's `CustomVerilogComponent` can opt to emit a hand-written Verilog block instead of
the auto-generated logic derived from its `elaborate()`. Two flavours are
supported:

- **Custom-with-sim**: the Component has both an `elaborate()` (Python sim
  model) and a `custom_verilog()` (hand-tuned Verilog). Simulation runs the
  Python; synthesis sees the user-supplied Verilog. Useful for hand-tuned
  RTL, external tool output, or anything where you want a different
  Verilog shape than Spire would generate.
- **Blackbox**: the Component has only `custom_verilog()` — `elaborate()`
  is empty. There's no Python sim model, so the simulator stubs the
  outputs to 0. Useful for vendor IP, opaque macros (PLLs, SerDes, RAM
  macros), or any block where a Python model isn't practical.

Spire stores the Verilog body and the optional model in one module definition.
The top and each reachable custom module appear once in the emitted file.

## Quick start — Component with both sim model and custom Verilog

Define a Component that adds two 8-bit numbers. The `elaborate()` provides
a Python reference model (used by `Simulator`); `custom_verilog()` returns
a hand-written Verilog block (used by `to_verilog`).

```python
from spire import CustomVerilogComponent, IORecord, Input, Output, UInt
from spire.expr import Wire


class CustomAdder(CustomVerilogComponent):
    def __init__(self):
        self.io = IORecord(
            a=Input(UInt(8)),
            b=Input(UInt(8)),
            sum=Output(UInt(9)),
        )
        self.elaborate()

    def elaborate(self):
        # Python sim model — used by Simulator(comp). Free to use any spire
        # primitives (Registers, Wires, Memory, etc.).
        tmp = Wire(UInt(9))
        tmp <<= self.io.a + self.io.b
        self.io.sum <<= tmp

    def custom_verilog(self) -> str:
        # Use the formal port names local to this module.
        return (
            f"  // hand-tuned adder\n"
            f"  assign {self.io.sum.name} = {self.io.a.name} + {self.io.b.name};"
        )
```

Compile and simulate:

```python
from spire import Simulator

comp = CustomAdder()

# Verilog uses the hand-written block.
print(comp.to_verilog(name="CustomAdder"))

# Simulation: uses elaborate's Python model — same instance, no IR to manage.
sim = Simulator(comp)
sim.set("a", 5).set("b", 7).eval()
assert sim.get("sum") == 12
```

Emitted Verilog (abbreviated):

```verilog
module CustomAdder (a, b, sum);
  input  [7:0] a, b;
  output [8:0] sum;
  // hand-tuned adder
  assign sum = a + b;
endmodule
```

The `tmp` wire belongs to the Python model. The emitted module contains only the custom body.

## Quick start — blackbox (only Verilog, no Python model)

For vendor IP or opaque macros, leave `elaborate()` empty:

```python
from spire import Component, CustomVerilogComponent, IORecord, Input, Output, Bool, UInt

class VendorRAM(CustomVerilogComponent):
    requires_clock = True

    def __init__(self):
        self.io = IORecord(
            addr     = Input(UInt(10)),
            data_in  = Input(UInt(32)),
            we       = Input(Bool()),
            data_out = Output(UInt(32)),
        )
        self.elaborate()

    def elaborate(self):
        # Deliberately empty — this is a blackbox.
        pass

    def custom_verilog(self) -> str:
        return """
  // -- vendor 1024×32 single-port RAM macro --
  reg [31:0] mem [0:1023];
  always @(posedge clk) if (we) mem[addr] <= data_in;
  assign data_out = mem[addr];
"""
```

Compile and use:

```python
ram = VendorRAM()
print(ram.to_verilog(name="VendorRAM"))   # contains the hand-written RAM macro

# Simulation: the blackbox has no Python model — outputs read as 0.
sim = Simulator(ram)
sim.set("addr", 5).set("data_in", 0xDEADBEEF).set("we", 1).step()
assert sim.get("data_out") == 0   # stub
```

## Embedding inside a larger Component

A custom-Verilog or blackbox Component slots into a parent Component the same
way as any other sub-Component: instantiate it and wire its IO. Embedding is
handled automatically:

```python
from spire import Component, IORecord, Input, Output, UInt

class TopWithVendorRAM(Component):
    def __init__(self):
        self.io = IORecord(
            x      = Input(UInt(10)),
            y      = Input(UInt(32)),
            result = Output(UInt(32)),
        )
        self.elaborate()

    def elaborate(self):
        ram = VendorRAM()
        ram.io.addr     <<= self.io.x
        ram.io.data_in  <<= self.io.y
        ram.io.we       <<= 1
        self.io.result  <<= ram.io.data_out
        # Spire connects the shared framework clock automatically.
```

`TopWithVendorRAM().to_verilog()` emits a top module and one `VendorRAM` definition.
A second RAM with the same configuration gets separate pins and storage.
Even `inline=True` preserves custom module boundaries.

## Model and interface requirements

- Return the body from `custom_verilog()`. Spire generates the module declaration, ports and
  `endmodule`. Port names are local to this definition. Other instances can use the same names.
- Spire infers the clock from a clocked model. Set `requires_clock = True` if the RTL also needs
  a clock without such a model. Set `requires_reset = True` whenever the custom body uses `rst`.
  A required reset also requests a clock. A resettable register in the model implies both ports.
- Model every output or leave all outputs undriven. A constant-zero driver counts as a model.
  Partial models raise an error. Verify the model against the custom RTL in your own tests.
- Simulation expands the Python model once per occurrence. Only simulation substitutes zeros
  for a blackbox. Timing analysis reports `None` for depths that depend on a blackbox.
  MLIR and AIGER need a model. The [Lean backend](README_lean_export.md) rejects custom RTL, including modeled blocks.
- Model-only children do not appear in the custom module's emitted RTL.

## Real-world examples: the primitives library

The `src/spire/primitives/` package contains production-style uses of
the custom-with-sim pattern — both with non-trivial `elaborate()` reference
models and Yosys-friendly `custom_verilog()` outputs:

- [`MemoryPrimitive`](../src/spire/primitives/primitive_memory.py) —
  array-of-registers RAM with optional registered read, reset arm, and
  init values. Supports composite element types via user-side
  `to_bits`/`from_bits` at the port boundary. Emits the standard Yosys-
  inferable `reg [W-1:0] mem[0:D-1];` idiom in `custom_verilog()`.
- [`FIFOPrimitive`](../src/spire/primitives/primitive_fifo.py) — standard
  synchronous FIFO (push/pop/full/empty/count, registered head). Inlines
  its storage and pointer/count logic in a single `custom_verilog()`
  block.

## See also

- Tests covering both flavours:
  [`testing/test_component_custom_verilog.py`](../testing/test_component_custom_verilog.py)
  (non-blackbox cases including embedded use, multiple instances, and
  sequential logic) and
  [`testing/test_blackbox_component.py`](../testing/test_blackbox_component.py)
  (top-level, embedded, multi-instance blackboxes; the walker-reachability
  fix is exercised in `test_embedded_blackbox_parent_helper_is_reachable`).
- Primitives tests:
  [`testing/memory/test_primitive_memory.py`](../testing/memory/test_primitive_memory.py)
  (10 cases including an `CompositeRecord` element-type round-trip) and
  [`testing/memory/test_primitive_fifo.py`](../testing/memory/test_primitive_fifo.py)
  (8 cases including underflow/overflow safety and composite element types).
