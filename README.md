<div align="center">
  <img src="imgs/spire-hdl.png" alt="Spire HDL" width="250">
</div>

<br>

<p align="center">
  <a href="https://github.com/huawei-csl/spire-hdl/actions/workflows/ci.yml"><img src="https://github.com/huawei-csl/spire-hdl/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/spire-hdl/"><img src="https://img.shields.io/pypi/v/spire-hdl.svg" alt="PyPI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD--3--Clause--Clear-blue.svg" alt="License: BSD-3-Clause-Clear"></a>
</p>

**Spire** is a Python HDL with built-in synthesis optimization and a cycle-accurate simulator. It compiles hardware descriptions to synthesizable Verilog and AIG netlists.

- Logic optimization with ABC and mockturtle
- Automatic selection of arithmetic circuits for area, delay, or area–delay product
- Cycle-by-cycle inspection of signals and expressions in Python
- Content-addressed caching of `@abc_optimized` results

## Synthesis and optimization 💡

Spire supports **source-level optimization intent**: the designer marks *what* to optimize (e.g. a module, FSM, or arithmetic block) directly in the HDL source, and the compiler realizes it through synthesis-aware passes.

Because these passes run as part of the compile, the emitted Verilog is already small and fast before external tools see it. Each feature's guide below includes measured results against a plain Yosys flow on the same RTL.

### Arithmetic auto-replacement: `@arithmetic_optimized`

Drops in topology-tuned adders, multipliers, and MAC fusions against an `area` / `delay` / `adp` objective. MAC patterns (`a*b + c`) are fused into single column-reduction units, eliminating a full adder stage. See [`README_arithmetic_optimization.md`](docs/README_arithmetic_optimization.md).

### ABC decorator: `@abc_optimized`

One decorator stacks modern AIG synthesis (`resyn2`, `&deepsyn`) onto any `Component` or function, with a content-addressed cache for instant re-runs. When combined with `@arithmetic_optimized`, ABC optimizes the logic produced by the arithmetic rewriter. See [`README_optimization_decorators.md`](docs/README_optimization_decorators.md).

### FSM + encoding search: `optimized_fsm` / `optimized_encoding`

`optimized_fsm` uses Hopcroft’s algorithm to merge equivalent states. `optimized_encoding` searches for a bit assignment. Nesting the two context managers can further reduce the cell count without hand-tuned encoding tables. See [`README_fsm_optimization.md`](docs/README_fsm_optimization.md).

### Selection & reduction topologies: `selection_topology` / `spire.reduce`

Chained conditionals and reduction loops both lower to linear, O(N)-deep mux cascades. `selection_topology` re-emits `switch_`/`if_` blocks and hand-built mux chains in log-depth form (`onehot`, `bittree`, priority-preserving `tournament`, or `auto`), with the one-hot modes validated against provably-disjoint case labels. `spire.reduce` builds balanced trees for `max_` / `min_` / `argmax_` / `sum_` / `reduce_tree`, plus `prefix_scan` for running results. Rewrites are eager, so Verilog, AIG export, and the simulator all see the same structure. Details: [`README_control_structures.md`](docs/README_control_structures.md) and [`README_reductions.md`](docs/README_reductions.md).

### Fine-grained architecture selection: `arithmetic_generator`

Beyond the automatic passes above, the unified arithmetic generator allows explicit selection of the microarchitecture of an adder, multiplier, MAC, or matmul (partial-product generation, compression-tree topology, and final-stage adder). It can then emit Verilog/AIG, simulate the design, and collect Yosys metrics for direct comparison. See [`README_arithmetic_generator.md`](docs/README_arithmetic_generator.md).

### Design DB (verified subcircuit library): `@from_design_db`

Design DB is a content-addressed library of subcircuit implementations. Decorating a function
with `@from_design_db` registers its reference implementation as a *slot*. Alternative
implementations are verified against the reference using either formal equivalence checking
(CEC) or simulation before admission to the database. During compilation, Spire selects the
best available implementation for the specified objective (`area` / `delay` / `adp`).
See [`README_design_db.md`](docs/README_design_db.md).

## Architecture

In its simplest form, Spire only needs these core files. This is intentional — the HDL is kept to a minimal, self-contained core, and higher-level features are layered on top:

- **[`spire/shape.py`](src/spire/shape.py)** defines scalar types such as `Bool`, `UInt` and `SInt` and resolves named records to their layouts.
- **[`spire/expr.py`](src/spire/expr.py)** defines scalar signals, expression nodes and operator type rules. **[`spire/sharing.py`](src/spire/sharing.py)** manages shared wires during construction.
- **[`spire/backends/verilog.py`](src/spire/backends/verilog.py)** emits one Verilog module per reachable RTL definition. Pass `inline=True` to inline native Spire instances.
- **[`spire/construction.py`](src/spire/construction.py)** builds scalar and composite hardware with `Wire`, `Input`, `Output` and `Register`.
- **[`spire/component.py`](src/spire/component.py)** – the `Component` base class: author reusable designs, declare IO with `IORecord`/`Input`/`Output`, emit Verilog/AIG, analyze, and import/embed sub-designs. It lowers to Spire IR, defined in **[`spire/ir.py`](src/spire/ir.py)** (`SpireIR`).
- **[`spire/simulator.py`](src/spire/simulator.py)** – a lightweight simulator that can drive inputs, tick clocks, inspect outputs or internal expressions, and capture probes for debugging—all without leaving Python.

### Further reading

Deeper guides for specific features:

- **[Type system](docs/README_type_system.md)** — define a record once, construct wires, ports and registers, and follow the descriptor and value hierarchies.
- **[Hints & common mistakes](docs/hints.md)** — core API in a page, width-inference pitfalls, synthesis-quality tips
- **[Composite data types](docs/README_composite_types.md)** — structured bit-packable values (`Array`, `CompositeRecord`, `FixedPoint`, `FloatingPoint`, `CompositeRegister`) with `to_bits` / `<<=` / `@=`
- **[Interfaces](docs/README_interfaces.md)** — reusable IO bundles (`Stream`, `Flow`, `MemPort`) with `Flipped`, `connect`, `forward` and `view_as_flipped`
- **[State machines](docs/README_state_machines.md)** — declaration with the `State` / `Encoding` API and `switch_` / `case_` bodies
- **[Control structures](docs/README_control_structures.md)** — `if_` / `elif_` / `else_` and `switch_` / `case_` / `default` context managers
- **[Reductions](docs/README_reductions.md)** — balanced log-depth trees: `max_` / `argmax_` / `sum_` / `reduce_tree`
- **[Memories](docs/README_memories.md)** — RAM / ROM / FIFO primitives, port wiring with `<<=`, simulation, and reading state
- **[Arithmetic optimization](docs/README_arithmetic_optimization.md)** — automatic replacement with optimized versions (adders, multipliers, MAC, etc)
- **[Optimization decorators](docs/README_optimization_decorators.md)** — `@abc_optimized` circuit optimization
- **[FSM optimization](docs/README_fsm_optimization.md)** — `optimized_fsm` and `optimized_encoding` (state minimisation + encoding search)
- **[Arithmetic generators](docs/README_arithmetic_generator.md)** — evaluation scripts and extra tooling notes
- **[Design DB](docs/README_design_db.md)** — verification-gated library of subcircuit implementations with deterministic selection and splice (`@from_design_db`); component-level slots via `VerifiedComponent` (`model()` as the spec, `elaborate()` gated) and `build_context`
- **[Structured IR](docs/README_structured_ir.md)** — arrays, slices and schedules that retain their structure alongside the unrolled hardware
- **[Lean export](docs/README_lean_export.md)** — emit an executable model with `SpireIR.to_lean()` or write a standalone Lake project
- **[Model simulation benchmark](docs/README_model_bench.md)** — implementation graph vs `model()` under `build_context(variant="model")` on the matmul cores: per-vector and whole-run speedups
- **[Tiled matmul accelerator](docs/README_output_stationary_matmul.md)** — parametrizable signed output-stationary matmul over a `T×T×T` core, with input/output RAMs and a `mode` + RAM-access interface
- **[Custom Verilog](docs/README_custom_verilog.md)** — emit a raw Verilog block from a `CustomVerilogComponent`, with or without a Python sim model (blackbox)
- **[AIG / AAG export & import](docs/README_aig_export.md)** — lower a `Component` to an AIGER netlist and read AIG/AAG back in as a `Component`
- **[MLIR export](docs/README_mlir_export.md)** — translate a design to CIRCT's `hw` / `comb` / `seq` dialects with `SpireIR.to_mlir()`
- **[Simulation & debugging](docs/README_simulation_debugging.md)** — driving the Python `Simulator`, live inspection (peek/watch, register and memory state), VCD waveforms from a Python run, side-by-side cross-checks against the emitted Verilog
- **[Verilog testbench](docs/README_verilog_testbench.md)** — turn a `Simulator` run into a self-checking, synthesizable Verilog testbench, and run it under Verilator/Icarus
- **[Examples](testing/examples/README.md)** — example designs exercising Spire features

## Installation

Install the latest release from PyPI:

```bash
pip install spire-hdl
```

For development, install from source in editable mode:

```bash
git clone https://github.com/huawei-csl/spire-hdl.git
cd spire-hdl
pip install -e .
```

The library relies on the packages listed in `requirements.txt`.

## Quick start

### 1. Describe a component

The `Component` class is the basic building block of a Spire design. Declare its IO once with `IORecord`
(field names become signal names; `Input`/`Output` set direction), put the logic in
`elaborate()`, and emit Verilog directly — without ever touching the IR:

```python
from spire import Component, IORecord, Input, Output, Bool, UInt
from spire.expr import mux, cat

class LogicDemo(Component):
    def __init__(self):
        self.io = IORecord(
            a=Input(UInt(8)),
            b=Input(UInt(8)),
            sel=Input(Bool()),
            sum=Output(UInt(9)),
            mask=Output(UInt(2)),
            out=Output(UInt(8)),
        )
        self.elaborate()

    def elaborate(self):
        io = self.io
        io.sum <<= io.a + io.b                        # automatic width growth
        io.mask <<= cat(io.a[7], io.b[7])             # concatenate slices
        io.out <<= mux(io.sel, io.a & io.b, io.a | io.b)

demo = LogicDemo()
print(demo.to_verilog(name="LogicDemo"))
```

`to_verilog()` checks that every output has a driver (and every register a next-state assignment) before emitting Verilog (see [`component.py`](src/spire/component.py)).

To inspect a single expression, import `expr_to_verilog` from `spire.backends.verilog` and call
`expr_to_verilog(expr)` in place of `expr.to_verilog()`. It uses the current signal names and omits declarations.

**Slices** follow Python's indexing convention. Bit 0 is the least significant bit, so `io.a[7]` selects the high bit of the 8-bit input above. The slice `io.a[4:7]` selects bits 4, 5, and 6.

**Registers** use `init=` for the asynchronous reset value (zero by default) and `<<=` for the next state.
Spire infers the clock and reset inputs from the hardware. Use `Register(UInt(8), reset=False)` for
a clocked register with unspecified startup and no reset input of its own. It cannot take `init=`.

```python
from spire import Component, IORecord, Output, Register, UInt

class Counter(Component):
    def __init__(self):
        self.io = IORecord(q=Output(UInt(8)))
        self.elaborate()

    def elaborate(self):
        cnt = Register(UInt(8), init=0)   # reset value via init=
        cnt <<= cnt + 1                   # next-state = cnt + 1
        self.io.q <<= cnt

print(Counter().to_verilog(name="Counter"))
```

### 2. Simulate the design

```python
from spire import Simulator

sim = Simulator(demo)       # Simulator lowers the Component internally
sim.set("a", 0xC3)
sim.set("b", 0x99)
sim.set("sel", 1)
sim.eval()                  # recompute combinational logic
print(sim.peek_outputs())   # {'sum': 0x15c, 'mask': 0x3, 'out': 0x81}
```

The simulator keeps track of inputs, wires, outputs, and registers, supports `eval()` for combinational updates, `step()` for clocked designs, and exposes helpers such as `peek`, `peek_next`, and signal watching for deeper inspection ([`simulator.py`](src/spire/simulator.py)).

### 3. Export, import & equivalence-check

A `Component` converts to Verilog, AIGER, or Spire IR and re-imports the same formats, allowing external synthesis, optimization, and subsequent equivalence checking.

```python
from spire import Component, SpireIR
from spire.aig.aig_aigerverse import conv_aag_into_aig
from aigverse import Aig, equivalence_checking

verilog = demo.to_verilog(name="LogicDemo")   # synthesizable Verilog (str)
aag     = demo.to_aag(name="LogicDemo")        # AIGER ASCII lines (list[str])
ir: SpireIR = demo.to_ir(name="LogicDemo")
mlir    = ir.to_mlir()                         # MLIR for CIRCT: hw/comb/seq dialects (str)
lean    = ir.to_lean()                         # Lean circuit module (str)

demo2 = Component.from_ir(ir)                 # re-import the IR

# Import Verilog source (yosys-backed; ports map onto the declared IO) — here a round-trip
# of the text we just emitted; from_verilog_file(path) reads external .v files the same way.
# Sequential designs import too: their registers land on the surrounding design's global clock.
from spire.component import ImportedComponent
shell = ImportedComponent(IORecord(a=Input(UInt(8)), b=Input(UInt(8)), sel=Input(Bool()),
                                   sum=Output(UInt(9)), mask=Output(UInt(2)), out=Output(UInt(8))))
demo3 = shell.from_verilog(verilog)            # also: .from_verilog_file / .from_aag_lines / .from_aig_file

# equivalence-check the original against both re-imported designs (aigverse, on their AIGs)
a1 = conv_aag_into_aig(demo.to_aag(name="LogicDemo"), Aig())
a2 = conv_aag_into_aig(demo2.to_aag(name="LogicDemo"), Aig())
a3 = conv_aag_into_aig(demo3.to_aag(name="LogicDemo"), Aig())
assert equivalence_checking(a1, a2)
assert equivalence_checking(a1, a3)   # the Verilog round-trip is logic-equivalent too
```

## Components and Spire IR

- [`Component`](src/spire/component.py) builds Verilog/AIG directly (`to_verilog`, `to_aag`), analyzes timing (`analyze`), imports Verilog, AIGER or Spire IR (`from_verilog`, `from_aag_lines`, `from_ir`), and supports both inline construction and explicit module definitions.
- `Component.io` requires an `IORecord` or another [`CompositeRecord`](src/spire/composite/record.py). To migrate a dictionary of ports, use `self.io = IORecord(**ports)` and access fields as `self.io.a`. Replace plain dataclasses, named tuples and other port containers with `IORecord(...)`. `get_ios()` returns the record itself. `get_spec()` maps flattened port names to types.
- **Spire IR** is the intermediate representation shared by simulation, analysis, optimization, verification and code
  generation. `component.to_ir()` returns a [`SpireIR`](src/spire/ir.py) object containing the top module's ports, local
  logic and reachable child instances. Each instance binds local wires to a child definition. You can also construct
  one directly with `from spire import SpireIR`. After wiring a direct IR, call `ir.collect_signals()` to
  refresh its interface. Inspect `ir.clk is not None` and `ir.rst is not None` to see which ports it needs.
- `Component.from_ir(ir)` wraps a finished design with fresh pins. Each wrapper has independent connections to the same
  definition. Use `component.load_ir(ir)` only when the existing component has matching top-level IO fields.
  For example, a port named `rx_valid` maps to `io.rx_valid`, even if the original design used `io.rx.valid`.
- Minimal end-to-end component example: [`testing/examples/simple_component.py`](testing/examples/simple_component.py).

In the example below, `Sum3` connects two inline adders. The second adder has a 9-bit input to accommodate the carry from the first.

```python
from spire import Component, IORecord, Input, Output, UInt

class SimpleAdder(Component):
    def __init__(self, width=8):
        self.width = width
        self.io = IORecord(
            a=Input(UInt(width)),
            b=Input(UInt(width)),
            sum=Output(UInt(width + 1)),
        )
        self.elaborate()

    def elaborate(self):
        self.io.sum <<= self.io.a + self.io.b

class Sum3(Component):
    def __init__(self):
        self.io = IORecord(
            a=Input(UInt(8)),
            b=Input(UInt(8)),
            c=Input(UInt(8)),
            sum=Output(UInt(10)),
        )
        self.elaborate()

    def elaborate(self):
        add_ab = SimpleAdder(width=8)     # first sub-component
        add_abc = SimpleAdder(width=9)    # second sub-component
        add_ab.io.a <<= self.io.a
        add_ab.io.b <<= self.io.b
        add_abc.io.a <<= add_ab.io.sum
        add_abc.io.b <<= self.io.c
        self.io.sum <<= add_abc.io.sum

print(Sum3().to_verilog())  # one module
```

### Inline components and reusable modules

Ordinary calls such as `SimpleAdder(8)` run the constructor every time. Their logic becomes part of
the enclosing module. You keep the original Python object, including any helpers and signal aliases.

Use `.define()` to create a module boundary. The following code belongs in a parent's `elaborate()` method.

```python
adder8 = SimpleAdder.define(8)  # elaborate the body once
lo = adder8()                   # fresh pins
hi = adder8()                   # same body, independent pins
lo.io.a <<= self.io.a
lo.io.b <<= self.io.b
hi.io.a <<= self.io.c
hi.io.b <<= self.io.d
self.io.sum_lo <<= lo.io.sum
self.io.sum_hi <<= hi.io.sum
```

Each `.define()` call builds a new definition using the configuration and build context active at
that call. You can pass a definition to other constructors or use it in multiple designs. No argument
matching or cache is involved. Wire each instance through its own `.io`. Its `.definition` refers to
the shared body. Constructor attributes and internal signals stay private to the definition.
Treat `definition.ir` as read-only.

You can mix both forms. An inline wrapper adds no module of its own and preserves any explicit
instances it uses. Custom Verilog components and imported designs keep their module boundaries.
To share custom RTL, call `.define()` once and instantiate the result as above.

Collection follows drivers from outputs and preserves every top-level port. Disconnected logic drops
out, including wires and registers created directly with `ir.wire()` and `ir.reg()`. To observe a
standalone register in a direct IR design, connect it to an output. Call `component.to_ir()` again
after changing the component's wiring.

- `top.to_verilog()` emits the top followed by each referenced module once. Pass `inline=True` to
  inline native instances. [Custom Verilog](docs/README_custom_verilog.md) stays in its own module.
- `ir.definitions()` walks the definitions once each. `ir.flatten()` expands them into a fresh graph.
  Simulation, timing analysis, MLIR and AIGER lower the hierarchy automatically.
- Each occurrence has independent registers and memories. Use `sim.get(lo.io.sum)` for a specific
  pin or `sim.peek("u0.total")` for a named internal signal under instance `u0`. An internal signal
  handle shared by several instances requires a path.

The same pattern works with [reusable Spire blocks](src/spire/arithmetic/int_multipliers/multipliers/multipliers_ext.py) and imported designs. For example, [`multipliers_ext_optimized.py`](src/spire/arithmetic/int_multipliers/multipliers/multipliers_ext_optimized.py) wraps an external AIG in a `Component`. Imported Verilog modules can also serve as subcomponents.

#### Optional TODOs for registered feedback in Lean

When two instances feed each other through internal registers, [Lean export](docs/README_lean_export.md)
can flatten the whole design because it cannot order the two calls. Keeping existing link registers in the
parent breaks that dependency without adding a clock cycle. Two alternative improvements could preserve
hierarchy when the registers belong to the children. Estimates are net lines of production code.

- [ ] **State-only outputs** (about +35–50 lines). When all outputs of a component depend only on its
  current state, emit an `observe(state)` function. Evaluate it before wiring inputs and computing the next state.
- [ ] **Per-output dependencies** (about +95–140 lines). Track which inputs each output needs in the current
  cycle and schedule outputs individually. This also covers a router with registered data and a combinational
  `ready` signal.

## Composite data types

Spire includes structured, bit-packable composites for cleaner interfaces and bulk assignments ([`composite/`](src/spire/composite)). See [`README_composite_types.md`](docs/README_composite_types.md) for the full reference with an example for every type:

- `HDLShape` describes a layout. Declare a `Record` with fields such as `tag = UInt(4)` and `samples = ArrayType(SInt(8), 2)`. For a record called `Packet`, `Packet.type()` gives its descriptor, `Wire(Packet)` builds wires and `Stream(Packet)` carries a complete packet with its methods.
- Every composite stores a [layout descriptor](docs/README_type_system.md) in `.typ`. Both `Wire(value.typ)` and `Register(value.typ)` preserve named records and their methods.
- `Array` groups values of one type in a rectangular shape and offers N-dimensional indexing, packed assignment (`<<=`), and element-wise assignment (`@=`) for nested vectors or composites ([`array.py`](src/spire/composite/array.py)).
- [`CompositeRecord`](src/spire/composite/record.py) groups existing hardware without renaming it. Use `IORecord` to give ports hierarchical names.
- `FixedPoint` wraps a signal or view with explicit total/frac widths and quantization helpers, keeping arithmetic readable while staying hardware-friendly ([`fixed_point.py`](src/spire/composite/fixed_point.py)).
- `FloatingPoint` provides an IEEE-style view with `add`/`mul` helpers parameterized by exponent / fraction widths ([`floating_point.py`](src/spire/composite/floating_point.py)).
- `Register(Packet)` is a `Packet` whose fields are registers. `CompositeRegister(Packet)` keeps the bits in one packed register instead, with a structured view in `.value` ([`register.py`](src/spire/composite/register.py)).

Example:

```python
from spire import ArrayType, Bool, FixedPointType, Record, Register, UInt, Wire

class Bus(Record):
    data = UInt(8)
    valid = Bool()

payload = Wire(ArrayType(Bus, 2))
q8_8 = FixedPointType(width_total=16, width_frac=8)
acc = Wire(q8_8)
acc_reg = Register(q8_8, name="acc_reg")

acc_reg <<= acc            # register write
payload[1] @= payload[0]   # element-wise copy between bundles
```

## Simulation notes

The simulator supports both combinational and sequential designs:

- `eval()` recomputes combinational logic and captures registered probes.
- `set()` and `get()` provide write and read access to signals by name.
- `step()` advances the clock, committing register next-state expressions while honoring asynchronous resets.
- `watch()` and `peek_next()` provide scope-style visibility for debugging complex pipelines.

For waveforms, set `sim.trace_enabled = True` before driving the design, then dump the captured trace to a VCD file:

```python
from spire.various.vcd_writer import write_vcd

sim.trace_enabled = True
sim.eval()
for _ in range(5):
    sim.step()
write_vcd(trace_by_names=sim.get_trace_by_names(), filename="run.vcd", top_module="LogicDemo", timescale="1ns")
```

## Examples

Check out the `testing/examples/` directory for practical examples:

- **[`simple_component.py`](testing/examples/simple_component.py)** – A minimal example showing how to define a Component with IO ports and generate Verilog
- **[`component_example.py`](testing/examples/component_example.py)** combines an explicit adder instance with an inline comparator and simulates the result.
- **[`composing_components.py`](testing/examples/composing_components.py)** shows how ordinary constructor calls compose components inline.
- **[`direct_expression_basics.py`](testing/examples/direct_expression_basics.py)** – Minimal direct expression examples (`y = a + b`) plus `+`, `-`, unary `-`, `Const(..., SInt(...))`, typed/plain `False`, and a recursive Horner polynomial builder
- **[`testing/riscv/rv32i.py`](testing/riscv/rv32i.py)** – Minimal RV32I core example; see [`testing/riscv/test_rv32i.py`](testing/riscv/test_rv32i.py) for simulation-based checks.

See the [examples README](testing/examples/README.md) for detailed documentation and key concepts.
