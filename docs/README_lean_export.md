# Export a circuit to Lean

Spire generates Lean source in Python. You can export a model without the Design DB or a Lean installation.
To compile the model, install Lean through elan and use the version pinned in the generated project.

```python
from spire import SpireIR, UInt
from spire.backends.lean import export_project

ir = SpireIR("Increment")
x = ir.input(UInt(8), "x")
y = ir.output(UInt(8), "y")
y <<= x + 1

print(ir.to_lean())
export_project(ir, "increment")
```

For a component, start with `ir = component.to_ir()`. The method `ir.to_lean()` returns the circuit
module as a string. It imports other files, including the generated interface. `export_project`
writes the complete project and returns its directory. Repeating the export overwrites the six
generated files. Keep your own proofs in separate files.

| File | Contents |
|---|---|
| `Circuit.lean` | Circuit definitions and child modules |
| `Interface.lean` | Typed `Inputs` and `Outputs` for the data ports |
| `SpireSemantics.lean`, `Structured.lean` | Bit-vector operations, sequential semantics and structured operations |
| `lakefile.lean`, `lean-toolchain` | Build configuration and pinned toolchain |

Save the following as `increment/Example.lean`.

```lean
import Circuit

example : (Circuit.eval { x := 255 }).y = 0 := by decide
```

Run these commands from the directory containing `increment`.

```sh
cd increment
lake build
lake env lean Example.lean
```

## Source export options

```python
from spire.backends.lean import LeanExportOptions

source = ir.to_lean(options=LeanExportOptions(namespace="CandidateCircuit", inline=True))
```

By default, the exporter emits shared child definitions once where possible. Set `inline=True`
to expand instances. Independently, `flat=True` renders [structured operations](README_structured_ir.md)
as unrolled hardware. The exporter may expand instances to preserve output-reachable state.
`state_addressing=True` adds bit-level state access for sequential models and expands instances.

When child calls form a cycle, the exporter first reads state-only outputs with `Child.observe s`.
For example, two stages can feed each other when each stage outputs its register plus one. Both
outputs are available before either stage needs its inputs to compute the next state. This also works
for an indexed ring built with `GenerateFor`. All outputs of an observed child must be independent of
its current inputs. If the remaining calls still form a cycle, the exporter expands the hierarchy
and checks for combinational loops.

Combinational designs expose `Circuit.eval`. Sequential designs expose `Circuit.machine` or
`Circuit.machineFrom` when the caller must supply initial values for registers without reset.
The exporter rejects custom Verilog and memories. Exporting a model alone proves no equivalence claim.
For proof submission and verification against a frozen specification, see the [Design DB Lean gate](README_lean_gate.md).
