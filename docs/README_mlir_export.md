# MLIR export (CIRCT)

`SpireIR.to_mlir()` translates a design to MLIR text in the `hw`, `comb` and `seq` dialects of
[CIRCT](https://circt.llvm.org). The text is written directly
([`spire/backends/mlir.py`](../src/spire/backends/mlir.py)), so exporting needs no MLIR or CIRCT installation.

```python
ir = comp.to_ir("Counter")
text = ir.to_mlir()
flat = ir.to_mlir(inline=True)
```

```bash
circt-opt counter.mlir                       # parse and verify
firtool --format=mlir counter.mlir           # optimize and emit SystemVerilog
firtool --format=mlir --lowering-options=disallowLocalVariables,disallowPackedArrays counter.mlir   # ... for Yosys
```

## What is emitted

By default the first `hw.module` is the top. Each reachable child definition follows once.
For example, after `counter = Counter.define()`, two calls to `counter()` produce two `hw.instance`
operations with independent state and one counter module. Instances receive the clock and reset ports
their definition requires. Connections can refer to later instance results, including feedback
through registers. Use `inline=True` to expand the design into a single `hw.module`.

CIRCT integers carry no sign, so a signed port is a plain `iN`. Spire resolves signedness
when choosing the extension and comparison operations.

| Spire | MLIR |
|---|---|
| shared definition | one `hw.module`, referenced by each `hw.instance` |
| expressions | `comb` ops on operands resized to the width of the node ([semantics](README_semantics.md), §2) |
| register | `seq.firreg ... reset async` with its init value; no reset for `reset=False` |
| RAM | `seq.firmem` with one port op per port and native write masks |
| RAM with initial contents or a reset arm | one `seq.firreg` per word, so meant for small memories |
| ROM | `hw.aggregate_constant` |

`seq.firmem` can only be initialized from a file and cannot be cleared in one cycle, hence the per-word registers.

A registered read is an asynchronous read followed by a register. When several ports write one address, the last port
wins; this is spelled out in the enables (or masks), because CIRCT's tools disagree on the order of write ports.

[Structured nodes](README_structured_ir.md) (`Fold`, `Scan`, slices) are emitted unrolled, as in Verilog.

## Limits

- Components with `custom_verilog()` are translated from their `elaborate()` model. A blackbox has none and is
  rejected with `NotImplementedError`.
- Every signal that reaches an output, register or memory must be driven. `to_verilog()` emits a floating wire for an
  unconnected input, such as an unused RAM write port; `to_mlir()` raises `ValueError`.
- `arcilator` rejects asynchronous resets, so designs with reset registers do not run there as they are.

## Tests

`testing/mlir_export/` checks equivalence with Spire's Verilog for operators, nested and random expressions,
shared definitions, registered feedback, memories and real designs. Yosys flattens the two designs separately
so identically named children are checked independently. This needs `firtool` and `circt-verilog` from a
[CIRCT release](https://github.com/llvm/circt/releases) on `PATH`; without them those tests are skipped. CI runs them
with the pinned version in `.github/workflows/ci.yml`.
