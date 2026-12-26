# Spire semantics: types, evaluation, and backend conformance

Spire designs have four observable backends: the Python simulator, the AIGER export, the emitted Verilog, and the MLIR
export. This document is the normative reference for what a design *means*, so that all four agree by construction and
any disagreement is unambiguously a bug in a specific backend. Authority order: this document > simulator implementation
> exported artifacts. If the simulator is found to violate a rule here, the simulator is corrected.

## 1. The two semantic domains

**Domain A — combinational / expression values: Spire IR defines the semantics; the simulator is the executable
specification.** Every expression node has an explicit `HDLType(width, signed)`, evaluates at its *own* width, and
wraps there; parents extend the wrapped value. This is a deliberate departure from IEEE-1364
context-determination (where an expression is re-sized as a whole and intermediate results never wrap): spire's rule
is local, explicit in the types, and independent of where an expression is later used. Emitted Verilog must be
*generated* so that IEEE evaluation of the text reproduces spire values (see §2, "Backend conformance") — spire
semantics are never reinterpreted to match raw Verilog sizing.

**Domain B — temporal and state behavior (registers, resets, memories, power-on): real hardware, i.e. the emitted
RTL, defines the semantics; the simulator models it.** Where a 2-state simulator cannot represent hardware reality
(X values), §3 defines the documented convention.

## 2. Expression evaluation model (Domain A, normative)

Definitions. *decode(pattern, typ)*: the pattern read as an unsigned integer, or as its two's-complement value if
`typ.signed`. *encode(value, width)*: `value mod 2^width`. A node stores a width-bit pattern; "the value of a node"
means decode of that pattern per the node's own type. `wa`, `wb` are the operand widths. `va`, `vb` are the widths at
which both operands fit one common type: `wa`, `wb`, plus 1 for an unsigned operand whose partner is signed.

| Node | Result type | Result value |
|---|---|---|
| `a + b` | width `max(va, vb) + 1`; signed iff either operand signed | exact integer math on decoded operands, encoded into the result width |
| `a - b`, `-a` (= `0 - a`) | width `max(va, vb) + 1`; **always signed** (see §4) | same |
| `a * b` | width `wa + wb`; signed iff either signed | same (lossless for `+`, `-`, `*` at these widths) |
| `& \| ^` | width `max(wa, wb)`; signed iff **both** operands signed (see §4) | each operand's pattern extended to the result width per *its own* signedness, then bitwise |
| `~a` | type of `a` | bitwise complement of the width-`wa` pattern (for signed `a`: `-a - 1`) |
| `nand` (experimental, built by hand) | the type it is given | bitwise complement of `a & b` |
| `==  !=  <  <=  >  >=` | `Bool` (1 bit, unsigned) | exact integer comparison of decoded operands |
| `a << k` (constant k ≥ 0) | width `wa + k`; sign of `a` | exact `value(a) * 2^k` (lossless) |
| `a << s` (variable s) | width `wa`; sign of `a` | `value(a) * 2^s` encoded into `wa` (wraps; `s ≥ wa` gives 0) |
| `a >> s` | width `wa`; sign of `a` | **logical** right shift of the width-`wa` pattern, zero fill — also for signed `a` (see §4) |
| `sel ? a : b` (`mux`) | width `max(va, vb)`; signed iff **either** branch signed (see §4) | chosen branch decoded per its own type, encoded into the result type; `sel` is true iff nonzero |
| `cat(...)`, replication | sum of widths; unsigned | pattern concatenation, LSB-first |
| `a[i]`, `a[i:j]` | slice width; unsigned | pattern bits, Python-style `[start:stop]` bounds |
| `Resize` / `fit_width` | target type | truncation keeps low bits; extension per the **source** signedness |
| `Const(v, typ)` | `typ` | `v`, which must be representable in `typ` |

Construction rules:
- Shift amounts are interpreted as unsigned patterns regardless of their declared type.
- A negative constant shift amount is invalid (`ValueError` at construction) — it has no meaning in any backend.
- A `Const` whose value is not representable in its type (including negative values in an unsigned type) is invalid
  (`ValueError` at construction); implicit int coercion (`as_expr`) always chooses a sufficient type.
- Division, modulo, power, and reduction operators do not exist in the IR; adding one requires a row in the table
  above first.

Backend conformance (Domain A):
- **Simulator**: the executable specification; the table above restates its behavior.
- **AIGER export**: the exported network must evaluate identically to the simulator on all inputs.
- **Verilog emission**: IEEE-1364 evaluation of the emitted text must equal the simulator on all inputs. Because
  IEEE re-sizes context-determined operands (and self-determines concat parts, shift amounts, and `$signed`
  arguments), the emitter must place a width boundary — a named wire, or equivalent explicit sizing — around any
  operand whose IEEE evaluation could differ from its spire value: compound operands of operators and comparisons,
  ternary branches, extension-concat payloads, and shift left-operands/amounts. Emission options (sharing,
  `simplify`, `flat_emit`) may change netlist *structure*, never values or declared port types.
- **MLIR export**: the emitted `comb` ops must equal the simulator on all inputs. CIRCT integers are signless and its
  ops do not resize, so the emitter extends or truncates every operand explicitly to the width the table gives.
- **Identifiers**: simulation accepts any Python-legal signal name; emission must produce lexically legal Verilog
  identifiers (keyword-safe, ASCII, non-empty, no leading digit), sanitizing deterministically where needed. Naming
  is presentation, never a semantic input.

## 3. Temporal and state model (Domain B, normative)

1. **Clock edge**: registers and memory write ports commit on the active edge using values sampled *pre-edge*. A
   register (or memory location) read in the same cycle as its write returns the old value; chained registers shift
   exactly one stage per edge.
2. **Reset** is asynchronous. Registers with a reset arm load their constant `init=` value (default zero)
   on assertion and on every edge while reset is held. Use a mux for a dynamic or synchronous reset.
   `Register(..., reset=False)` rejects `init=`. Such registers, including registered memory reads, ignore
   a reset pulse and still sample their inputs on clock edges while reset is held. Memory contents change
   only through their own ports, including any explicit broadcast clear.
3. **Power-on** is unspecified for registers in hardware until reset or a write establishes their value.
   The simulator starts resettable registers at their reset value and unreset registers at a seeded random
   value. Lean quantifies over every possible unreset start value. AIGER uses the latch's own literal
   for unspecified startup, preserved on import and export. Memory initialization is separate.
   Spire infers the single global `clk` and `rst` from reachable hardware and custom RTL requirements.
   Inlining a child preserves its registers' reset behavior.
4. **Out-of-range access**: reads of an out-of-range address are X in RTL; the simulator returns **0** (and every
   sim-side implementation variant must use the same convention). Out-of-range writes are dropped in both.
5. **X/Z**: the simulator is 2-state; no X/Z propagation is modeled anywhere.

## 4. Design decisions and rationale

- **Why the simulator is the value spec**: user designs are written and validated against it; the AIGER backend
  implements the same node-local semantics; and "every node wraps at its declared width" is a rule a reader can
  apply locally, whereas IEEE context-determination depends on the whole enclosing expression. The cost is that the
  emitter must isolate compound operands; the benefit is that what you simulate is what you synthesize.
- **Subtraction is always signed**: `UInt(8) - UInt(8)` is `SInt(9)`, so `3 - 5` is -2 and `(a - b) < 0` works. For
  wrapping arithmetic, take the low bits: `(a - b)[0:8]`, or assign to a `UInt(8)`. A range check on the wrapped
  difference needs this too: `(a - b)[0:8] < 4`, because `(a - b) < 4` also holds for negative differences.
- **Mixed signedness costs one bit**: an unsigned operand has no sign bit, so `UInt(8) + SInt(8)` is `SInt(10)` and a
  mux between the two is `SInt(9)`.
- **Ternary signedness (signed-if-either)**: a mux between a signed and an unsigned branch yields a signed result in
  spire, unlike IEEE's signed-only-if-both. Chosen because it preserves the value of whichever branch is selected
  under later widening. The emitter implements it by giving mixed-sign muxes an explicitly typed boundary wire.
- **Bitwise signedness (signed-iff-both)**: for two signed operands `& | ^` give the exact two's-complement result, so
  `-1 & -1` is -1 and `a ^ -1` equals `~a`. With an unsigned operand the result is the unsigned bit pattern, so masking
  works: `a & 0xFF` on an `SInt(8)` is a `UInt(8)`. A slice reads any result as unsigned bits: `(a & b)[0:8]`.
- **Right shift is logical, also for signed operands**: `>>` operates on the pattern. An arithmetic right shift is a
  possible future operator, not an alternate reading of `>>`; code needing sign-preserving division-by-power-of-two
  should build it explicitly.
- **Hardware is the state spec**: reset/hold/edge behavior exists to describe silicon; a simulator that "improves"
  on RTL reset behavior (e.g. clearing capture registers that hardware would hold) hides real bugs. Where 2-state
  simulation cannot express hardware (X at power-on, X on out-of-range reads), the convention is stated in §3 and
  testbench generators enforce it rather than papering over it.

## 5. Conformance testing

`testing/differential/` carries the permanent conformance harness for Domain A: an IEEE-1364 reference evaluator
that must first be *calibrated* — 100% agreement with the simulator on an exhaustive battery of single-operator,
leaf-operand shapes — before its verdicts on composite shapes count; a battery of nested-expression shapes covering
every row of the §2 table in compound positions; and a fixed-seed random-circuit fuzz comparing simulator, reference
evaluator, and reloaded AIGER export. Changes to expression construction, typing, simulation, or emission must keep
this harness green. Domain B is verified by differential simulation against behavioral golden models plus review of
the emitted always-block templates; the documented divergences (§3.3, §3.4) get doc-tests, not equivalence tests.

`testing/mlir_export/` covers the MLIR export in both domains, by formal equivalence with the emitted Verilog
([MLIR export](README_mlir_export.md)). It needs the CIRCT tools and runs in its own CI job.
