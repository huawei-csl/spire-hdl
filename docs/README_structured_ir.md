# Structured IR: arrays, slices and folds that keep their shape in Lean

For a Lean-gated slot (`README_lean_gate.md`), Spire translates the elaborated netlist into a Lean model of the
circuit. A plain netlist reaches Lean as gates and word operations, one `let` per node. That is fine for small
designs and for SAT-style proofs (`bv_decide`), but a proof that should hold "for every column" or "for every step"
needs the design's structure. The structured IR keeps it: a few expression nodes that are ordinary concatenations to
every hardware consumer (Verilog, simulator, AIG/CEC), and that the Lean bridge renders as lists, list projections
and folds.

Code: [`src/spire/design_db/lean/structured/`](../src/spire/design_db/lean/structured) (`ir.py` nodes,
`combinators.py` step vocabulary, `symbolic.py` step terms, `Structured.lean` the generic Lean library). Worked
proofs: the `design-db-structured-fold` skill in RTLScout.

## The nodes

| Node | Python | Hardware | Lean |
|---|---|---|---|
| `IRComposite(parts)` | nested lists (or a Spire `Array`) of equal-width leaves | a concatenation, `parts[0]` lowest | a (nested) list literal `[[…], […]]` |
| `NDSlice(base, spec)` | `x[k]`, `x[a:b]`, `x[:, j]`, `x[i, j]` on an `IRComposite` | the selected parts | `getD` / `drop` + `take` / `map` |
| `Fold(step, init, over)` | one step repeated over a schedule | the steps unrolled | `fold<n> i := over.foldl (fun acc k => stepAt<n> k acc) (init<n> i)` |
| `Scan(step, init, over)` | every intermediate accumulator, `init` first | the steps unrolled | `scan<n> i`, the same with `scanl` |

All are imported from `spire.design_db.lean.structured`.

**Leaves.** A leaf is a 1-bit expression (Lean `Bool`) or a word of width `k` (Lean `BitVec k`). All leaves of one
node have the same width; mixed widths are refused, since a Lean list has one element type. A node used as a number
(an adder operand, an output port) is packed: `pack w <flat bools>` for bits, `packW k w <flat words>` for words,
element 0 in the low bits as in `Concat`.

**Indexing.** Indices are Python integers and slices, fixed at construction. An integer out of range gives the Lean
`default`: `[]` for a sub-list, a 0 bit, or the word `0#k`, and the hardware gets the same constant.

**Arrays.** `IRComposite(arr)` accepts a Spire `Array` directly (nested `Array`s become nested lists);
`arr.to_nested_list()` gives the same nested Python lists. Other composites (`FixedPoint`, records) have no list form
and are refused.

## Example 1: a matrix of words

```python
from spire.composite.array import Array
from spire.design_db.lean.structured import IRComposite
from spire.expr import UInt
from spire.ir import Netlist

net = Netlist("words", with_clock=False, with_reset=False)
a = [net.input(UInt(4), f"a{k}") for k in range(4)]
vec = IRComposite(Array(a))                                   # List (BitVec 4)
mat = IRComposite(Array([Array(a[:2]), Array(a[2:])]))         # List (List (BitVec 4)): [[a0, a1], [a2, a3]]

row = net.output(UInt(8), "row");  row <<= vec[1:3]            # packW 4 8 ((… .drop 1).take 2)
col = net.output(UInt(8), "col");  col <<= mat[:, 1]           # packW 4 8 (… .map (fun x => x.getD 1 default))
elem = net.output(UInt(4), "elem"); elem <<= mat[1, 0]         # ((… .getD 1 default).getD 0 default)
s = net.output(UInt(5), "sum");    s <<= vec[0] + vec[3]       # a selected word is an ordinary operand
```

This design is checked against the simulator in `testing/design_db/test_structured_words.py`. For a matmul core
built from `Array`s (`cores/matmul_accumulate/`), `IRComposite(core.A)` turns an operand matrix into such a list.

## Example 2: a fold over bits (a prefix adder)

A step is a Python function of the accumulator `H` and one schedule entry `k`, written with the combinators below. It
is traced once into a symbolic term; the hardware is that term evaluated per schedule entry, and Lean gets the same
term as `stepAt<n>`, so both come from one description.

```python
from spire.design_db.lean.structured import Fold, IRComposite, append, cons, drop, head, tail, take, zip_with
from spire.expr import UInt
from spire.ir import Netlist

net = Netlist("add5", with_clock=False, with_reset=False)
x, y = net.input(UInt(5), "x"), net.input(UInt(5), "y")
s = net.output(UInt(5), "s")

def comb(hi, lo):                                     # combine two (generate, propagate) pairs
    g, p, g2, p2 = head(hi), head(tail(hi)), head(lo), head(tail(lo))
    return cons(g | (p & g2), cons(p & p2, []))

def level(acc, s):                                    # one prefix level at distance s
    return append(take(s, acc), zip_with(comb, drop(s, acc), acc))

gp = IRComposite([[x[k] & y[k], x[k] ^ y[k]] for k in range(5)])   # bit pairs per position
G = Fold(level, gp, [1, 2, 4])                                     # Kogge-Stone levels
s <<= IRComposite([x[0] ^ y[0]] + [(x[k] ^ y[k]) ^ G[k - 1, 0] for k in range(1, 5)])
```

In Lean, `G` is `fold0 i`, defined as `[1, 2, 4].foldl (fun acc k => stepAt0 k acc) (init0 i)`, with `stepAt0`
the traced step and `init0 i` the pairs. A proof shows once that `stepAt0` preserves an invariant and lifts it over
the schedule, instead of reasoning about the unrolled gates.

## The step vocabulary

| Combinator | Meaning | Lean |
|---|---|---|
| `head(xs)` | first element | `xs.headD default` |
| `tail(xs)` | all but the first | `xs.tail` |
| `cons(x, xs)` | prepend | `x :: xs` |
| `apply_at(xs, k, f)` | apply `f` to the sub-list starting at position `k` | `applyAt k f xs` |
| `take(n, xs)`, `drop(n, xs)` | prefix, suffix | `xs.take n`, `xs.drop n` |
| `append(xs, ys)` | concatenation | `xs ++ ys` |
| `zip_with(f, xs, ys)` | element-wise `f`, truncating to the shorter | `List.zipWith f xs ys` |
| `^ & \| ~` | bit operations on leaves | `xor`, `&&`, `\|\|`, `!` |
| `k + 1`, `k // n`, `k % n` | index arithmetic on the schedule entry | `Nat` `+`, `/`, `%` |

The schedule `over` is a list of integers (`List Nat`) or a structured list of elements. A step may not branch on,
compare or measure its inputs in Python: the placeholders refuse `if`, `==`, `<`, `len`, iteration and indexing,
since such a decision would be taken once at tracing and fixed for every schedule entry.

## Limits

- **Static indices.** Indices are constants; a counter cannot select an element. Dynamic access needs hand-built
  selection logic, or an array state element (planned, see the task-level plan in RTLScout's `metadocuments`).
- **No word arithmetic inside steps.** The step vocabulary has bit operations and index arithmetic only. A placeholder
  carries no width while tracing, so word `+` and `*` cannot get Spire's widening semantics in Lean; word lists are
  fine as data around folds, but a fold that accumulates words (e.g. a matmul over its inner dimension) needs typed
  word operations in the term language first.
- **Combinational only.** Folds are refused in designs with registers (`NotImplementedError('structured folds in a
  sequential design')`).
- **SAT-style checks.** `LeanExportOptions(flat=True)` lowers every structured node to plain concatenations, for
  whole-design `bv_decide`.
