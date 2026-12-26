# Structured IR for arrays, slices and schedules

Use [spire.structured](../src/spire/structured) to express a computation over an array or a schedule.
Spire traces each step once. The simulator and hardware emitters use the unrolled expressions.
The Lean model can use the same step as a list operation, so a proof can reason about every
column or every iteration. Constructing and simulating these designs requires only Spire.

## Indexed components

Use `Generate` to call a shared [definition](../README.md#inline-components-and-reusable-modules)
once per coordinate. Each occurrence has its own pins and state.

```python
from spire.structured import Generate

tiles = Generate((2, 3), Tile.define(width))
for r, c in tiles.indices():
    tiles[r, c].io.x <<= inputs[r][c]
    outputs[r][c] <<= tiles[r, c].io.y
```

Use `Generate(4, tile)` and `row[c]` for a line. Dimensions are positive integers. Coordinates are
zero-based, and `indices()` yields tuples in row-major order. Normal output reachability still applies.
Lean groups independent, complete families using finite indices, e.g. `Fin 2 → Fin 3 → Child0.State`.
Partial families and calls that depend on other children keep the usual per-instance schedule.
Simulation and RTL use the ordinary instance connections.

## Symbolic wiring with GenerateFor

Use `GenerateFor` when each position has the same wiring rule. This line of routers sends requests
west and replies east. The two edge inputs occupy the extra entries in the source arrays.

```python
from spire import ArrayType, Register, UInt
from spire.composite.array import Array
from spire.structured import GenerateFor

hop = Hop.define()
q = Register(ArrayType(UInt(4), n))
r = Register(ArrayType(UInt(4), n))
requests = Array([*q, self.io.origin])
replies = Array([self.io.reply, *r])

with GenerateFor(n) as c:
    router = hop()
    router.io.req <<= requests[c + 1]
    router.io.resp <<= replies[c]
    q[c] <<= router.io.west
    r[c] <<= router.io.east

self.io.west <<= q[0]
self.io.east <<= r[n - 1]
```

The body runs once. Spire creates local logic, registers and component occurrences for every position.
Parent signals read without a symbolic index are shared across positions. Drive parent destinations
through indexed Spire arrays, once per leaf. Keep any handles you need outside the block in those arrays.
See the [line and grid tests](../testing/test_generate_for.py) for complete examples.

Use `with GenerateFor(rows, cols) as (r, c):` for a grid. Positions support natural-number `+`, `*`,
`//` and `%`. Python branching on positions, nested blocks and out-of-range accesses are rejected.
For irregular wiring, use `Generate` with a Python loop.

The Lean exporter retains index expressions such as `c + 1` for direct array connections to grouped
child inputs. It builds the lookup table from the actual pin drivers. Other expressions and parent
register updates use their concrete connections. Dimensions are fixed at elaboration. Verilog emits
the same instances as the Python loop.

## The nodes

| Node | Python | Hardware | Lean |
|---|---|---|---|
| `IRComposite(parts)` | nested lists (or a Spire `Array`) of equal-width leaves | a concatenation, `parts[0]` lowest | a (nested) list literal `[[…], […]]` |
| `NDSlice(base, spec)` | `x[k]`, `x[a:b]`, `x[:, j]`, `x[i, j]` on an `IRComposite` | the selected parts | `getD` / `drop` + `take` / `map` |
| `Fold(step, init, over)` | one step repeated over a schedule | the steps unrolled | `fold<n> i := over.foldl (fun acc k => stepAt<n> k acc) (init<n> i)` |
| `Scan(step, init, over)` | every intermediate accumulator, `init` first | the steps unrolled | `scan<n> i`, the same with `scanl` |

Import the nodes from `spire.structured`. Existing imports through `spire.design_db.lean.structured`
still refer to the same classes. For Lean source, use [`ir.to_lean()`](README_lean_export.md).
To inspect the Lean definition for a single step, import `trace_step` from `spire.backends.lean`.

**Leaves.** A leaf is a 1-bit expression (Lean `Bool`) or a word of width `k` (Lean `BitVec k`). All leaves of one
node have the same width; mixed widths are refused, since a Lean list has one element type. A node used as a number
(an adder operand, an output port) is packed: `pack w <flat bools>` for bits, `packW k w <flat words>` for words,
element 0 in the low bits as in `Concat`.

**Indexing.** Indices are fixed at construction. An out-of-range integer selects an empty sub-list, a zero bit
or the word `0#k`, depending on the element type. Structured Lean export and Design DB JSON encoding require
nonnegative integer indices and bounds, with the slice step omitted or set to one.

For reversed or strided slices such as `bits[::-1]` or `bits[::2]`, use
`ir.to_lean(options=LeanExportOptions(flat=True))` to export the unrolled hardware. This also works when
the original array references a pruned register or an unavailable child output. The option applies only to
[Lean source export](README_lean_export.md). JSON encoding rejects unsupported slices.

**Arrays.** `IRComposite(arr)` accepts a Spire `Array` directly (nested `Array`s become nested lists);
`arr.to_nested_list()` gives the same nested Python lists. Other composites (`FixedPoint`, records) have no list form
and are refused.

## Example 1: a matrix of words

```python
from spire.composite.array import Array
from spire.structured import IRComposite
from spire.expr import UInt
from spire.ir import SpireIR

net = SpireIR("words")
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
from spire.structured import Fold, IRComposite, append, cons, drop, head, tail, take, zip_with
from spire.expr import UInt
from spire.ir import SpireIR

net = SpireIR("add5")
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
| `^ & \| ~` | bit operations on bit leaves | `xor`, `&&`, `\|\|`, `!` |
| `fit_width(c + a * b, UInt(w))` | Spire's operators and `fit_width` on word leaves | `BitVec.ofNat w (c.toNat + a.toNat * b.toNat)` |
| `k + 1`, `k * n`, `n * k`, `k // n`, `k % n` | index arithmetic on the schedule entry | `Nat` `+`, `*`, `/`, `%` |

The schedule `over` is a list of integers (`List Nat`) or a structured list of elements. A step may not branch on,
compare or measure its inputs in Python: the placeholders refuse `if`, `==`, `<`, `len`, iteration and indexing,
since such a decision would be taken once at tracing and fixed for every schedule entry.

Positions are natural numbers computed while building the circuit. For example, `apply_at(xs, 2 * k + 1, f)`
starts at positions 1, 3 and 5 for the schedule `[0, 1, 2]`. This stride adds no hardware multiplier.

## Leaves are Spire expressions

While a step is traced, a leaf of the accumulator or of a schedule element (what `head` returns at the innermost
level, or a `zip_with` binder) is a *symbolic leaf*: a Spire expression with the leaf's type and no wire behind it.
Spire's own operators work on it as on any wire, with Spire's widening and `fit_width` (from `spire.expr`), so the
leaf-level logic of a step is ordinary Spire code.

- **In hardware:** `fit_width(c + a * b, UInt(w))` builds a Spire multiplier and adder (16 and 19 bits for 8-bit
  operands and an 18-bit `c`) and fits the result to `w` bits, exactly as outside a step; the expression is rebuilt
  on the concrete leaves of every schedule entry, and a node the step used twice is one gate.
- **In Lean:** bits are `Bool` algebra (`xor`, `&&`, `||`, `!`). For words the leaves' values are combined exactly
  in `Nat` (`Int` if the result is signed) and truncated once per `fit_width`:
  `BitVec.ofNat w (c.toNat + a.toNat * b.toNat)`. That is literally what the hardware computes, since Spire's `+`,
  `-` and `*` never wrap before the fit. An inner `fit_width` truncates in the middle,
  `(BitVec.ofNat w' (...)).toNat`; bitwise operations on words print as `bitAnd w` and the like.

Rules: the leaves a step returns must have the accumulator's type (a fold cannot change its width; fit them);
a difference is always signed, so an accumulator updated with `-` must be signed too; only `+ - * & | ^ ~` and
`fit_width` may be applied to leaves (no comparisons, shifts or muxes); a leaf cannot be used in Python control flow.
Violations are refused when the fold is built.

A proof about such a fold reasons in `Nat`: `Structured.foldl_ofNat_toNat` says that a `BitVec` accumulator updated
by `ofNat w (g acc.toNat k)` equals the exact `Nat` fold of `g` as long as every intermediate value stays below
`2^w`. A design proof shows that bound from the widths (for the dot product, `K · (2^8 − 1)^2 < 2^18`) and then
never sees a modulo.

**Example: a dot product.** The accumulator is a one-element list holding the running sum; each schedule entry carries
one operand pair.

```python
from spire.structured import Fold, IRComposite, cons, head, tail
from spire.expr import Const, UInt, fit_width

def mac(acc, e):                                   # acc: [s];  e: [a_l, b_l]
    s, a, b = head(acc), head(e), head(tail(e))
    return cons(fit_width(s + a * b, UInt(18)), [])

dot = Fold(mac, IRComposite([Const(0, UInt(18))]), IRComposite([[a[l], b[l]] for l in range(K)]))
out <<= dot[0]
```

In Lean:

```lean
def stepAt0 (k : List (BitVec 8)) (H : List (BitVec 18)) : List (BitVec 18) :=
  ((BitVec.ofNat 18 (((H.headD default).toNat) + (((k.headD default).toNat) * (((k.tail).headD default).toNat)))) :: [])
```

folded over the schedule, `(over0 i).foldl (fun acc k => stepAt0 k acc) (init0 i)`, from `[0#18]`. A proof can
use the invariant "after `l` steps the sum is `Σ_{m<l} a_m b_m`", with `foldl_ofNat_toNat` and the bound
`K · 255^2 < 2^18` in place of any modulo.

**Example: a matrix product by outer products.** Schedule entry `l` carries column `l` of `A` and row `l` of `B`;
each step adds their outer product to the N x N accumulator.

```python
from spire.structured import Fold, IRComposite, head, tail, zip_with
from spire.expr import Const, UInt, fit_width

def outer(acc, e):                                 # e: (column l of A, row l of B)
    col, row = head(e), head(tail(e))
    return zip_with(lambda acc_row, x: zip_with(lambda c, y: fit_width(c + x * y, UInt(OW)), acc_row, row),
                    acc, col)                      # acc[i][j] += A[i][l] * B[l][j]

zeros = IRComposite([[Const(0, UInt(OW)) for _ in range(N)] for _ in range(N)])
Y = Fold(outer, zeros, IRComposite([[A[:, l], B[l, :]] for l in range(K)]))
```

Both examples, a signed multiply-subtract, and the refusals are checked against the simulator in
`testing/design_db/test_structured_word_steps.py`.

## Limits

- **Static indices.** Indices are constants; a counter cannot select an element. Dynamic access needs hand-built
  selection logic, or an array state element (planned, see the task-level plan in RTLScout's `metadocuments`).
- **Leaf logic is `+ - * & | ^ ~` and `fit_width`.** Comparisons, shifts, division and muxes have no Lean form in a
  step yet.
- **Sequential designs: leaves are written out.** In a design with registers the defs take the state as well
  (`fold<n> s i`, placed between `init` and `next`); a fold may sit in a register's next-state logic or in an output.
  As in a combinational design, a fold's leaves are rendered in full inside `init<n>` / `over<n>`: logic that the
  leaves share with `next` or `out` is repeated there, not named by their `let`s.
- **SAT-style checks.** `LeanExportOptions(flat=True)` lowers every structured node to plain concatenations, for
  whole-design `bv_decide`.
