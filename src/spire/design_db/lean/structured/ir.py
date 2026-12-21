"""Structured IR nodes — aggregates, iterations (fold / scan) and N-D slices that live *in* the Spire graph.

All are `Concat` subclasses. To every hardware consumer (Verilog, simulator, AIG/CEC, CSE) they are ordinary
concatenations — nested `{…}` — so nothing downstream changes and there is no lowering pass. What they add is
*structure the Lean bridge can read*: an output driven by one of these nodes is found by the bridge walking the
graph like any other node, and each renders itself to Lean via `lean(visit)`.

    IRComposite(parts)          literal nesting                        → Lean `[[…],[…]]`
    Fold(step, init, over)      the final accumulator (unrolled)       → `over.foldl stepAt<n> init`
    Scan(step, init, over)      every accumulator, `init` first        → `over.scanl stepAt<n> init`
    NDSlice(base, spec)         numpy-style `base[k]`, `base[:, j]`, `base[a:b]`  → `getD` / `map` / `drop`+`take`

A `step` is a straight-line Python callable over the combinator vocabulary; it is unrolled at construction (the
node's parts *are* the hardware) and traced once for Lean (`stepAt<n>`). `over` is an index schedule
(`list[int]` → `List Nat`) or a structured list of elements (its own `over<n> i` def); the accumulator is an
aggregate or a single bit. Leaves of a bit-array are Lean `Bool` (a 1-bit BitVec term `.getLsbD 0`); a
structured node consumed *as a bitvector* renders as `pack w <flat bools>` (see `as_bitvec`). Leaves may also be
words of one common width `k` (e.g. `IRComposite(arr)` for a Spire `Array` of `UInt(k)`): they
are Lean `BitVec k`, and the node consumed as a bitvector renders as `packW k w <flat words>`.
"""
from __future__ import annotations

import itertools
from typing import Callable, Iterator, List, Sequence

from spire.expr import Bool, Concat, Const, Expr, HDLType, UInt, as_expr
from spire.visitor import expr_children
from spire.design_db.lean.structured.combinators import step_def, trace_term
from spire.design_db.lean.structured.symbolic import evaluate, to_list

Visit = Callable[[Expr], str]   # the bridge's leaf renderer (BitVec terms)
_fresh = itertools.count()      # lambda variables in emitted `map`s


def _node(p) -> Expr:
    """A part: nested Python lists and Spire `Array`s become `IRComposite`s; anything else is (coerced to) an
    `Expr`. Other composites (bundles, fixed-point numbers) have no list form and are refused."""
    from spire.composite.array import Array          # lazy: the composite package imports the expression core
    from spire.composite.base import HDLComposite
    if isinstance(p, Array):
        return IRComposite(p.to_nested_list())
    if isinstance(p, (list, tuple)):
        return IRComposite(p)
    if isinstance(p, HDLComposite):
        raise TypeError(f"IRComposite: a {type(p).__name__} element has no list form; use arrays of bit vectors")
    return p if isinstance(p, Expr) else as_expr(p)


def _children(x) -> list:
    """Concrete children of an accumulator: an aggregate's parts, a list itself, a single bit as `[bit]`."""
    if isinstance(x, (IRComposite, list, tuple)):
        return list(x)
    return [x]


def _leaf_lean(p: Expr, visit: Visit) -> str:
    t = visit(p)
    return f"({t}).getLsbD 0" if p.typ.width == 1 else t


def _list_type(depth: int, leaf: str = "Bool") -> str:
    inner = leaf if depth <= 1 else f"({_list_type(depth - 1, leaf)})"
    return inner if depth == 0 else f"List {inner}"


def _leaf_widths(x) -> set:
    """The widths of the leaves under a structured node (empty sub-arrays contribute none)."""
    if isinstance(x, IRComposite) and x.depth() > 0:
        return set().union(*(_leaf_widths(p) for p in x.parts)) if x.parts else set()
    return {x.typ.width}


def _leaf_width(x) -> int:
    """The common leaf width of a structured node: 1 for a bit array (also when it has no leaves), else `k`."""
    ws = _leaf_widths(x)
    return ws.pop() if len(ws) == 1 else 1


def _leaf_hdltype(x) -> HDLType:
    """The Spire type of the leaves under a structured node (`Bool` for one without leaves)."""
    if isinstance(x, IRComposite) and x.depth() > 0:
        return next((_leaf_hdltype(p) for p in x.parts if _leaf_widths(p)), Bool())
    return x.typ


def _shape(x) -> tuple:
    """A structured value's shape for the tracer: nesting depth and leaf type."""
    return (x.depth() if isinstance(x, IRComposite) else 0), _leaf_hdltype(x)


def _lean_type(x: Expr) -> str:
    """Lean type of a structured value or a leaf: nested `List …` for an aggregate, `Bool` for a bit,
    `BitVec k` for a word."""
    if isinstance(x, IRComposite) and x.depth() > 0:
        k = _leaf_width(x)
        return _list_type(x.depth(), "Bool" if k == 1 else f"(BitVec {k})")
    return "Bool" if x.typ.width == 1 else f"BitVec {x.typ.width}"


def _lean_value(x: Expr, visit: Visit) -> str:
    return x.lean(visit) if isinstance(x, IRComposite) else _leaf_lean(x, visit)


class IRComposite(Concat):
    """Ordered, possibly nested aggregate whose structure survives into the Lean bridge.

    To hardware it is a `Concat` (`parts[0]` = LSB). Indexing returns an `NDSlice` node, never a bit
    `Slice`. Empty sub-arrays are kept — they are structure — and skipped by `to_verilog`.
    """

    def __init__(self, parts: Sequence):
        self.parts: List[Expr] = [_node(p) for p in parts]
        Expr.__init__(self, HDLType(sum(p.typ.width for p in self.parts)))
        ws = set().union(*(_leaf_widths(p) for p in self.parts)) if self.parts else set()   # parts only: a
        if len(ws) > 1:                                                         # subclass may not be ready yet
            raise ValueError(f"IRComposite: leaves of different widths {sorted(ws)}; a Lean list needs one "
                             "element type")

    def __len__(self) -> int:
        return len(self.parts)

    def __iter__(self) -> Iterator[Expr]:
        return iter(self.parts)

    def __getitem__(self, key) -> "NDSlice":
        return NDSlice(self, key if isinstance(key, tuple) else (key,))

    def depth(self) -> int:
        """Nesting depth; 1 = a list of leaves (a scalar slice or fold is a leaf)."""
        return 1 + max((p.depth() for p in self.parts if isinstance(p, IRComposite)), default=0)

    def to_verilog(self) -> str:
        live = [p for p in self.parts if p.typ.width > 0]
        if not live:
            raise ValueError("cannot emit a zero-width aggregate")
        return "{" + ", ".join(p.to_verilog() for p in reversed(live)) + "}"

    def lean(self, visit: Visit) -> str:
        """This node as a (nested) Lean list."""
        return "[" + ", ".join(_lean_value(p, visit) for p in self.parts) + "]"

    def as_bitvec(self, visit: Visit) -> str:
        """This node consumed as a bitvector (adder operand, output port): `pack w <flat bools>`, or
        `packW k w <flat words>` for leaves of width `k`. Element 0 lands in the low bits, as in `Concat`."""
        flat = f"{self.lean(visit)}{'.flatten' * (self.depth() - 1)}"
        k = _leaf_width(self)
        return f"pack {self.typ.width} ({flat})" if k == 1 else f"packW {k} {self.typ.width} ({flat})"


class Iter(IRComposite):
    """A traced iteration — the base of `Fold` and `Scan`. `step` is traced once into a term (`self.term`); the
    parts, the hardware, are that term evaluated over the schedule, and the Lean model prints the same term as
    `stepAt<n>`. `init` and a structured `over` become `init<n> i` / `over<n> i`, and the node itself is
    `fold<n> i` / `scan<n> i` — all top-level defs a proof can name. In a design with registers a leaf may be a
    register (`s.<name>`), so there the bridge sets `binders` / `args` and the defs read `fold<n> s i`."""

    _ids = itertools.count()
    kind = ""        # "fold" | "scan"
    lean_fn = ""     # "foldl" | "scanl"
    binders, args = "(i : Inputs)", "i"   # sequential design (set by the bridge): "(s : State) (i : Inputs)", "s i"

    def __init__(self, step: Callable, init, over):
        self.step, self.init = step, _node(init)
        indices = not isinstance(over, IRComposite) and all(isinstance(k, int) for k in over)
        self.over = [int(k) for k in over] if indices else _node(over)
        elem = None if indices else (self.over.depth() - 1, _leaf_hdltype(self.over))
        self.term = trace_term(step, _shape(self.init), elem)   # traced once: hardware and Lean both use it
        accs, acc = [self.init], to_list(self.init)
        for x in (self.over if indices else [to_list(p) for p in self.over]):
            acc = evaluate(self.term, {"H": acc, "k": x})
            accs.append(acc)
        self.accs = [_node(a) for a in accs]
        super().__init__(self._parts())
        self.uid = next(Iter._ids)
        self.scalar = self.kind == "fold" and not isinstance(self.accs[-1], IRComposite)   # a single-bit result
        self.acc_type = _lean_type(self.init)
        self.elem_type = "Nat" if indices else (_lean_type(self.over.parts[0]) if len(self.over) else "Bool")

    def _parts(self) -> list:
        raise NotImplementedError

    @property
    def lean_name(self) -> str:
        return f"{self.kind}{self.uid}"

    @property
    def value_type(self) -> str:
        return self.acc_type

    def lean_defs(self, visit: Visit) -> List[str]:
        n, b, a = self.uid, self.binders, self.args
        defs = [step_def(self.term, name=f"stepAt{n}", acc_type=self.acc_type, elem_type=self.elem_type, binders=""),
                f"def init{n} {b} : {self.acc_type} :=\n  {_lean_value(self.init, visit)}"]
        if isinstance(self.over, IRComposite):
            defs.append(f"def over{n} {b} : List ({self.elem_type}) :=\n  {self.over.lean(visit)}")
            over = f"(over{n} {a})"
        else:
            over = f"([{', '.join(map(str, self.over))}] : List Nat)"
        defs.append(f"def {self.lean_name} {b} : {self.value_type} :=\n"
                    f"  {over}.{self.lean_fn} (fun acc k => stepAt{n} k acc) (init{n} {a})")
        return defs

    def depth(self) -> int:
        return 0 if self.scalar else super().depth()

    def lean(self, visit: Visit) -> str:
        return f"({self.lean_name} {self.args})"

    def as_bitvec(self, visit: Visit) -> str:
        return f"pack 1 ([{self.lean(visit)}])" if self.scalar else super().as_bitvec(visit)


class Fold(Iter):
    """`over.foldl step init` — the result is the final accumulator."""
    kind, lean_fn = "fold", "foldl"

    def _parts(self) -> list:
        return _children(self.accs[-1])


class Scan(Iter):
    """`over.scanl step init` — the result is every accumulator, `init` first (length `|over| + 1`);
    `scan[k]` is the accumulator after `k` steps."""
    kind, lean_fn = "scan", "scanl"

    def _parts(self) -> list:
        return self.accs

    @property
    def value_type(self) -> str:
        return f"List ({self.acc_type})"


class NDSlice(IRComposite):
    """`base[spec]`, numpy-style. An `int` selects and drops a dimension (out of range → the default,
    `[]` or a 0 bit, exactly Lean's `getD … default`); `:` keeps a dimension; `a:b` keeps a range."""

    def __init__(self, base: IRComposite, spec: Sequence):
        self.base, self.spec = base, tuple(spec)
        sel = _select(base, self.spec, base.depth(), _leaf_width(base))
        self.scalar = isinstance(sel, Expr) and not isinstance(sel, IRComposite)
        super().__init__([sel] if self.scalar else list(sel))

    def depth(self) -> int:
        return 0 if self.scalar else super().depth()

    def lean(self, visit: Visit) -> str:
        return _lean_spec(self.base.lean(visit), self.spec)

    def as_bitvec(self, visit: Visit) -> str:
        if not self.scalar:
            return super().as_bitvec(visit)
        return f"pack 1 ([{self.lean(visit)}])" if self.typ.width == 1 else self.lean(visit)


def _select(x, spec, d: int, k: int = 1):
    """Apply `spec` to the concrete structure `x` of depth `d` and leaf width `k`; mirrors the Lean
    `getD`/`map`/`drop`/`take`. An out-of-range leaf is the Lean `default`: a 0 bit, or the word `0#k`."""
    if isinstance(x, IRComposite):
        x = list(x)
    if not spec:
        return x
    s, rest = spec[0], spec[1:]
    if isinstance(s, slice):                                        # ':' or a:b — keeps the dimension
        return [_select(e, rest, d - 1, k) for e in x[s]]
    if 0 <= s < len(x):
        return _select(x[s], rest, d - 1, k)
    if d > 1:
        return _select([], rest, d - 1, k)                          # out of range → default
    return Const(0, Bool()) if k == 1 else Const(0, UInt(k))


def _lean_spec(t: str, spec) -> str:
    if not spec:
        return t
    s, rest = spec[0], spec[1:]
    if isinstance(s, slice):                        # ':' or a:b keeps the dimension: narrow, then map the rest
        a, b = s.start or 0, s.stop
        t = f"({t}.drop {a})" if a else t
        if b is not None:
            t = f"({t}.take {b - a})"
        if not rest:
            return t
        x = f"x{next(_fresh)}"
        return f"({t}.map (fun {x} => {_lean_spec(x, rest)}))"
    return _lean_spec(f"({t}.getD {s} default)", rest)   # an int drops the dimension


def iter_structured(roots) -> Iterator[IRComposite]:
    """Every structured node reachable from `roots`, following expression children *and* the structural
    links (`NDSlice.base`, `Iter.init`, a structured `Iter.over`) that `expr_children` does not know."""
    seen, stack = set(), list(roots)
    while stack:
        e = stack.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, IRComposite):
            yield e
            stack += [x for x in (getattr(e, "base", None), getattr(e, "init", None), getattr(e, "over", None))
                      if isinstance(x, IRComposite)]
        stack += expr_children(e)
