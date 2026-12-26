"""Structured expressions retain array and schedule information alongside their unrolled hardware.

Every node is a Concat. A consumer can follow ordinary parts or inspect the original
structure, including index selections and the term that built a fold or scan.
"""
from __future__ import annotations

import itertools
from typing import Callable, Iterator, List, Sequence

from spire.expr import Bool, Concat, Const, Expr, HDLType, UInt, as_expr
from spire.visitor import expr_children
from spire.structured.combinators import trace_term
from spire.structured.symbolic import evaluate, to_list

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


class IRComposite(Concat):
    """Ordered, possibly nested aggregate whose structure is available alongside the packed bits.

    To hardware it is a `Concat` (`parts[0]` = LSB). Indexing returns an `NDSlice` node, never a bit
    `Slice`. Empty sub-arrays are kept — they are structure — and skipped during Verilog emission.
    """

    def __init__(self, parts: Sequence):
        self.parts: List[Expr] = [_node(p) for p in parts]
        Expr.__init__(self, HDLType(sum(p.typ.width for p in self.parts)))
        ws = set().union(*(_leaf_widths(p) for p in self.parts)) if self.parts else set()   # parts only: a
        if len(ws) > 1:                                                         # subclass may not be ready yet
            raise ValueError(f"IRComposite: leaves of different widths {sorted(ws)}; an array needs one "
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


class Iter(IRComposite):
    """Evaluate a single traced term for each entry in an index or data schedule."""

    _ids = itertools.count()
    kind = ""

    def __init__(self, step: Callable, init, over):
        self.step, self.init = step, _node(init)
        indices = not isinstance(over, IRComposite) and all(isinstance(k, int) for k in over)
        self.over = [int(k) for k in over] if indices else _node(over)
        elem = None if indices else (self.over.depth() - 1, _leaf_hdltype(self.over))
        self.term = trace_term(step, _shape(self.init), elem)
        accs, acc = [self.init], to_list(self.init)
        for x in (self.over if indices else [to_list(p) for p in self.over]):
            acc = evaluate(self.term, {"H": acc, "k": x})
            accs.append(acc)
        self.accs = [_node(a) for a in accs]
        super().__init__(self._parts())
        self.uid = next(Iter._ids)
        self.scalar = self.kind == "fold" and not isinstance(self.accs[-1], IRComposite)   # a single-bit result

    def _parts(self) -> list:
        raise NotImplementedError

    def depth(self) -> int:
        return 0 if self.scalar else super().depth()


class Fold(Iter):
    """`over.foldl step init` — the result is the final accumulator."""
    kind = "fold"

    def _parts(self) -> list:
        return _children(self.accs[-1])


class Scan(Iter):
    """`over.scanl step init` — the result is every accumulator, `init` first (length `|over| + 1`);
    `scan[k]` is the accumulator after `k` steps."""
    kind = "scan"

    def _parts(self) -> list:
        return self.accs


class NDSlice(IRComposite):
    """`base[spec]`, numpy-style. An `int` selects and drops a dimension (out of range → the default,
    `[]` or a 0 bit, depending on depth); `:` keeps a dimension; `a:b` keeps a range."""

    def __init__(self, base: IRComposite, spec: Sequence):
        self.base, self.spec = base, tuple(spec)
        sel = _select(base, self.spec, base.depth(), _leaf_width(base))
        self.scalar = isinstance(sel, Expr) and not isinstance(sel, IRComposite)
        super().__init__([sel] if self.scalar else list(sel))

    def depth(self) -> int:
        return 0 if self.scalar else super().depth()


def _select(x, spec, d: int, k: int = 1):
    """Select nested elements, using an empty list or a zero leaf outside the array."""
    if isinstance(x, IRComposite):
        x = x.parts[0] if d == 0 else list(x)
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


def iter_structured(roots) -> Iterator[IRComposite]:
    """Yield each structured node once, after its hardware and structural dependencies."""
    seen, stack = set(), [(root, False) for root in roots]
    while stack:
        e, emit = stack.pop()
        if emit:
            yield e
            continue
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, IRComposite):
            stack.append((e, True))
        # Unrolled parts can omit values used by the structured representation.
        if isinstance(e, NDSlice):
            stack.append((e.base, False))
        elif isinstance(e, Iter):
            stack.append((e.init, False))
            if isinstance(e.over, IRComposite):
                stack.append((e.over, False))
        stack.extend((child, False) for child in expr_children(e))
