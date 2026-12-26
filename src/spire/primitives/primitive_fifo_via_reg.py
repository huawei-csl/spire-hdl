"""``FIFOPrimitive_via_reg`` — register-bank synchronous FIFO (legacy reference).

Original ``FIFOPrimitive`` implementation: storage is an inline per-cell
``Register`` bank + mux tree (O(depth) sim). The primary ``FIFOPrimitive``
(in ``primitive_fifo.py``) now backs storage with the core's O(1) ``_MemoryArray``;
this variant is kept for comparison / fallback. The synthesisable Verilog is
behaviourally equivalent but NOT identical: here the memory write sits in the
``posedge clk or posedge rst`` block, which flattens the array to flip-flops
(no BRAM inference); the primary variant emits the split clock-only idiom.

Semantics (one-cycle read latency, *not* first-word-fallthrough) — see
``primitive_fifo.py`` for the full description.
"""

from __future__ import annotations

from spire.construction import Register
from spire.expr import Expr, Signal, UInt, mux
from spire.primitives.primitive_fifo import FIFOPrimitive


class FIFOPrimitive_via_reg(FIFOPrimitive):
    """Register-bank sync FIFO (O(depth) sim). Same IO as FIFOPrimitive."""

    _register_bank = True

    def _storage(self, wr_ptr: Signal, rd_ptr: Signal, do_push: Signal) -> Expr:
        cells = [Register(UInt(self._elem_w), init=0, name=f"fcell_{i}") for i in range(self._depth)]
        data = cells[0]
        for i, cell in enumerate(cells):
            cell <<= mux(do_push & (wr_ptr == i), self.io.din, cell)
            if i:
                data = mux(rd_ptr == i, cell, data)
        return data
