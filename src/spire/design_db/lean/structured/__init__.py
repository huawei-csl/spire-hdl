"""Structured-IR bridge to Lean (`metadocuments/PHASE2_STRUCTURED_IR_PLAN.md`).

Preserves aggregate + `fold` structure through the Spire→Lean translation so the proof is algebraic
(Phase-1's `run_V` instantiated) instead of a whole-design SAT call. One authoritative Python `step`
yields both the netlist (by unrolling) and the Lean `stepAt` (by tracing).

    ir.py             `IRComposite` / `Fold` / `Scan` / `NDSlice` — Concat-subclass nodes that live in the graph
    combinators.py    the generic array vocabulary (`head`/`tail`/`cons`/`apply_at`/`take`/`drop`/`append`/`zip_with`) + tracer
    Structured.lean   the generic Lean module the emitted model imports (`applyAt`, `pack`)
"""
from spire.design_db.lean.structured.combinators import (add, append, apply_at, cons, drop, head, mul, sub, tail,
                                                          take, trace_step, zip_with)
from spire.design_db.lean.structured.ir import Fold, IRComposite, Iter, NDSlice, Scan

__all__ = ["IRComposite", "Fold", "Scan", "Iter", "NDSlice", "head", "tail", "cons", "apply_at", "take", "drop",
           "append", "zip_with", "add", "sub", "mul", "trace_step"]
