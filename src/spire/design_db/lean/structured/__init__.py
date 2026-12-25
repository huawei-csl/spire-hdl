"""Structured IR translation to Lean.

Preserves aggregate + `fold` structure through the Spire→Lean translation so the proof is algebraic
(Phase-1's `run_V` instantiated) instead of a whole-design SAT call. One authoritative Python `step`
yields both the IR (by unrolling) and the Lean `stepAt` (by tracing).

    ir.py             `IRComposite` / `Fold` / `Scan` / `NDSlice` — Concat-subclass nodes that live in the graph
    combinators.py    the generic array vocabulary (`head`/`tail`/`cons`/`apply_at`/`take`/`drop`/`append`/`zip_with`) + tracer
    Structured.lean   the generic Lean module the emitted model imports (`applyAt`, `pack`)
"""
from spire.design_db.lean.structured.combinators import (append, apply_at, cons, drop, head, tail, take,
                                                          zip_with)
from spire.design_db.lean.structured.ir import Fold, IRComposite, Iter, NDSlice, Scan

def trace_step(step, **kwargs):
    from spire.design_db.lean.render import trace_step as render
    return render(step, **kwargs)


__all__ = ["IRComposite", "Fold", "Scan", "Iter", "NDSlice", "head", "tail", "cons", "apply_at", "take", "drop",
           "append", "zip_with", "trace_step"]
