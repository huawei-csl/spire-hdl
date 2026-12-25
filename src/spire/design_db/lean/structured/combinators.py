"""Compatibility imports for step combinators and Lean rendering."""
from spire.structured.combinators import append, apply_at, cons, drop, head, tail, take, trace_term, zip_with
from spire.design_db.lean.render import step_def, trace_step
from spire.design_db.lean.bridge import STRUCTURED_LEAN

__all__ = ["append", "apply_at", "cons", "drop", "head", "tail", "take", "trace_term", "zip_with",
           "step_def", "trace_step", "structured_lean", "STRUCTURED_LEAN"]


def structured_lean() -> str:
    return STRUCTURED_LEAN.read_text()
