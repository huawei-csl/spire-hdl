"""Compatibility imports for step combinators and Lean rendering."""
from spire.structured.combinators import append, apply_at, cons, drop, head, tail, take, trace_term, zip_with
from spire.backends.lean.structured import step_def, trace_step
from spire.backends.lean.project import STRUCTURED_LEAN

__all__ = ["append", "apply_at", "cons", "drop", "head", "tail", "take", "trace_term", "zip_with",
           "step_def", "trace_step", "structured_lean", "STRUCTURED_LEAN"]


def structured_lean() -> str:
    return STRUCTURED_LEAN.read_text()
