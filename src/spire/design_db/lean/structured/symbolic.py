"""Compatibility imports for traced terms."""
from spire.structured.symbolic import StepError, SymLeaf, Term, as_term, evaluate, to_list, var
from spire.backends.lean.structured import lean

__all__ = ["StepError", "SymLeaf", "Term", "as_term", "evaluate", "to_list", "var", "lean"]
