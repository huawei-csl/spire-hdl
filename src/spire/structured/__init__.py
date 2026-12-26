"""Structured arrays and traced iterations for Spire circuits."""
from spire.structured.combinators import append, apply_at, cons, drop, head, tail, take, zip_with
from spire.structured.generate import Generate
from spire.structured.generate_for import GenerateFor
from spire.structured.ir import Fold, IRComposite, Iter, NDSlice, Scan

__all__ = ["Generate", "GenerateFor", "IRComposite", "Fold", "Scan", "Iter", "NDSlice", "head", "tail", "cons",
           "apply_at", "take", "drop", "append", "zip_with"]
