"""Compatibility imports. Use spire.structured for hardware construction."""
from spire.structured import (Fold, IRComposite, Iter, NDSlice, Scan, append, apply_at, cons, drop,
                              head, tail, take, zip_with)
from spire.backends.lean.structured import trace_step

__all__ = ["IRComposite", "Fold", "Scan", "Iter", "NDSlice", "head", "tail", "cons", "apply_at", "take", "drop",
           "append", "zip_with", "trace_step"]
