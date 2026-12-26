"""Typed hardware values and the separate capability to accept assignments."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spire.expr import Expr, ExprLike
    from spire.shape import HDLShape


class HDLValue[Layout: HDLShape](ABC):
    """A typed hardware value with an ordered list of bit leaves."""

    def __init__(self, typ: Layout):
        self._layout = typ

    @property
    def typ(self) -> Layout:
        return self._layout

    @abstractmethod
    def to_list(self) -> list[Expr]:
        """Ordered Expr leaves (a single-element list for a leaf)."""
        ...

    @property
    def width(self) -> int:
        return self.typ.width

    def to_bits(self) -> Expr:
        from spire.expr import Concat  # lazy: expr.py imports this module
        parts = self.to_list()
        if not parts:
            raise ValueError(f"{type(self).__name__}.to_list() returned no leaves")
        return parts[0] if len(parts) == 1 else Concat(parts)


# Assignment accepts a hardware value or a literal.
HDLValueLike = HDLValue | int | bool


class Assignable(ABC):
    """Write side: anything that can be the target of ``<<=`` / driven.

    A ``Signal`` is Assignable; a ``Const`` / ``Op2`` is *not* (it is a value, not a
    storage location). A composite is Assignable iff its leaves are. ``__ilshift__`` is
    written once here in terms of the ``assign()`` primitive.
    """

    @abstractmethod
    def assign(self, rhs: HDLValueLike) -> None:
        ...

    def _set_reset(self, init: ExprLike | None, reset: bool) -> None:
        """Configure the reset of a value created by ``Register``."""
        raise TypeError(f"{type(self).__name__} cannot be used as a register")

    def __ilshift__(self, rhs: HDLValueLike):
        self.assign(rhs)
        return self
