"""Shared layout metadata and scalar types."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self, overload

from spire.hdl_traits import Assignable

if TYPE_CHECKING:
    from spire.composite.record import Record
    from spire.expr import Signal


class HDLShape[T]:
    """Common base for scalar and structured metadata."""
    width: int

    if TYPE_CHECKING:
        # Record instances shadow field declarations with hardware of type T.
        @overload
        def __get__(self, instance: Record, owner: type | None = None) -> T: ...
        @overload
        def __get__(self, instance: object, owner: type | None = None) -> Self: ...
        def __get__(self, instance: object, owner: type | None = None) -> T | Self: ...

        def __set__(self, instance: object, value: T | Self) -> None: ...


@dataclass(frozen=True)
class HDLType(HDLShape["Signal"]):
    width: int
    signed: bool = False
    is_bool: bool = False

    def __post_init__(self):
        if self.is_bool:
            object.__setattr__(self, "width", 1)
        if self.width < 0:
            raise ValueError("Type width must be >= 0")

    def range_str(self) -> str:
        return "" if self.width == 1 else f"[{self.width-1}:0]"

    def decl_str(self) -> str:
        sign = "signed " if self.signed else ""
        rng = self.range_str()
        return f"{sign}{rng}".strip()


def Bool() -> HDLType:
    return HDLType(1, signed=False, is_bool=True)


def UInt(w: int) -> HDLType:
    return HDLType(w, signed=False, is_bool=False)


def SInt(w: int) -> HDLType:
    return HDLType(w, signed=True, is_bool=False)


class HDLCompositeType[T](HDLShape[T]):
    """A structured layout with a packed storage type.

    Every subclass defines ``value_class``, as an attribute or a property: the ``HDLComposite`` class that
    ``Wire(layout)`` and the other constructors build, through its ``from_layout(layout, port)``.
    """

    def to_hdl_type(self) -> HDLType:
        return UInt(self.width)


# Named Record classes and descriptors both declare hardware without allocating it.
type Shape[T: Assignable] = HDLShape[T] | type[T]
