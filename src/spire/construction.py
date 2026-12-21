"""Dispatch hardware constructors while keeping scalar signal classes intact.

Only structured construction needs the composite modules. Import them on that
path so the scalar expression layer can define its classes independently.
"""
from __future__ import annotations

from abc import ABCMeta
from typing import TYPE_CHECKING, overload

from spire.hdl_traits import Assignable
from spire.shape import HDLType, Shape
from spire.signal_name_inference import infer_signal_name_from_assignment

if TYPE_CHECKING:
    from spire.composite.base import HDLComposite
    from spire.composite.register import CompositeRegister
    from spire.expr import ExprLike, Register, Signal


def _build(port, spec, name):
    """Expand a descriptor with fresh leaves of the requested port kind."""
    from spire.composite.array import ArrayType
    from spire.composite.fixed_point import FixedPoint, FixedPointType
    from spire.composite.floating_point import FloatingPoint, FloatingPointType
    from spire.composite.record import layout_of

    spec = layout_of(spec)
    if isinstance(spec, FixedPointType):
        return FixedPoint(spec, bits=port(spec.to_hdl_type(), name=name))
    if isinstance(spec, FloatingPointType):
        return FloatingPoint(spec, bits=port(spec.to_hdl_type(), name=name))

    value_class = getattr(spec, "value_class", None)
    if value_class is None:
        raise TypeError(f"Unsupported descriptor {type(spec).__name__}")
    value = value_class.from_layout(spec, port)
    prefix = name or ""
    if isinstance(spec, ArrayType) and name is None:
        prefix = infer_signal_name_from_assignment("array", "signal", __file__)
    value._given_name = name
    value._assign_port_names(prefix)
    return value


class PortMeta(ABCMeta):
    """Input, Output and Wire share the same structural expansion."""

    @overload
    def __call__[S: Signal](cls: type[S], typ: HDLType, name: str | None = None) -> S: ...
    @overload
    def __call__[T: Assignable](cls, typ: Shape[T], name: str | None = None) -> T: ...

    def __call__(cls, typ, name=None):
        if isinstance(typ, HDLType):
            return super().__call__(typ, name=name)
        return _build(cls, typ, name)


class RegisterMeta(ABCMeta):
    """Composite registers store one packed word and expose a structured .value."""

    @overload
    def __call__(cls, typ: HDLType, init: ExprLike | None = None, name: str | None = None,
                 *, reset: bool = True) -> Register: ...
    @overload
    def __call__[T: HDLComposite](cls, typ: Shape[T], init: ExprLike | None = None,
                                  name: str | None = None, *, reset: bool = True) -> CompositeRegister[T]: ...

    def __call__(cls, typ, init=None, name=None, *, reset=True):
        if isinstance(typ, HDLType):
            return super().__call__(typ, init=init, name=name, reset=reset)
        from spire.composite.register import CompositeRegister

        if name is None:
            name = infer_signal_name_from_assignment("reg", "signal", __file__)
        return CompositeRegister(typ, init=init, name=name, reset=reset)
