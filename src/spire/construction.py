"""Dispatch hardware constructors while keeping scalar signal classes intact.

Only structured construction needs the composite modules. Import them on that
path so the scalar expression layer can define its classes independently.
"""
from __future__ import annotations

from abc import ABCMeta
from typing import TYPE_CHECKING, overload

from spire.hdl_traits import Assignable
from spire.shape import HDLCompositeType, HDLShape, HDLType, Shape
from spire.signal_name_inference import infer_signal_name_from_assignment

if TYPE_CHECKING:
    from spire.composite.base import HDLComposite
    from spire.composite.record import Record
    from spire.composite.register import CompositeRegister
    from spire.expr import ExprLike, Register, Signal


def _build(port, spec, name):
    """Expand a class with its methods, or a descriptor with layout alone."""
    from spire.composite.array import Array, ArrayType
    from spire.composite.fixed_point import FixedPoint, FixedPointType
    from spire.composite.floating_point import FloatingPoint, FloatingPointType
    from spire.composite.record import CompositeRecord, Record, RecordType

    if isinstance(spec, FixedPointType):
        return FixedPoint(spec, bits=port(spec.to_hdl_type(), name=name))
    if isinstance(spec, FloatingPointType):
        return FloatingPoint(spec, bits=port(spec.to_hdl_type(), name=name))

    if isinstance(spec, type) and issubclass(spec, Record) and spec is not Record:
        value = spec(**{key: port(field) for key, field in spec._fields.items()})
    elif isinstance(spec, RecordType):
        value = CompositeRecord(spec, **{key: port(field) for key, field in spec.fields.items()})
    elif isinstance(spec, ArrayType):
        value = Array([port(spec.element) for _ in range(spec.length)], _layout=spec)
    else:
        raise TypeError(f"Expected an HDLType, composite descriptor or Record class, got {type(spec).__name__}. "
                        "Pass a declaration such as Packet or UInt(8).")

    if name is not None:
        value._given_name = name
        value._assign_port_names(name)
    elif isinstance(spec, ArrayType):
        # All elements otherwise see the same assignment in the caller.
        value._assign_port_names(infer_signal_name_from_assignment("array", "signal", __file__))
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
    def __call__[R: Record](cls, typ: type[R], init: ExprLike | None = None, name: str | None = None,
                            *, reset: bool = True) -> CompositeRegister[R]: ...
    @overload
    def __call__[T: HDLComposite](cls, typ: HDLCompositeType[T], init: ExprLike | None = None,
                                  name: str | None = None, *, reset: bool = True) -> CompositeRegister[T]: ...

    def __call__(cls, typ, init=None, name=None, *, reset=True):
        if isinstance(typ, HDLType):
            return super().__call__(typ, init=init, name=name, reset=reset)
        from spire.composite.register import CompositeRegister

        if name is None:
            name = infer_signal_name_from_assignment("reg", "signal", __file__)
        return CompositeRegister(typ, init=init, name=name, reset=reset)
