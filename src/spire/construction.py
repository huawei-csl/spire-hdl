"""Build scalar and composite hardware from a descriptor.

Only structured construction needs the composite modules. Import them on that
path so the scalar expression layer can define its classes independently.
"""
from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, cast

from spire.hdl_traits import Assignable
from spire.shape import HDLType, Shape
from spire.signal_name_inference import resolve_name

if TYPE_CHECKING:
    from spire.composite.base import HDLComposite
    from spire.expr import Signal


def allocate_port(kind: str, typ: Shape, name: str | None = None) -> Signal | HDLComposite:
    """Allocate a child port. Its enclosing composite or interface supplies the full path."""
    from spire.expr import Signal

    if isinstance(typ, HDLType):
        return Signal(typ, kind=kind, name=name, _infer_name=False)
    return allocate_composite(kind, typ, name)


def allocate_composite(kind: str, typ: Shape, name: str | None = None) -> HDLComposite:
    """Build fresh children with local names only. The caller supplies the root path."""
    from spire.composite.record import layout_of

    spec = layout_of(typ)
    value_class = getattr(spec, "value_class", None)
    if value_class is None:
        raise TypeError(f"Unsupported descriptor {type(spec).__name__}: it must define value_class, the HDLComposite "
                        f"class to build (see 'Define your own type' in docs/README_type_system.md)")
    value = value_class.from_layout(spec, partial(allocate_port, kind))
    value._given_name = name
    return value


def build[T: Assignable](kind: str, typ: Shape[T], name: str | None = None) -> T:
    """Allocate the tree first. Only the root infers a name and names its descendants."""
    from spire import expr

    if isinstance(typ, HDLType):
        return cast(T, expr.Signal(typ, kind=kind, name=name))

    from spire.composite.record import CompositeRecord

    value = allocate_composite(kind, typ, name)
    stem = "" if isinstance(value, CompositeRecord) else kind
    value._assign_port_names(resolve_name(name, stem, __file__, expr.__file__))
    return cast(T, value)
