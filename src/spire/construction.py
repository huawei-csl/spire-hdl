"""Build scalar and composite hardware from a descriptor.

Only structured construction needs the composite modules. Import them on that
path so the scalar expression layer can define its classes independently.
"""
from __future__ import annotations

from typing import cast

from spire.hdl_traits import Assignable
from spire.shape import HDLType, Shape
from spire.signal_name_inference import assigned_name, infer_signal_name_from_assignment


def build[T: Assignable](kind: str, typ: Shape[T], name: str | None = None) -> T:
    """Create fresh hardware for ``typ`` with signals of the given kind: a Signal for a scalar, else the composite that
    ``typ`` describes.

    A composite descriptor names its value class, so new composite types need no change here.
    """
    from spire import expr

    if isinstance(typ, HDLType):
        return cast(T, expr.Signal(typ, kind=kind, name=name))   # T is Signal; it infers its name when None

    from spire.composite.record import layout_of

    spec = layout_of(typ)
    value_class = getattr(spec, "value_class", None)
    if value_class is None:
        raise TypeError(f"Unsupported descriptor {type(spec).__name__}: it must define value_class, the HDLComposite "
                        f"class to build (see 'Define your own type' in docs/README_type_system.md)")

    def port(child: Shape, name: str | None = None):
        return build(kind, child, name)

    value = value_class.from_layout(spec, port)
    # The value is called after its name=, else its variable, else a generated name if its children need one.
    internal = (__file__, expr.__file__)
    prefix = name if name is not None else assigned_name("signal", *internal)
    if prefix is None and (stem := value._fallback_stem()) is not None:
        prefix = infer_signal_name_from_assignment(stem, "signal", *internal)
    value._name_port(name, prefix or "")
    return value
