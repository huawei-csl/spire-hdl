"""Construct scalar signals and expand composite descriptors into hardware."""
from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Generic, TypeVar, cast

from spire.expr import ExprLike, Signal
from spire.hdl_traits import Assignable
from spire.shape import HDLType, Shape, layout_of
from spire.signal_name_inference import resolve_name

if TYPE_CHECKING:
    from spire.composite.base import HDLComposite


def _allocate(kind: str, typ: Shape, name: str | None = None) -> Signal | HDLComposite:
    """Allocate the tree with local names only. The root supplies the full paths."""
    spec = layout_of(typ)
    if isinstance(spec, HDLType):
        return Signal(spec, kind=kind, name=name, _infer_name=False)

    value_class = getattr(spec, "value_class", None)
    if value_class is None:
        raise TypeError(f"Unsupported descriptor {type(spec).__name__}: it must define value_class, the HDLComposite "
                        f"class to build (see 'Define your own type' in docs/README_type_system.md)")
    value = value_class.from_layout(spec, partial(_allocate, kind))
    value._given_name = name
    return value


def build[T: Assignable](kind: str, typ: Shape[T], name: str | None = None) -> T:
    """Only the root infers a name and names its descendants."""
    value = _allocate(kind, typ, name)
    root = resolve_name(name, kind, __file__)
    if isinstance(value, Signal):
        value.name = root
    else:
        value._assign_port_names(root)
    return cast(T, value)


# Once Python 3.13 is the minimum, drop this block and write `class _Port[T: Assignable = Signal]:`, and the same for
# Wire, Input, Output and Register. Python 3.12 has no type parameter defaults, so only the type checker sees this one.
if TYPE_CHECKING:
    from typing_extensions import TypeVar as _TypeVar
    T = _TypeVar("T", bound=Assignable, default=Signal)   # `Input` alone means `Input[Signal]`
else:
    T = TypeVar("T")


class _Port(Generic[T]):
    """Base of Wire, Input, Output and Register, with two uses (check a kind with ``signal.kind``, not ``isinstance``):
    - create hardware: ``Input(UInt(8))`` returns a Signal, ``Input(Packet)`` a Packet
    - annotate a record field: ``rx: Input[Packet]`` holds a Packet, ``en: Input`` a Signal"""
    _kind: str

    # Returns the hardware value, not an instance of cls, so Python never runs __init__.
    def __new__(cls, typ: Shape[T], name: str | None = None) -> T:
        return build(cls._kind, typ, name)

    if TYPE_CHECKING:
        # Reading or assigning an annotated field uses the hardware type T, as for the fields of a Record.
        def __get__(self, instance: object, owner: type | None = None) -> T: ...
        def __set__(self, instance: object, value: T) -> None: ...


class Wire(_Port[T]):
    """An internal combinational signal, or a composite made of them."""
    _kind = "wire"


class Input(_Port[T]):
    """An input port, or a composite made of them."""
    _kind = "input"


class Output(_Port[T]):
    """An output port, or a composite made of them."""
    _kind = "output"


class Register(_Port[T]):
    """A clocked register, or a composite made of them. Reset loads `init` (default 0; one packed constant for a
    composite). With `reset=False` the reset does not touch it: a cheaper flop whose value after reset is unknown, so
    the design must write it before using it (no `init`). CompositeRegister stores a composite in one packed word."""
    _kind = "reg"

    def __new__(cls, typ: Shape[T], init: ExprLike | None = None, name: str | None = None, *, reset: bool = True) -> T:
        value: T = build(cls._kind, typ, name)   # a Signal, or the composite typ describes
        value._set_reset(init, reset)
        return value
