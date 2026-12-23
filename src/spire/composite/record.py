from __future__ import annotations

from abc import ABCMeta
from dataclasses import dataclass, fields, is_dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Self, overload

from spire.composite.base import HDLComposite
from spire.expr import Expr
from spire.hdl_traits import HDLValue
from spire.shape import HDLCompositeType, HDLShape, Shape


def layout_of(spec: Shape) -> HDLShape:
    """Resolve a declared type without allocating hardware."""
    if isinstance(spec, HDLShape):
        return spec
    if isinstance(spec, type) and issubclass(spec, Record) and spec is not Record:
        return spec.type()
    raise TypeError(f"Expected an HDLShape (HDLType or composite descriptor) or Record class, got {type(spec).__name__}")


def _check_value(name: str, expected: HDLShape, value: object) -> Expr | HDLComposite:
    if not isinstance(value, (Expr, HDLComposite)) or value.typ != expected:
        raise TypeError(f"{name} does not match its declared type {expected!r}")
    return value


class CompositeRecord(HDLComposite["RecordType[Any]"]):
    """Group existing hardware without changing its names or directions."""

    @property
    def typ(self) -> RecordType[Self]:
        return self._layout

    def __init__(self, /, **values: object) -> None:
        for name in values:
            if name.startswith("_") or hasattr(CompositeRecord, name):
                raise ValueError(f"Invalid or reserved record field {name!r}")
        self._infer_layout(values)
        for key, value in values.items():
            setattr(self, key, value)

    def __post_init__(self) -> None:
        # Dataclass constructors assign their own fields.
        assert is_dataclass(self)
        self._infer_layout({f.name: getattr(self, f.name) for f in fields(self)})

    def _infer_layout(self, values: Mapping[str, object]) -> None:
        layouts = {k: v.typ for k, v in values.items() if isinstance(v, HDLValue)}
        super().__init__(RecordType(_value_class=type(self), **layouts))

    @classmethod
    def from_layout(cls, layout: RecordType[Self], port) -> Self:
        # Subclass constructors may take dimensions or build directed IO. Rebuild
        # only the declared fields, with the direction requested by the caller.
        value = cls._allocate(layout)
        for key, field in layout.fields.items():
            setattr(value, key, port(field))
        return value

    def __setattr__(self, name: str, value: object) -> None:
        layout = vars(self).get("_layout")
        if layout is not None and name in layout.fields:
            _check_value(name, layout.fields[name], value)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if name in self.typ.fields:
            raise AttributeError(f"Cannot delete record field {name!r}")
        super().__delattr__(name)

    def _auto_name_stem(self) -> None:
        return None   # the fields of an unnamed record keep their own names

    def _named_children(self) -> list[tuple[str, HDLValue]]:
        return [(key, getattr(self, key)) for key in self.typ.fields]

    def to_list_first_level(self) -> list[HDLValue]:
        return [getattr(self, key) for key in self.typ.fields]


@dataclass(frozen=True, init=False, eq=False)
class RecordType[R: CompositeRecord](HDLCompositeType[R]):
    """Ordered layout and the class to use when creating a fresh value."""

    fields: Mapping[str, HDLShape]
    value_class: type[R]

    def __init__(self, *, _value_class: type[R] = CompositeRecord, **fields: Shape):
        if not fields:
            raise ValueError("A RecordType needs at least one field")
        for name in fields:
            if not name.isidentifier() or name.startswith("_") or hasattr(CompositeRecord, name):
                raise ValueError(f"Invalid or reserved record field {name!r}")
        layouts = {name: layout_of(spec) for name, spec in fields.items()}
        object.__setattr__(self, "fields", MappingProxyType(layouts))
        object.__setattr__(self, "value_class", _value_class)
        object.__setattr__(self, "width", sum(field.width for field in layouts.values()))

    def __eq__(self, other: object) -> bool:
        # Mapping equality alone ignores packing order.
        return self is other or (
            isinstance(other, RecordType)
            and self.value_class is other.value_class
            and tuple(self.fields.items()) == tuple(other.fields.items())
        )


class _RecordMeta(ABCMeta):
    if TYPE_CHECKING:
        # A nested declaration (header = Header) becomes a Header on instances.
        @overload
        def __get__[R](cls: type[R], instance: Record, owner: type | None = None) -> R: ...
        @overload
        def __get__[R](cls: type[R], instance: object, owner: type | None = None) -> type[R]: ...
        def __get__(cls: type, instance, owner=None) -> Any: ...


class Record(CompositeRecord, metaclass=_RecordMeta):
    """A named declaration. Each instance shares its class's descriptor."""

    _declaration: RecordType[Self]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        fields = {}
        for base in cls.__bases__:
            if issubclass(base, Record) and base is not Record:
                fields.update(base.type().fields)
        for name, value in vars(cls).items():
            if isinstance(value, HDLValue):
                raise TypeError(f"{cls.__name__}.{name} must be a shape, e.g. UInt(8) instead of Wire(UInt(8))")
            if isinstance(value, HDLShape) or (isinstance(value, type) and issubclass(value, Record)):
                if hasattr(Record, name):
                    raise ValueError(f"Reserved record field {name!r}")
                fields[name] = value
            elif name in fields:
                raise TypeError(f"Cannot replace inherited field {name!r} with a non-shape")
        cls._declaration = RecordType(_value_class=cls, **fields)

    @classmethod
    def type(cls) -> RecordType[Self]:
        """Return the shared layout declared by this record class."""
        return cls._declaration

    def __init__(self, **values):
        if not values:
            raise TypeError(f"Use Wire({type(self).__name__}) to create a record of wires")
        layout = type(self).type()
        if values.keys() != layout.fields.keys():
            raise TypeError(f"{type(self).__name__} requires a hardware value for each declared field")
        HDLComposite.__init__(self, layout)
        for name, value in values.items():
            setattr(self, name, value)


# IO normalization — lives here (the composite layer) so the dependency points one way:
# ir.py / component.py import these downward instead of importing the composite inside a
# function body. ``_to_composite`` references CompositeRecord directly (same module, no import).
def _to_composite(obj: Any) -> "CompositeRecord":
    """Convert any IO container into a CompositeRecord for uniform handling.

    Accepts an existing composite (returned as-is), a ``@dataclass``, a namedtuple, a plain dict,
    or a plain object with ``__dict__``. Single IO-normalization point behind ``Component.get_ios()``.
    """
    if isinstance(obj, CompositeRecord):  # already a composite — no conversion needed
        return obj
    if is_dataclass(obj):  # @dataclass IO
        pairs = [(f.name, getattr(obj, f.name)) for f in fields(obj)]
    elif hasattr(obj, "_fields"):  # namedtuple IO
        pairs = [(n, getattr(obj, n)) for n in obj._fields]
    elif isinstance(obj, dict):  # plain dict IO
        pairs = list(obj.items())
    else:  # plain object with __dict__
        pairs = list(vars(obj).items())
    io = CompositeRecord(**dict(pairs))
    io._assign_port_names()
    return io


def iter_values(obj: Any) -> Iterable[Any]:
    """Flatten an IO container (dataclass, namedtuple, dict, or HDLComposite) into leaf Signals."""
    return _to_composite(obj).to_list()
