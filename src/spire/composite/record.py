from __future__ import annotations

from abc import ABCMeta
from dataclasses import dataclass, fields, is_dataclass, make_dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Iterable, List, Mapping, Tuple, overload

from spire.composite.base import HDLComposite
from spire.expr import Expr
from spire.hdl_traits import BitSerializable
from spire.shape import HDLCompositeType, HDLShape, Shape


def layout_of(spec: Shape) -> HDLShape:
    """Resolve a declared type without allocating hardware."""
    if isinstance(spec, HDLShape):
        return spec
    if isinstance(spec, type) and issubclass(spec, Record) and spec is not Record:
        return spec.type()
    raise TypeError(f"Expected an HDLShape or Record class, got {type(spec).__name__}")


def _check_field(name: str) -> None:
    if not name.isidentifier() or name.startswith("_") or hasattr(CompositeRecord, name):
        raise ValueError(f"Invalid or reserved record field {name!r}")


def _check_value(name: str, spec: Shape, value: object) -> None:
    """A child of a declared layout must keep that layout after construction."""
    if isinstance(spec, type) and not isinstance(value, spec):
        raise TypeError(f"{name} requires a {spec.__name__} value")
    if isinstance(value, HDLComposite) and value._layout is None:
        raise TypeError(f"{name} requires a declared layout, use Wire() with the field's type")
    if not isinstance(value, (Expr, HDLComposite)) or value.typ != layout_of(spec):
        raise TypeError(f"{name} does not match its declared type {spec!r}")


@dataclass(frozen=True, init=False, eq=False)
class RecordType(HDLCompositeType["CompositeRecord"]):
    """An ordered layout. The first field occupies the low bits."""

    fields: Mapping[str, Shape]

    def __init__(self, **fields: Shape):
        if not fields:
            raise ValueError("A RecordType needs at least one field")
        for name in fields:
            _check_field(name)
        object.__setattr__(self, "fields", MappingProxyType(fields))
        object.__setattr__(self, "width", sum(layout_of(field).width for field in fields.values()))

    def __eq__(self, other: object) -> bool:
        # Mapping equality ignores order, but swapping fields changes the packed word.
        if self is other:
            return True
        return isinstance(other, RecordType) and tuple(self.fields.items()) == tuple(other.fields.items())


class CompositeRecord(HDLComposite[RecordType]):
    """Group hardware by field name. Only constructor fields participate in packing.

    A value made from a RecordType retains that descriptor. A dynamic group such
    as IORecord(a=Input(UInt(4)), b=Output(Bool())) derives its layout on demand.
    """

    # Named records share declarations on the class. Anonymous records use
    # the descriptor's own fields. Dynamic groups only need the ordered names.
    _fields: Mapping[str, Shape] = MappingProxyType({})
    _field_names: tuple[str, ...]

    def __init__(self, layout: RecordType | None = None, /, **field_values: object) -> None:
        if layout is not None:
            self._layout = layout
            self._fields = layout.fields
        if not self._fields:
            for name in field_values:
                _check_field(name)
            self._field_names = tuple(k for k, v in field_values.items() if isinstance(v, BitSerializable))
        elif field_values.keys() != self._fields.keys():
            raise TypeError(f"{type(self).__name__} requires a hardware value for each declared field")
        for name, value in field_values.items():
            setattr(self, name, value)
        self._assign_port_names()

    def __setattr__(self, name: str, value: object) -> None:
        if name in self._fields:
            _check_value(name, self._fields[name], value)
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        # A dataclass-generated constructor bypasses CompositeRecord.__init__.
        assert is_dataclass(self)
        self._field_names = tuple(f.name for f in fields(self) if isinstance(getattr(self, f.name), BitSerializable))

    @property
    def typ(self) -> RecordType | None:
        if self._layout is not None:
            return self._layout
        shapes = {}
        for name, value in self._named_children():
            if not isinstance(value, (Expr, HDLComposite)) or (shape := value.typ) is None:
                return None
            shapes[name] = shape
        return RecordType(**shapes) if shapes else None

    def _named_children(self) -> List[Tuple[str, BitSerializable]]:
        names = self._fields or self._field_names
        return [(name, getattr(self, name)) for name in names]

    def to_list_first_level(self) -> List[BitSerializable]:
        return [value for _, value in self._named_children()]

    def _clone_attrs(self):
        return self._named_children()


class _RecordMeta(ABCMeta):
    if TYPE_CHECKING:
        # A nested declaration (header = Header) becomes a Header on instances.
        @overload
        def __get__[R](cls: type[R], instance: None, owner: type) -> type[R]: ...
        @overload
        def __get__[R](cls: type[R], instance: Record, owner: type | None = None) -> R: ...
        def __get__(cls: type, instance, owner=None) -> Any: ...


class Record(CompositeRecord, metaclass=_RecordMeta):
    """Declare layouts and methods together. Packet.type() returns only the layout."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        fields = {}
        for base in cls.__bases__:
            if issubclass(base, Record) and base is not Record:
                fields.update(base._fields)
        for name, value in vars(cls).items():
            if isinstance(value, BitSerializable):
                raise TypeError(f"{cls.__name__}.{name} must be a shape, e.g. UInt(8) instead of Wire(UInt(8))")
            if isinstance(value, HDLShape) or (isinstance(value, type) and issubclass(value, Record)):
                if hasattr(Record, name):
                    raise ValueError(f"Reserved record field {name!r}")
                fields[name] = value
            elif name in fields:
                raise TypeError(f"Cannot replace inherited field {name!r} with a non-shape")
        # The class retains nested record methods. Layouts contain only descriptors.
        cls._fields = MappingProxyType(fields)
        cls._layout = RecordType(**{
            name: layout_of(field) for name, field in fields.items()
        })

    @classmethod
    def type(cls, **overrides: Shape) -> RecordType:
        """Return the structural layout, optionally specializing existing fields."""
        assert cls._layout is not None
        if not overrides:
            return cls._layout
        fields = cls._layout.fields
        unknown = overrides.keys() - fields.keys()
        if unknown:
            raise TypeError(f"Unknown fields for {cls.__name__}: {sorted(unknown)}")
        return RecordType(**{**fields, **overrides})

    def __init__(self, **values):
        if not values:
            raise TypeError(f"Use Wire({type(self).__name__}) to create a record of wires")
        super().__init__(**values)

    @property
    def typ(self) -> RecordType:
        return type(self).type()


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
    # init=False so CompositeRecord.__init__ runs (field-key → port naming); eq=False so no dataclass __eq__
    # is generated (it would compare Signals, i.e. build hardware).
    DynIO = make_dataclass("DynIO", [(n, type(v)) for n, v in pairs], bases=(CompositeRecord,), init=False, eq=False)
    return DynIO(**{n: v for n, v in pairs})


def iter_values(obj: Any) -> Iterable[Any]:
    """Flatten an IO container (dataclass, namedtuple, dict, or HDLComposite) into leaf Signals."""
    return _to_composite(obj).to_list()
