from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from spire.composite.base import HDLComposite
from spire.composite.record import _check_value
from spire.expr import Const, Expr
from spire.hdl_traits import HDLValue
from spire.shape import HDLCompositeType, HDLShape, HDLType, Shape, layout_of


@dataclass(frozen=True, init=False)
class ArrayType(HDLCompositeType["Array"]):
    """Dimensions run from outermost to innermost. Index zero packs first."""

    element: HDLShape
    length: int
    value_class: type[Array]

    def __init__(self, element: Shape, length: int, *dimensions: int, _value_class: type[Array] | None = None):
        if type(length) is not int or length < 1:
            raise ValueError("Each ArrayType dimension must be a positive integer")
        # Keep one representation: ArrayType(T, m, n) is ArrayType(ArrayType(T, n), m).
        layout = ArrayType(element, *dimensions) if dimensions else layout_of(element)
        object.__setattr__(self, "value_class", _value_class or Array)
        object.__setattr__(self, "element", layout)
        object.__setattr__(self, "length", length)
        object.__setattr__(self, "width", length * layout.width)

    @property
    def shape(self) -> tuple[int, ...]:
        inner = self.element.shape if isinstance(self.element, ArrayType) else ()
        return (self.length, *inner)

    @property
    def ndim(self) -> int:
        return len(self.shape)


ArrayElem = Expr | HDLComposite


class Array(HDLComposite[ArrayType]):
    """A nonempty, rectangular array of values with a common element type."""

    def __init__(self, values: Sequence[ArrayElem]):
        if not values:
            raise ValueError("Array requires at least one element")
        first = values[0]
        if not isinstance(first, HDLValue):
            raise TypeError("Array requires typed HDL values. Use Const(value, typ) for literals.")
        element = first.typ
        super().__init__(ArrayType(element, len(values), _value_class=type(self)))
        self._elems = [_check_value(f"Array[{i}]", element, v) for i, v in enumerate(values)]

    @classmethod
    def from_layout(cls, layout: ArrayType, port) -> Array:
        value = cls._allocate(layout)
        value._elems = [port(layout.element) for _ in range(layout.length)]
        return value

    def __len__(self) -> int:
        return len(self._elems)

    def __iter__(self) -> Iterator[ArrayElem]:
        return iter(self._elems)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.typ.shape

    @property
    def ndim(self) -> int:
        return self.typ.ndim

    def _subarray(self, index: int) -> Array:
        child = self._elems[index]
        if not isinstance(child, Array):
            raise TypeError(f"Too many indices: expected an Array, got {type(child).__name__}")
        return child

    def __getitem__(self, key) -> ArrayElem:
        """Integers select elements, slices retain axes, e.g. a[:, 1, 2:]."""
        keys = key if isinstance(key, tuple) else (key,)
        if not keys:
            return self
        if any(not isinstance(k, (int, slice)) for k in keys):
            from spire.structured.generate_for import active_block
            if block := active_block():
                return block.select(self, keys)
        index, rest = keys[0], keys[1:]
        if isinstance(index, int):
            return self._subarray(index)[rest] if rest else self._elems[index]
        if isinstance(index, slice):
            selected = range(len(self))[index]
            return Array([self[i, *rest] for i in selected])
        raise TypeError(f"Unsupported index type at this axis: {type(index)}")

    def __setitem__(self, key, value) -> None:
        """Replace entries in the original array, including strided and mixed slices."""
        keys = key if isinstance(key, tuple) else (key,)
        if any(not isinstance(k, (int, slice)) for k in keys):
            from spire.structured.generate_for import active_block
            if block := active_block():
                return block.writeback(self, value)
        # Validate the entire selection and snapshot overlapping sources before writing.
        updates = list(self._updates(keys or (slice(None),), value))
        for parent, index, item in updates:
            parent._elems[index] = item

    def _updates(self, keys: tuple, value) -> Iterator[tuple[Array, int, ArrayElem]]:
        index, rest = keys[0], keys[1:]
        if isinstance(index, slice):
            selected = range(len(self))[index]
            if not isinstance(value, (Array, list, tuple)):
                raise TypeError("Array slice assignment requires an Array, list or tuple")
            if len(value) != len(selected):
                raise ValueError(f"Array slice selects {len(selected)} elements, got {len(value)}")
            for i, item in zip(selected, value, strict=True):
                yield from self._updates((i, *rest), item)
        elif not isinstance(index, int):
            raise TypeError(f"Unsupported index type at this axis: {type(index)}")
        elif rest:
            yield from self._subarray(index)._updates(rest, value)
        elif self._elems[index] is not value:
            # Python writes the result of <<= and @= back to the index. Those
            # operations already drove the original hardware in place.
            element = self.typ.element
            if isinstance(value, int) and isinstance(element, HDLType):
                value = Const(value, element)
            yield self, index, _check_value(f"Array[{index}]", element, value)

    def to_list_first_level(self) -> list[HDLValue]:
        return list(self._elems)

    def to_nested_list(self) -> list:
        """The elements as nested Python lists, `[[...], [...]]` for a 2-D array: nested Arrays become lists, every
        other element (a leaf Expr or another composite) is kept as it is."""
        return [e.to_nested_list() if isinstance(e, Array) else e for e in self._elems]

    def __repr__(self) -> str:
        return f"Array(len={len(self)}, width={self.width})"
