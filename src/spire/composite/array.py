from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from spire.composite.base import HDLComposite
from spire.composite.record import _check_value, layout_of
from spire.expr import Const, Expr, ExprLike, as_expr
from spire.hdl_traits import BitSerializable
from spire.shape import HDLCompositeType, HDLType, Shape


@dataclass(frozen=True, init=False)
class ArrayType(HDLCompositeType["Array"]):
    """Dimensions run from outermost to innermost. Index zero packs first."""

    element: Shape
    length: int

    def __init__(self, element: Shape, length: int, *dimensions: int):
        if type(length) is not int or length < 1:
            raise ValueError("Each ArrayType dimension must be a positive integer")
        # Keep one representation: ArrayType(T, m, n) is ArrayType(ArrayType(T, n), m).
        if dimensions:
            element = ArrayType(element, *dimensions)
        object.__setattr__(self, "element", element)
        object.__setattr__(self, "length", length)
        object.__setattr__(self, "width", length * layout_of(element).width)

    @property
    def shape(self) -> tuple[int, ...]:
        inner = self.element.shape if isinstance(self.element, ArrayType) else ()
        return (self.length, *inner)

    @property
    def ndim(self) -> int:
        return len(self.shape)


ArrayElem = Expr | HDLComposite
InputElem = ExprLike | HDLComposite


def _element(value: InputElem) -> ArrayElem:
    return value if isinstance(value, HDLComposite) else as_expr(value)


class Array(HDLComposite[ArrayType]):
    """An ordered collection of expressions or composites, including nested arrays."""

    def __init__(self, values: Sequence[InputElem], *, _layout: ArrayType | None = None):
        if not values:
            raise ValueError("Array requires at least one element")
        if _layout is not None:
            self._layout = _layout
        self._elems = [_element(value) for value in values]

    @property
    def typ(self) -> ArrayType | None:
        """Manual arrays can change shape or contain different element types."""
        if self._layout is not None:
            return self._layout
        element = self._elems[0].typ
        if element is None or any(item.typ != element for item in self._elems[1:]):
            return None
        return ArrayType(element, len(self))

    def __len__(self) -> int:
        return len(self._elems)

    def __iter__(self) -> Iterator[ArrayElem]:
        return iter(self._elems)

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the current dimensions. Manually assembled arrays may be ragged."""
        if self._layout is not None:
            return self._layout.shape
        shapes = {item.shape if isinstance(item, Array) else () for item in self}
        if len(shapes) != 1:
            raise ValueError("A ragged Array has no rectangular shape")
        return (len(self), *shapes.pop())

    @property
    def ndim(self) -> int:
        return len(self.shape)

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
            if self._layout is not None:
                spec = self._layout.element
                if isinstance(spec, HDLType) and isinstance(value, int):
                    value = Const(value, spec)
                _check_value(f"Array[{index}]", spec, value)
            yield self, index, _element(value)

    def to_list_first_level(self) -> list[BitSerializable]:
        return list(self._elems)

    def to_nested_list(self) -> list:
        """The elements as nested Python lists, `[[...], [...]]` for a 2-D array: nested Arrays become lists, every
        other element (a leaf Expr or another composite) is kept as it is."""
        return [e.to_nested_list() if isinstance(e, Array) else e for e in self._elems]

    def __repr__(self) -> str:
        return f"Array(len={len(self)}, width={self.width})"
