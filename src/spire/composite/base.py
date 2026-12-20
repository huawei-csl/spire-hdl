# -----------------------------
# High-level composites (Bundle, Array, FixedPoint, ...)
# -----------------------------
from __future__ import annotations
import warnings
from abc import abstractmethod
from collections.abc import Callable, Iterable, Iterator
from copy import copy
from typing import Any, List, Tuple, TypeVar, Union

from spire.expr import Expr, Signal, Wire, as_expr, fit_width
from spire.hdl_traits import BitSerializable, Assignable, BitSerializableLike
from spire.shape import HDLCompositeType


T_Comp = TypeVar("T_Comp", bound="HDLComposite")
SelfComp = TypeVar("SelfComp", bound="HDLComposite")
_LeafFactory = Callable[[Expr], Signal]

_FLIP_KIND = {"input": "output", "output": "input"}  # wire / reg are direction-less


class HDLComposite[Layout: HDLCompositeType](BitSerializable, Assignable):
    """
    Base class for structured HDL values (Bundle, Array, FixedPoint, ...).

    Declared values share a descriptor in ``_layout``. Dynamic groups can infer
    ``typ`` from their current children. Subclasses supply ``to_list_first_level``
    for packing, naming and assignment.
    """

    _given_name: str | None = None
    _layout: Layout | None = None

    @property
    def typ(self) -> Layout | None:
        """The layout of this value, if representable by a descriptor."""
        return self._layout

    @property
    def width(self) -> int:
        if self._layout is not None:
            return self._layout.width
        return sum(child.width for child in self.to_list_first_level())

    @abstractmethod
    def to_list_first_level(self) -> List[BitSerializable]:
        """Return this composite's ordered first-level children (leaf ``Expr`` or nested ``HDLComposite``)."""
        ...

    def to_list(self) -> List[Expr]:
        flat_list: List[Expr] = []
        for elem in self.to_list_first_level():
            if not isinstance(elem, BitSerializable):
                raise TypeError(
                    f"Unsupported field type in {self.__class__.__name__}.to_list(): {elem} -> {type(elem)}"
                )
            flat_list.extend(elem.to_list())  # Expr -> [self]; composite -> recurse
        if not flat_list:
            raise ValueError(f"CompositeRecord {self.__class__.__name__} has no fields")
        return flat_list

    def signals(self) -> Iterator[Signal]:
        """Yield signals in packing order. Use to_list() for values containing expressions."""
        for leaf in self.to_list():
            if not isinstance(leaf, Signal):
                raise TypeError(f"{type(self).__name__} expected a Signal leaf, got {type(leaf).__name__}")
            yield leaf

    # -------- Shape cloning --------

    def get_wire_clone(self: SelfComp) -> SelfComp:
        """Return a new composite with the same shape as this one, but with fresh wires.

        Each leaf becomes a new ``Wire`` of the same type. Nested composites are cloned the same
        way. Everything else (widths, a ``FixedPointType``, an adder config) is shared with the
        original, since it describes the shape rather than being part of it.

        ``__init__`` is not called. The shape usually depends on constructor arguments that the
        object does not keep (``Packet(n=4)``), so the attributes are copied directly instead.

        Override this for values with special cloning semantics, such as storage.
        """
        return self._clone_with()

    def _clone_with(self: SelfComp, make_leaf: _LeafFactory | None = None) -> SelfComp:
        """Rebuild the shape using a leaf factory, defaulting to the wire-cloning protocol."""
        clone = copy(self)
        for key, val in self._clone_attrs():
            setattr(clone, key, _clone_shape(val, make_leaf))
        return clone

    def _clone_attrs(self) -> Iterable[tuple[str, Any]]:
        """Attributes containing hardware. The shallow copy already shares metadata."""
        return vars(self).items()

    def _named_children(self) -> List[Tuple[str, BitSerializable]]:
        """(local_key, child) pairs for one structural level. Default keys are positional
        indices (``Array`` and friends); records override this with field names."""
        return [(str(i), c) for i, c in enumerate(self.to_list_first_level())]

    def _leaf_paths(self, prefix: str = "") -> List[str]:
        """Structural field/index path per leaf, in ``to_list()`` order (``bus.hdr.addr``)."""
        paths: List[str] = []
        for key, child in self._named_children():
            p = f"{prefix}.{key}" if prefix else key
            if isinstance(child, HDLComposite):
                paths.extend(child._leaf_paths(p))
            else:
                paths.append(p)
        return paths

    def _assign_port_names(self, prefix: str = "") -> None:
        """Name every leaf ``<prefix>_<field/index path>``, with an explicit user-chosen name as
        the last segment. Rebuilt from scratch each call, so outer re-walks never duplicate segments."""
        base = f"{prefix}_" if prefix else ""
        for key, child in self._named_children():
            if isinstance(child, HDLComposite):
                child._assign_port_names(base + (child._given_name or key))
            elif isinstance(child, Signal):
                child.name = base + (child._given_name or key)

    def flip(self: SelfComp) -> SelfComp:
        """Reverse the direction of every leaf in place (``input``<->``output``; ``wire``/``reg``
        untouched), recursing through nested composites. An involution: ``x.flip().flip()`` == ``x``.
        Derives a sink interface from a source one; see also :func:`spire.Flipped`."""
        for child in self.to_list_first_level():
            if isinstance(child, HDLComposite):
                child.flip()
            elif isinstance(child, Signal):
                child.kind = _FLIP_KIND.get(child.kind, child.kind)
        return self

    def _directed_leaves(self) -> "List[Tuple[Signal, str]]":
        """(leaf, direction) pairs — the view connect() consumes. A plain bundle reports each
        leaf's own kind; a flipped view reports them reversed (see view_as_flipped)."""
        return [(leaf, leaf.kind) for leaf in self.signals()]

    def view_as_flipped(self) -> "_FlippedView":
        """A non-mutating, direction-reversed *view* for expressing 'inside' orientation at
        connect time, without touching the real port directions. Reuses the bundle's actual
        leaves, so connecting the view drives the real signals.

        Distinct from :func:`spire.Flipped`, which *permanently* sets a sink polarity at
        declaration. Feedthrough is then just ``connect(my_io.view_as_flipped(), other)`` —
        the flip binds to the operand you call it on, so there's no ambiguity."""
        return _FlippedView(self)

    def connect(self, other: "Connectable") -> None:
        """Bulk-connect two interfaces: per matching leaf the ``output`` side drives the ``input``
        side (so a backward ``ready`` wires itself). Either side may be a bundle or a
        ``view_as_flipped()`` view; leaves pair positionally and must match in width and resolve
        to opposite directions.

        Peer:        ``connect(consumer.io, producer.io)``
        Feedthrough: ``connect(my_io.view_as_flipped(), child_io)`` (re-export) or
                     ``connect(up.view_as_flipped(), down.view_as_flipped())`` (own passthrough).
        """
        _connect_directed(self, other)

    # -------- Assignment API shared by all composites --------

    def _assign_from_bits(self, bits: Expr) -> None:
        """
        Default packed assignment: slice the incoming bits across assignable leaves.
        """
        leaves = self.to_list()
        bit_pos = 0
        for leaf in leaves:
            width = leaf.typ.width
            slice_bits = bits[bit_pos : bit_pos + width]
            bit_pos += width

            if not isinstance(leaf, Assignable):
                raise TypeError(
                    f"Composite assignment expects assignable leaves, got {type(leaf)} in {self.__class__.__name__}"
                )
            leaf <<= slice_bits

        if bit_pos != bits.typ.width:
            raise ValueError(
                f"Bit-slice consumption mismatch in {self.__class__.__name__}: "
                f"used {bit_pos} of {bits.typ.width} bits"
            )

    def _coerce_rhs_to_bits(self, rhs: "BitSerializableLike") -> Expr:
        """
        Convert rhs into a bitvector Expr with the same width as self.
        - HDLComposite → rhs.to_bits()
        - Expr/int/bool → as_expr + fit_width(...)
        """
        if isinstance(rhs, BitSerializable) and not isinstance(rhs, Expr):
            rhs_bits = rhs.to_bits()
        else:
            packed = self._layout.to_hdl_type() if self._layout is not None else self.to_bits().typ
            rhs_bits = fit_width(as_expr(rhs), packed)

        width = self.width
        if rhs_bits.typ.width != width:
            raise ValueError(f"Width mismatch in composite assignment: lhs width={width}, rhs width={rhs_bits.typ.width}")
        return rhs_bits

    def assign(self, rhs: "BitSerializableLike") -> None:
        """
        Structural assignment: drive this composite from rhs.

        Example:
            my_bundle.assign(other_bundle)
            my_array.assign(0)
        """
        bits = self._coerce_rhs_to_bits(rhs)
        self._assign_from_bits(bits)

    def __imatmul__(self: SelfComp, rhs: "HDLComposite") -> SelfComp:
        """
        Element-wise assignment across assignable leaves:
          lhs @= rhs
        """
        if not isinstance(rhs, HDLComposite):
            raise TypeError(f"{self.__class__.__name__} @= expects an HDLComposite, got {type(rhs)}")

        lhs_leaves = self.to_list()
        rhs_leaves = rhs.to_list()
        if len(lhs_leaves) != len(rhs_leaves):
            raise ValueError(
                f"{self.__class__.__name__} @= leaf count mismatch: "
                f"{len(lhs_leaves)} vs {len(rhs_leaves)}"
            )

        for lhs_leaf, rhs_leaf in zip(lhs_leaves, rhs_leaves):
            if not isinstance(lhs_leaf, Assignable):
                raise TypeError(
                    f"Composite element-wise assignment expects assignable leaves, got {type(lhs_leaf)} "
                    f"in {self.__class__.__name__}"
                )
            lhs_leaf <<= rhs_leaf

        return self

    # __ilshift__ (<<=) is inherited from Assignable.

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(width={self.width})"


def _clone_shape(val: Any, make_leaf: _LeafFactory | None) -> Any:
    """Clone one attribute value for :meth:`HDLComposite._clone_with`.

    The factory replaces each expression. Lists, tuples and dicts are
    rebuilt element by element, so children stored in a list (``Array._elems``) are cloned too.
    Anything else describes the shape and is returned as is.
    """
    if isinstance(val, HDLComposite):
        # Preserve custom get_wire_clone overrides when cloning ordinary wires.
        return val.get_wire_clone() if make_leaf is None else val._clone_with(make_leaf)
    if isinstance(val, Expr):
        if make_leaf is not None:
            return make_leaf(val)
        if isinstance(val, Signal):
            return val._wire_clone()
        return Wire(val.typ, name="sig")
    if isinstance(val, list):
        return [_clone_shape(v, make_leaf) for v in val]
    if isinstance(val, tuple):
        return tuple(_clone_shape(v, make_leaf) for v in val)
    if isinstance(val, dict):
        return {k: _clone_shape(v, make_leaf) for k, v in val.items()}
    return val


# A "Connectable" is anything that can report (leaf, direction) pairs: an HDLComposite or a
# _FlippedView of one. connect() programs against this, so orientation is expressed by *which*
# operand you wrap with view_as_flipped(), never by a positional boolean flag.
Connectable = Union[HDLComposite, "_FlippedView"]


def _connect_directed(a: Connectable, b: Connectable) -> None:
    al, bl = a._directed_leaves(), b._directed_leaves()
    if len(al) != len(bl):
        raise ValueError(f"connect: leaf-count mismatch ({len(al)} vs {len(bl)})")
    pa, pb = a._leaf_paths(), b._leaf_paths()
    if pa != pb:
        first = next((x, y) for x, y in zip(pa, pb) if x != y)
        warnings.warn(f"connect: structural field paths differ ({first[0]!r} vs {first[1]!r}); "
                      f"leaves pair positionally — check the wiring", RuntimeWarning, stacklevel=3)
    for (la, ka), (lb, kb) in zip(al, bl):
        if la.typ.width != lb.typ.width:
            raise ValueError(
                f"connect: width mismatch on '{la.name}'/'{lb.name}' ({la.typ.width} vs {lb.typ.width})"
            )
        if {ka, kb} != {"input", "output"}:
            raise TypeError(
                f"connect: leaves '{la.name}'/'{lb.name}' resolve to the same direction "
                f"('{ka}'/'{kb}'). For a feedthrough, wrap your own boundary with .view_as_flipped()."
            )
        src, dst = (la, lb) if ka == "output" else (lb, la)
        if dst._driver is not None:
            warnings.warn(f"connect: '{dst.name}' is already driven — connecting a second producer "
                          f"rewires it and leaves the first dangling", RuntimeWarning, stacklevel=3)
        dst <<= src


class _FlippedView:
    """A non-mutating, direction-reversed view of a bundle (or of another view).

    Reuses the underlying bundle's real leaves — so connecting the view drives the actual
    signals — but reports every leaf's direction flipped. Created via ``HDLComposite.view_as_flipped()``;
    used to express that an operand is the enclosing module's own boundary (reversed from inside)
    without ever mutating the real port kinds.
    """
    __slots__ = ("_inner",)

    def __init__(self, inner: Connectable) -> None:
        self._inner = inner

    def _directed_leaves(self) -> "List[Tuple[Signal, str]]":
        return [(leaf, _FLIP_KIND.get(k, k)) for leaf, k in self._inner._directed_leaves()]

    def _leaf_paths(self, prefix: str = "") -> "List[str]":
        return self._inner._leaf_paths(prefix)

    def view_as_flipped(self) -> "_FlippedView":
        return _FlippedView(self)

    def connect(self, other: Connectable) -> None:
        _connect_directed(self, other)
