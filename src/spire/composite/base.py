# -----------------------------
# High-level composites (Bundle, Array, FixedPoint, ...)
# -----------------------------
from __future__ import annotations
import warnings
from abc import abstractmethod
from collections.abc import Iterator
from typing import List, Self, Tuple, TypeVar, Union, cast

from spire.expr import Const, Expr, ExprLike, Signal, Wire, as_expr, fit_width
from spire.hdl_traits import HDLValue, Assignable, HDLValueLike
from spire.shape import HDLCompositeType


T_Comp = TypeVar("T_Comp", bound="HDLComposite")

_FLIP_KIND = {"input": "output", "output": "input"}  # wire / reg are direction-less


class HDLComposite[Layout: HDLCompositeType](HDLValue[Layout], Assignable):
    """A hardware value with a stable layout and ordered, packable children."""

    _given_name: str | None = None

    @classmethod
    def _allocate(cls, layout: Layout) -> Self:
        """Create a value from a descriptor without rerunning its user constructor."""
        value = object.__new__(cls)
        HDLComposite.__init__(value, layout)
        return value

    @classmethod
    def from_layout(cls, layout: Layout, port) -> Self:
        """Build a fresh value for ``Wire(layout)`` and the other constructors. ``port(typ, name=None)``
        creates each child with the requested signal kind."""
        raise TypeError(f"{cls.__name__} must implement from_layout(layout, port) to be built from a descriptor")

    @abstractmethod
    def to_list_first_level(self) -> List[HDLValue]:
        """Return this composite's ordered first-level children (leaf ``Expr`` or nested ``HDLComposite``)."""
        ...

    def to_list(self) -> List[Expr]:
        flat_list: List[Expr] = []
        for elem in self.to_list_first_level():
            if not isinstance(elem, HDLValue):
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

    def _set_reset(self, init: ExprLike | None, reset: bool) -> None:
        """Configure a composite of registers. ``init`` is one packed constant, first signal in the low bits."""
        bits = None
        if init is not None:
            word = None if isinstance(init, HDLComposite) else as_expr(init)
            if not isinstance(word, Const):
                raise ValueError("Register init must be a constant packed value (int) for a composite")
            bits = Const(word.value, self.typ.to_hdl_type()).value   # checks that it fits the packed word
        for signal in self.signals():
            part = None
            if bits is not None:
                part = bits & ((1 << signal.width) - 1)
                if signal.typ.signed and 2 * part >= 1 << signal.width:
                    part -= 1 << signal.width
                bits >>= signal.width
            signal._set_reset(part, reset)

    # -------- Shape cloning --------

    def get_wire_clone(self) -> Self:
        """Rebuild fresh hardware from the descriptor, preserving local names."""
        clone = Wire(cast(HDLCompositeType[Self], self.typ))
        clone._copy_names_from(self)
        return clone

    def _copy_names_from(self, source: HDLComposite) -> None:
        self._given_name = source._given_name
        for child, original in zip(self.to_list_first_level(), source.to_list_first_level(), strict=True):
            if isinstance(child, HDLComposite) and isinstance(original, HDLComposite):
                child._copy_names_from(original)
            elif isinstance(child, Signal) and isinstance(original, Signal):
                child._copy_name_from(original)

    def _named_children(self) -> List[Tuple[str, HDLValue]]:
        """(local_key, child) pairs for one structural level. The key is the public attribute that holds the child, else
        its position (``Array`` and friends); records override this with field names."""
        def key(i: int, child: HDLValue) -> str:
            # `is`, because == on signals builds hardware
            return next((k for k, v in vars(self).items() if v is child and not k.startswith("_")), str(i))
        return [(key(i, child), child) for i, child in enumerate(self.to_list_first_level())]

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

    def _fallback_stem(self) -> str | None:
        """First part of a generated name, for a port with neither a name nor a variable. ``None`` when every child has
        a name of its own, so that no prefix is needed."""
        needs_prefix = any(key.isdigit() and not getattr(child, "_given_name", None)
                           for key, child in self._named_children())
        return next(self.signals()).kind if needs_prefix else None

    def _name_port(self, name: str | None, prefix: str) -> None:
        """Name a freshly constructed port: ``name`` as the user gave it, ``prefix`` as resolved."""
        self._given_name = name
        self._assign_port_names(prefix)

    def flip(self) -> Self:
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

    def assign(self, rhs: HDLValueLike) -> None:
        """Pack composites at their exact width. Resize scalars and literals to fit."""
        if isinstance(rhs, HDLValue) and not isinstance(rhs, Expr):
            bits = rhs.to_bits()
        else:
            bits = fit_width(as_expr(rhs), self.typ.to_hdl_type())

        if bits.width != self.width:
            raise ValueError(f"Width mismatch in composite assignment: lhs width={self.width}, rhs width={bits.width}")
        self._assign_from_bits(bits)

    def __imatmul__(self, rhs: "HDLComposite") -> Self:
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


class Numeric[Format: HDLCompositeType](HDLComposite[Format]):
    """A numeric format backed by one packed expression or signal."""

    def __init__(self, ftype: Format, name: str | None = None, bits: ExprLike | None = None):
        super().__init__(ftype)
        packed = ftype.to_hdl_type()
        self._bits: Expr = Wire(packed, name=name) if bits is None else fit_width(as_expr(bits), packed)
        if isinstance(self._bits, Signal):
            self._given_name = self._bits._given_name

    @classmethod
    def from_layout(cls, layout: Format, port) -> Self:
        value = cls._allocate(layout)
        value._bits = port(layout.to_hdl_type(), name="bits")   # a placeholder: _name_port() sets the real name
        return value

    @property
    def bits(self) -> Expr:
        return self._bits

    def to_list_first_level(self) -> list[HDLValue]:
        return [self._bits]

    def _assign_from_bits(self, bits: Expr) -> None:
        if not isinstance(self._bits, Signal):
            raise TypeError("Cannot drive a numeric expression")
        self._bits.assign(bits)

    def _assign_port_names(self, prefix: str = "") -> None:
        # The packed signal is the port itself, with no extra index.
        if isinstance(self._bits, Signal) and prefix:
            self._bits.name = prefix

    def _fallback_stem(self) -> str:
        return next(self.signals()).kind

    def _name_port(self, name: str | None, prefix: str) -> None:
        super()._name_port(name, prefix)
        if isinstance(self._bits, Signal):
            self._bits._given_name = name
            if name is not None:
                self._bits.name = name   # even an empty one, so that emission rejects it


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
