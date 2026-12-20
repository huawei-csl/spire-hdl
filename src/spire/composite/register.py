from __future__ import annotations

from collections.abc import Callable
from typing import Generic

from spire.composite.base import HDLComposite, T_Comp
from spire.composite.record import layout_of
from spire.expr import Expr, ExprLike, Register, Wire
from spire.hdl_traits import BitSerializable
from spire.shape import HDLCompositeType, HDLType


class CompositeRegister(HDLComposite, Generic[T_Comp]):
    """A register that stores a packed composite value.

    Use a descriptor or a named record class for storage. Use ``like`` for a live value::

        acc = Register(q8_8, name="acc")
        stage = CompositeRegister.like(a, name="stage")
        acc <<= a + b       # next-state assignment (packed)
        y = acc.value       # structured view of the contents, here a FixedPoint

    One ``Signal(kind="reg")`` named ``name`` holds the bits. ``.value`` builds a fresh view every
    time it is read, so bind it once. The view's leaves are named after the register:
    ``<name>_<field path>`` when there are several (``acc_valid``, ``vec_0``), ``<name>_q`` when
    there is one.
    """

    def __init__(
        self,
        spec: HDLCompositeType[T_Comp] | type[T_Comp],
        *,
        name: str | None = None,
        init: ExprLike | None = None,
        reset: bool = True,
    ):
        layout = layout_of(spec)
        if not isinstance(layout, HDLCompositeType):
            raise TypeError("CompositeRegister requires a composite descriptor or Record class")
        self._setup(layout, lambda: Wire(spec), name, init, reset)

    @classmethod
    def like(
        cls,
        template: T_Comp,
        name: str | None = None,
        init: ExprLike | None = None,
    ) -> CompositeRegister[T_Comp]:
        """A register with the same shape as ``template``.

        Use this when you hold a value rather than a type. The shape comes from
        ``template.get_wire_clone()``, so records and arrays work without restating their
        constructor arguments. The template itself is left untouched.
        """
        snapshot = template.get_wire_clone()

        def make_view() -> T_Comp:
            # Derive names from the register regardless of the original leaf names.
            return snapshot._clone_with(lambda leaf: Wire(leaf.typ))

        reg = object.__new__(cls)
        reg._setup(snapshot.typ or snapshot.to_bits().typ, make_view, name, init)
        return reg

    def _setup(
        self,
        layout: HDLCompositeType | HDLType,
        make_view: Callable[[], T_Comp],
        name: str | None,
        init: ExprLike | None,
        reset: bool = True,
    ) -> None:
        if isinstance(init, HDLComposite):
            raise ValueError("CompositeRegister init must be a constant packed value (int), not a composite instance")
        self._make_view = make_view
        if isinstance(layout, HDLCompositeType):
            self._layout = layout
            typ = layout.to_hdl_type()
        else:
            typ = layout  # A heterogeneous group has only a packed storage type.
        self._reg = Register(typ, name=name, init=init, reset=reset)
        self.name = self._reg.name

    # ---- HDLComposite API ----

    def to_list_first_level(self) -> list[BitSerializable]:
        """Expose the underlying register as the sole leaf."""
        return [self._reg]

    def get_wire_clone(self):
        """Refused: a register is storage, so a wire-backed copy of it is not a thing. Clone (or
        pipeline) its structured ``.value`` view instead."""
        raise TypeError(
            "CompositeRegister.get_wire_clone() is not meaningful — a register is storage, not a "
            "shape. Use `.value` for a structured view of its contents and clone that."
        )

    # ---- Convenience views ----

    @property
    def value(self) -> T_Comp:
        """A structured view of the register contents (a new view on every read)."""
        view = self._make_view()
        leaves = list(view.signals())
        if len(leaves) == 1:
            leaves[0].name = f"{self.name}_q"
        else:
            view._assign_port_names(self.name)
        view <<= self._reg
        return view

    @property
    def bits(self) -> Expr:
        """Raw register bits as Expr."""
        return self._reg
