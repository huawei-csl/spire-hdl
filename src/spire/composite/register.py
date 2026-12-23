from __future__ import annotations

from typing import Generic

from spire.composite.base import HDLComposite, T_Comp
from spire.composite.record import layout_of
from spire.expr import Expr, ExprLike, Register, Wire
from spire.hdl_traits import HDLValue
from spire.shape import HDLCompositeType, Shape
from spire.signal_name_inference import infer_signal_name_from_assignment


class CompositeRegister(HDLComposite[HDLCompositeType[T_Comp]], Generic[T_Comp]):
    """One register that stores a whole composite as a packed word.

    ``Register(shape)`` makes each signal of the composite a register, which suits most designs. Use this class to keep
    the bits in one register. Pass a descriptor, a named record class or the type of an existing value::

        acc = CompositeRegister(q8_8, name="acc")
        stage = CompositeRegister(a.typ, name="stage")
        acc <<= a + b       # next-state assignment (packed)
        y = acc.value       # structured view of the contents, here a FixedPoint

    One ``Signal(kind="reg")`` named ``name`` holds the bits. ``.value`` builds a fresh view every
    time it is read, so bind it once. The view's leaves are named after the register:
    ``<name>_<field path>`` when there are several (``acc_valid``, ``vec_0``), ``<name>_q`` when
    there is one.
    """

    def __init__(
        self,
        spec: Shape[T_Comp],
        *,
        name: str | None = None,
        init: ExprLike | None = None,
        reset: bool = True,
    ):
        layout = layout_of(spec)
        if not isinstance(layout, HDLCompositeType):
            raise TypeError("CompositeRegister requires a composite descriptor or Record class")
        if isinstance(init, HDLComposite):
            raise ValueError("CompositeRegister init must be a constant packed value (int), not a composite instance")
        super().__init__(layout)
        if name is None:
            name = infer_signal_name_from_assignment("reg", "signal", __file__)
        self._reg = Register(layout.to_hdl_type(), name=name, init=init, reset=reset)
        self.name = self._reg.name

    def to_list_first_level(self) -> list[HDLValue]:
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
        view = Wire(self.typ)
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
