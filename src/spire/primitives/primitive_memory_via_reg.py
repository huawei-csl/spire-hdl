"""Reference implementation of MemoryPrimitive with an explicit register bank."""

from __future__ import annotations

from typing import Optional, Sequence

from spire.construction import Register
from spire.expr import Const, UInt, mux
from spire.primitives.primitive_memory import MemoryPrimitive


class MemoryPrimitive_via_reg(MemoryPrimitive):
    """Model each uninitialized word with a register and select reads through a mux tree."""

    def __init__(
        self,
        elem_type,
        depth: int,
        *,
        init: Optional[Sequence[int]] = None,
        registered_read: bool = False,
        with_reset_arm: bool = False,
        reset_value: int = 0,
        mask_chunks: int = 0,
        read_under_write: str = "readFirst",
        name: Optional[str] = None,
    ):
        # Constructor parity with MemoryPrimitive (drop-in swap); the extra features are not
        # implemented in this legacy variant.
        if mask_chunks and mask_chunks > 1:
            raise NotImplementedError("MemoryPrimitive_via_reg does not implement write masks; "
                                      "use MemoryPrimitive")
        if read_under_write != "readFirst":
            raise NotImplementedError("MemoryPrimitive_via_reg implements readFirst only; "
                                      "use MemoryPrimitive")
        super().__init__(elem_type, depth, init=init, registered_read=registered_read, with_reset_arm=with_reset_arm,
                         reset_value=reset_value, name=name)

    def elaborate(self) -> None:
        # Memory contents may be initialized without a hardware reset. Registers cannot express that.
        if self._init is not None:
            return super().elaborate()
        self._store = None
        cells = [Register(UInt(self._elem_w), reset=False, name=f"cell_{i}") for i in range(self._depth)]

        # write (with optional reset arm taking priority)
        for i, c in enumerate(cells):
            write_match = self.io.write_enable & (self.io.write_addr == i)
            next_v = mux(write_match, self.io.write_data, c)
            if self._with_reset_arm:
                next_v = mux(self.io.reset_enable,
                             Const(self._reset_value, UInt(self._elem_w)),
                             next_v)
            c <<= next_v

        # read: linear mux tree over all cells, indexed by read_addr. The chain's default is 0,
        # so out-of-range addresses read the agreed 0 (charter: every sim variant, same value).
        read_expr = Const(0, UInt(self._elem_w))
        for i in range(self._depth):
            read_expr = mux(self.io.read_addr == i, cells[i], read_expr)

        if self._registered_read:
            rd = Register(UInt(self._elem_w), name="rd", reset=False)
            rd <<= mux(self.io.read_enable, read_expr, rd)
            self.io.read_data <<= rd
        else:
            self.io.read_data <<= read_expr
