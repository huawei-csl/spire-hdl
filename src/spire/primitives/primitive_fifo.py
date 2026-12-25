"""``FIFOPrimitive`` — standard synchronous FIFO built as a ``Component``.

``custom_verilog()`` emits synthesisable Verilog. Python simulation uses the
model built by ``elaborate()``. Users can pack and unpack composite element
types at the port boundary.

Semantics (one-cycle read latency, *not* first-word-fallthrough):
  * Push when ``push & ~full``: ``din`` is written to ``mem[wr_ptr]`` and ``wr_ptr`` advances.
  * Pop when ``pop & ~empty``: ``mem[rd_ptr]`` is captured into ``dout`` and ``rd_ptr`` advances.
    Result: after a pop on cycle T, ``dout`` shows the popped value on cycle T+1.
  * Simultaneous push + pop on a non-empty/non-full FIFO leaves ``count`` unchanged.
  * Underflow (pop while empty) and overflow (push while full) are silently ignored — the
    request gates itself off via ``~empty`` / ``~full``.

v1 requires ``depth`` to be a power of two so pointer wrap is free (no explicit modulo).

Storage is backed by the core's O(1) ``_MemoryArray`` (Middle path B): ``elaborate()``
uses it for the data array and keeps the pointers / count / flags / dout register as
ordinary ``Register``/``Wire`` logic. ``custom_verilog()`` emits one self-contained
block (the store contributes no Verilog of its own).

The legacy O(depth) register-bank model is preserved as ``FIFOPrimitive_via_reg``
(``primitive_fifo_via_reg.py``) for comparison / fallback.
"""

from __future__ import annotations

from typing import Optional

from spire.construction import Input, Output, Register, Wire
from spire.expr import Bool, Expr, Signal, UInt, mux
from spire.component import CustomVerilogComponent
from spire.io_record import IORecord
from spire.primitives.primitive_memory import _elem_bit_width


class FifoIO(IORecord):
    """Typed IO bundle for :class:`FIFOPrimitive` — the field annotations give IDE autocomplete on
    ``io.push`` / ``io.dout`` / ...; the width-dependent fields are filled when the primitive builds it."""

    push:  Input
    pop:   Input
    din:   Input
    dout:  Output
    full:  Output
    empty: Output
    count: Output


class FIFOPrimitive(CustomVerilogComponent):
    """Standard sync FIFO with registered output (one-cycle read latency).

    Parameters:
      ``elem_type``  HDLShape or Record class.
      ``depth``      Power of two, ``>= 2``.
      ``name``       Optional instance name; used as Verilog mem-array prefix.

    Ports:
      | name      | dir | width                        |
      |-----------|-----|------------------------------|
      | ``push``    | in  | 1                            |
      | ``pop``     | in  | 1                            |
      | ``din``     | in  | ``elem_w``                   |
      | ``dout``    | out | ``elem_w`` (registered head) |
      | ``full``    | out | 1                            |
      | ``empty``   | out | 1                            |
      | ``count``   | out | ``log2(depth)+1``            |
    """

    requires_reset = True
    _register_bank = False
    io: FifoIO

    def __init__(
        self,
        elem_type,
        depth: int,
        *,
        name: Optional[str] = None,
    ):
        if depth < 2:
            raise ValueError(f"FIFOPrimitive depth must be >= 2; got {depth}")
        if (depth & (depth - 1)) != 0:
            raise ValueError(f"FIFOPrimitive depth must be a power of two; got {depth}")

        self._elem_type = elem_type
        self._depth = depth
        self._elem_w = _elem_bit_width(elem_type)
        self._addr_w = (depth - 1).bit_length()    # log2(depth) for power-of-2 depth
        self._count_w = self._addr_w + 1           # count goes 0..depth inclusive
        self._instance_name = name or "fifo"

        self.io = FifoIO(
            push  = Input(Bool()),
            pop   = Input(Bool()),
            din   = Input(UInt(self._elem_w)),
            dout  = Output(UInt(self._elem_w)),
            full  = Output(Bool()),
            empty = Output(Bool()),
            count = Output(UInt(self._count_w)),
        )
        self.elaborate()

    # --------------------------------------------------------- sim model

    def elaborate(self) -> None:
        """Both storage models read before the clock edge and write at the edge."""
        elem_w = self._elem_w
        addr_w = self._addr_w
        count_w = self._count_w
        depth = self._depth

        wr_ptr   = Register(UInt(addr_w),  init=0, name="wrptr")
        rd_ptr   = Register(UInt(addr_w),  init=0, name="rdptr")
        count_r  = Register(UInt(count_w), init=0, name="cnt")
        dout_r   = Register(UInt(elem_w),  init=0, name="dout_r")

        empty_w = Wire(Bool(), name="empty_w")
        full_w  = Wire(Bool(), name="full_w")
        do_push = Wire(Bool(), name="do_push")
        do_pop  = Wire(Bool(), name="do_pop")

        empty_w <<= count_r == 0
        full_w  <<= count_r == depth
        do_push <<= self.io.push & ~full_w
        do_pop  <<= self.io.pop  & ~empty_w

        data = self._storage(wr_ptr, rd_ptr, do_push)

        # Pointers
        wr_ptr <<= mux(do_push, wr_ptr + 1, wr_ptr)
        rd_ptr <<= mux(do_pop,  rd_ptr + 1, rd_ptr)

        # Count
        push_only = do_push & ~do_pop
        pop_only  = do_pop  & ~do_push
        count_r <<= mux(push_only, count_r + 1,
                        mux(pop_only, count_r - 1, count_r))

        # Read: capture mem[rd_ptr] (pre-edge) into dout_r when do_pop fires.
        dout_r <<= mux(do_pop, data, dout_r)

        # Outputs
        self.io.dout  <<= dout_r
        self.io.full  <<= full_w
        self.io.empty <<= empty_w
        self.io.count <<= count_r

    def _storage(self, wr_ptr: Signal, rd_ptr: Signal, do_push: Signal) -> Expr:
        from spire.memory import _MemoryArray

        self._store = _MemoryArray(UInt(self._elem_w), self._depth, name=f"{self._instance_name}__store")
        wport = self._store.write_port()
        wport.addr <<= wr_ptr
        wport.data <<= self.io.din
        wport.enable <<= do_push
        rport = self._store.read_port()
        rport.addr <<= rd_ptr
        return rport.data

    # ------------------------------------------------- synthesis verilog

    def custom_verilog(self) -> str:
        W = self._elem_w
        D = self._depth
        AW = self._addr_w
        CW = self._count_w
        n = self._instance_name

        push  = self.io.push.name
        pop   = self.io.pop.name
        din   = self.io.din.name
        dout  = self.io.dout.name
        full  = self.io.full.name
        empty = self.io.empty.name
        count = self.io.count.name

        mem    = f"{n}__mem"
        wr_ptr = f"{n}__wr"
        rd_ptr = f"{n}__rd"
        cnt    = f"{n}__cnt"
        dout_r = f"{n}__dout_r"
        ep_w   = f"{n}__empty_w"
        fl_w   = f"{n}__full_w"
        dpu    = f"{n}__do_push"
        dpo    = f"{n}__do_pop"

        L: list[str] = []
        L.append(f"  // --- {type(self).__name__} (depth={D}, width={W}) ---")
        L.append(f"  reg [{W-1}:0] {mem}[0:{D-1}];")
        L.append(f"  reg [{AW-1}:0] {wr_ptr};")
        L.append(f"  reg [{AW-1}:0] {rd_ptr};")
        L.append(f"  reg [{CW-1}:0] {cnt};")
        L.append(f"  reg [{W-1}:0] {dout_r};")
        L.append(f"  wire {ep_w} = ({cnt} == 0);")
        L.append(f"  wire {fl_w} = ({cnt} == {D});")
        L.append(f"  wire {dpu} = {push} & ~{fl_w};")
        L.append(f"  wire {dpo} = {pop}  & ~{ep_w};")
        # A separate clock-only write enables memory inference.
        if not self._register_bank:
            L.append(f"  always @(posedge clk) begin")
            L.append(f"    if ({dpu}) {mem}[{wr_ptr}] <= {din};")
            L.append("  end")
        # Control state (pointers / count / registered output) keeps the async reset.
        L.append(f"  always @(posedge clk or posedge rst) begin")
        L.append(f"    if (rst) begin")
        L.append(f"      {wr_ptr} <= 0;")
        L.append(f"      {rd_ptr} <= 0;")
        L.append(f"      {cnt}    <= 0;")
        L.append(f"      {dout_r} <= 0;")
        L.append(f"    end else begin")
        if self._register_bank:
            L.append(f"      if ({dpu}) begin")
            L.append(f"        {mem}[{wr_ptr}] <= {din};")
            L.append(f"        {wr_ptr} <= {wr_ptr} + 1;")
            L.append("      end")
        else:
            L.append(f"      if ({dpu}) {wr_ptr} <= {wr_ptr} + 1;")
        L.append(f"      if ({dpo}) begin")
        L.append(f"        {dout_r} <= {mem}[{rd_ptr}];")
        L.append(f"        {rd_ptr} <= {rd_ptr} + 1;")
        L.append(f"      end")
        L.append(f"      case ({{{dpu}, {dpo}}})")
        L.append(f"        2'b10: {cnt} <= {cnt} + 1;")
        L.append(f"        2'b01: {cnt} <= {cnt} - 1;")
        L.append(f"        default: ;")
        L.append(f"      endcase")
        L.append(f"    end")
        L.append(f"  end")
        L.append(f"  assign {dout}  = {dout_r};")
        L.append(f"  assign {full}  = {fl_w};")
        L.append(f"  assign {empty} = {ep_w};")
        L.append(f"  assign {count} = {cnt};")
        return "\n".join(L)
