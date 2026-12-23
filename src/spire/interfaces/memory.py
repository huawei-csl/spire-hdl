"""Memory-access interface: an addressed :class:`MemPort`.

Declared in canonical *initiator/master* polarity (the master drives the address). Use
``Flipped(MemPort(addr_w, data_w))`` for the memory (slave) side.
"""
from spire.io_record import IORecord, Input, Output
from spire.shape import Bool, Shape, UInt
from spire.signal_name_inference import resolve_name


class MemPort(IORecord):
    """Simple memory-access port. Canonical = **initiator/master**: drives ``addr`` / ``wdata`` /
    ``wen`` and receives ``rdata``.

    ``wen`` high = write ``wdata`` at ``addr``; ``wen`` low = read ``addr`` into ``rdata``. The
    memory (slave) side is ``Flipped(MemPort(addr_w, data_w))``.
    Pass a bit width, descriptor or Record class for ``data_w``.
    """

    addr: Output
    wen: Output

    def __init__(self, addr_w: int, data_w: int | Shape, *, name: str | None = None):
        self._given_name = name
        prefix = resolve_name(name, "memport", __file__, constructor="MemPort")
        data = UInt(data_w) if isinstance(data_w, int) else data_w
        super().__init__(
            _prefix=prefix,
            addr=Output(UInt(addr_w)),
            wdata=Output(data),
            wen=Output(Bool()),
            rdata=Input(data),
        )

    def is_write(self):
        """``Expr`` that is high when this access is a write."""
        return self.wen
