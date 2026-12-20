"""Ready/valid handshake interface: :class:`Stream`.

Declared in canonical *source* polarity (the producer drives ``valid`` + ``data``; the sink drives
``ready``). Use ``Flipped(Stream(payload))`` for the sink side.
"""
from spire.composite.base import HDLComposite
from spire.expr import Bool, HDLType
from spire.io_record import IORecord, Input, Output


class Stream(IORecord):
    """Ready/valid handshake. Canonical = **source**: drives ``valid`` + ``data``; sink drives ``ready``.

    A transfer happens on the cycle where ``valid & ready``. The sink side is
    ``Flipped(Stream(payload))``.

    Pass an HDL type for a scalar or a wire-only composite for structured data. Each channel
    gets fresh ports with the same shape. All data travels from source to sink.
    """

    valid: Output
    ready: Input
    data: Output | HDLComposite

    def __init__(self, payload: HDLType | HDLComposite):
        data = payload.as_output() if isinstance(payload, HDLComposite) else Output(payload)
        super().__init__(valid=Output(Bool()), ready=Input(Bool()), data=data)

    def fire(self):
        """``Expr`` that is high on a transfer (``valid & ready``)."""
        return self.valid & self.ready
