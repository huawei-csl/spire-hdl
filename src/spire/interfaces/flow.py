"""Valid-only dataflow interface: :class:`Flow` (no backpressure).

Declared in canonical *source* polarity (the producer drives the data). Use ``Flipped(Flow(payload))``
for the sink side.
"""
from spire.composite.base import HDLComposite
from spire.expr import Bool, HDLType
from spire.io_record import IORecord, Output


class Flow(IORecord):
    """Valid-only stream — no backpressure. Canonical = **source**: drives ``valid`` + ``data``.

    Use when the consumer can always accept (a pipeline that never stalls). The sink side is
    ``Flipped(Flow(payload))``.

    Pass an HDL type for a scalar or a wire-only composite for structured data. Each channel
    gets fresh ports with the same shape. All data travels from source to sink.
    """

    valid: Output
    data: Output | HDLComposite

    def __init__(self, payload: HDLType | HDLComposite):
        data = payload.as_output() if isinstance(payload, HDLComposite) else Output(payload)
        super().__init__(valid=Output(Bool()), data=data)

    def fire(self):
        """``Expr`` that is high on a transfer (just ``valid`` — there is no ``ready``)."""
        return self.valid
