"""Valid-only dataflow interface: :class:`Flow` (no backpressure).

Declared in canonical *source* polarity (the producer drives the data). Use ``Flipped(Flow(payload))``
for the sink side.
"""

from spire.hdl_traits import Assignable
from spire.io_record import IORecord, Output
from spire.shape import Bool, Shape
from spire.signal_name_inference import resolve_name


class Flow[T: Assignable](IORecord):
    """Valid-only stream — no backpressure. Canonical = **source**: drives ``valid`` + ``data``.

    Use when the consumer can always accept (a pipeline that never stalls). The sink side is
    ``Flipped(Flow(payload))``.

    Pass a descriptor or a Record class. Each channel
    gets fresh ports with the same shape. All data travels from source to sink.
    """

    valid: Output
    data: T

    def __init__(self, payload: Shape[T], *, name: str | None = None):
        self._given_name = name
        prefix = resolve_name(name, "flow", __file__, constructor="Flow")
        super().__init__(
            _prefix=prefix,
            valid=Output(Bool()),
            data=Output(payload),
        )

    def fire(self):
        """``Expr`` that is high on a transfer (just ``valid`` — there is no ``ready``)."""
        return self.valid
