"""Ready/valid handshake interface: :class:`Stream`.

Declared in canonical *source* polarity (the producer drives ``valid`` + ``data``; the sink drives
``ready``). Use ``Flipped(Stream(payload))`` for the sink side.
"""

from spire.hdl_traits import Assignable
from spire.io_record import IORecord, Input, Output
from spire.shape import Bool, Shape
from spire.signal_name_inference import resolve_name


class Stream[T: Assignable](IORecord):
    """Ready/valid handshake. Canonical = **source**: drives ``valid`` + ``data``; sink drives ``ready``.

    A transfer happens on the cycle where ``valid & ready``. The sink side is
    ``Flipped(Stream(payload))``.

    Pass a descriptor or a Record class. Each channel
    gets fresh ports with the same shape. All data travels from source to sink.
    """

    valid: Output
    ready: Input
    data: T

    def __init__(self, payload: Shape[T], *, name: str | None = None):
        self._given_name = name
        prefix = resolve_name(name, "stream", __file__, constructor="Stream")
        super().__init__(
            _prefix=prefix,
            valid=Output(Bool()),
            ready=Input(Bool()),
            data=Output(payload),
        )

    def fire(self):
        """``Expr`` that is high on a transfer (``valid & ready``)."""
        return self.valid & self.ready
