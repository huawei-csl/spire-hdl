"""Composite-backed IO container for :class:`~spire.component.Component`.

``IORecord`` is the canonical way to declare a Component's IO. Field names become signal names
(no name triplication), and direction is given by the :class:`~spire.construction.Input` /
:class:`~spire.construction.Output` constructors rather than a ``kind=`` string. Because
``IORecord`` *is* an ``HDLComposite``, IO fields may themselves be nested composites (``Array``,
records, fixed/float types) and ``to_list()`` flattening, ``width``, ``<<=`` / ``@=`` all come for free.

Usage::

    self.io = IORecord(
        a=Input(UInt(8)),
        b=Input(UInt(8)),
        sum=Output(UInt(9)),
    )

The dynamic form (``IORecord(**fields)``) is primary because a Component's IO usually depends on
``__init__`` arguments (widths, depths, ...), which class-level templates cannot see.

``Input`` and ``Output`` accept descriptors and Record classes. For a named packet,
use ``Input(Packet)`` or ``Output(Packet)`` to create fresh ports. A field built without an
explicit name is named from its field key — the full field path for nested composites — while an
explicit ``name=`` survives as the final path segment (a record wrapping existing named signals
must not rename them).

A subclass can annotate its fields so that editors and type checkers know them. ``Input`` alone means a
``Signal``; name any other value type in brackets, as in ``Input[Packet]``. The annotations create no ports.
"""
from __future__ import annotations

from spire.composite.base import Connectable, HDLComposite, T_Comp
from spire.composite.record import CompositeRecord
from spire.construction import Input, Output  # re-exported for `from spire.io_record import ...`
from spire.expr import Signal

__all__ = ["IORecord", "Input", "Output", "Flipped", "connect", "forward"]


def Flipped(bundle: T_Comp) -> T_Comp:
    """Return ``bundle`` with every leaf direction reversed (in place; safe on a freshly
    constructed instance, which is the usual case). ``Flipped(Stream(UInt(8)))`` is the sink
    view of a source ``Stream`` -- same type, mirrored directions."""
    return bundle.flip()


def connect(a: Connectable, b: Connectable) -> None:
    """Bulk-connect two interfaces (``output`` drives ``input`` per leaf). Symmetric.

    Either side may be a bundle or a ``.view_as_flipped()`` view. Peer: ``connect(consumer, producer)``.
    To expose a child's port on its parent, use :func:`forward`."""
    a.connect(b)


def forward(parent: HDLComposite, child: HDLComposite) -> None:
    """Expose a child's interface through the enclosing component's IO.

    Pass the parent port first. Both ports must have the same declared directions.
    Parent inputs drive child inputs and child outputs drive parent outputs.
    The flipped view leaves both declarations unchanged.
    """
    connect(parent.view_as_flipped(), child)


class IORecord(CompositeRecord):
    """Declare a port hierarchy. Plain CompositeRecord only groups existing values."""

    def __init__(self, *, _prefix: str = "", **ports: object) -> None:
        super().__init__(**ports)
        self._assign_port_names(_prefix)
