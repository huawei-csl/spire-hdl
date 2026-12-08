"""How a design is reset: the kind, the polarity and the port's name.

``with_reset=`` on :meth:`Component.to_netlist` / ``to_verilog`` / ``to_aag`` (and on :class:`Netlist`) accepts a
:class:`Reset` wherever it accepts ``True``. ``True`` means ``Reset()``: asynchronous, active high, named ``rst``,
which is what Spire has always emitted.

    Reset()                                   # always @(posedge clk or posedge rst)   if (rst)
    Reset.sync()                              # always @(posedge clk)                  if (rst)
    Reset.asynchronous(active_low=True)       # always @(posedge clk or negedge rst_n) if (!rst_n)
    Reset.sync(active_low=True, name="rst_ni")

The style is a property of the whole emitted module, the same for every register in it. What each kind means
to the simulator (``Simulator.reset``):

* ``async`` -- asserting the reset loads every register's init value at once, without a clock edge, and every
  clocked step while it is held loads them again;
* ``sync`` -- asserting the reset changes nothing by itself; the next clocked step while it is held loads the
  init values.

``Simulator.reset(asserted)`` is in logical terms: it drives the pin to the asserted level the polarity names.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple, Union

from spire.signal_name_inference import is_legal_verilog_identifier

ResetKind = Literal["async", "sync"]


@dataclass(frozen=True)
class Reset:
    """The reset style of an emitted module. Immutable, so one value can be shared between designs."""

    kind: ResetKind = "async"
    active_low: bool = False
    name: Optional[str] = None      # None: "rst" when active high, "rst_n" when active low

    def __post_init__(self) -> None:
        if self.kind not in ("async", "sync"):
            raise ValueError(f"Reset kind must be 'async' or 'sync', got {self.kind!r}")
        if self.name is not None:
            if not is_legal_verilog_identifier(self.name):
                raise ValueError(f"Reset port name {self.name!r} is not a legal Verilog identifier")
            if self.name == "clk":
                raise ValueError("the reset port cannot be named 'clk', the clock's name")

    @classmethod
    def sync(cls, active_low: bool = False, name: Optional[str] = None) -> "Reset":
        return cls("sync", active_low, name)

    @classmethod
    def asynchronous(cls, active_low: bool = False, name: Optional[str] = None) -> "Reset":
        return cls("async", active_low, name)

    @property
    def port_name(self) -> str:
        return self.name or ("rst_n" if self.active_low else "rst")

    @property
    def is_async(self) -> bool:
        return self.kind == "async"

    @property
    def asserted_level(self) -> int:
        """The pin value that means 'in reset'."""
        return 0 if self.active_low else 1

    @property
    def deasserted_level(self) -> int:
        return 1 - self.asserted_level

    def sensitivity(self, clk: str) -> str:
        """The sensitivity list of a register block clocked by ``clk`` that this reset resets."""
        if not self.is_async:
            return f"posedge {clk}"
        return f"posedge {clk} or {'negedge' if self.active_low else 'posedge'} {self.port_name}"

    def condition(self) -> str:
        """The Verilog expression that is true while the reset is asserted."""
        return f"!{self.port_name}" if self.active_low else self.port_name


#: What ``with_reset=`` accepts: a flag, ``None`` (follow the design), or a style (which means True).
ResetLike = Union[bool, None, Reset]

DEFAULT_RESET = Reset()


def split_reset(with_reset: ResetLike) -> Tuple[Optional[bool], Optional[Reset]]:
    """``(flag, style)`` for a ``with_reset=`` value: a :class:`Reset` means ``True`` with that style; a flag or
    ``None`` carries no style (the module keeps its own, the default unless it was given one)."""
    if isinstance(with_reset, Reset):
        return True, with_reset
    if with_reset is not None and not isinstance(with_reset, bool):
        raise TypeError(f"with_reset must be a bool, None or a Reset, got {type(with_reset).__name__}")
    return with_reset, None
