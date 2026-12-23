"""Registered delay lines — ``pipeline(value, cycles)``.

``pipeline`` preserves the input layout and wires the register stages for you.
Change the cycle count to add or remove stages::

    y = pipeline(x)                    # 1 cycle  (default)
    y = pipeline(x, 3)                 # 3 cycles, 3 chained registers
    y = pipeline(x, 2, enable=fire)    # holds while `enable` is low
    y = pipeline(x, 2, reset=False)  # data stages without reset logic
    y = pipeline(x, 2, init=0)         # every stage resets to 0

It accepts any leaf ``Expr``/``Signal`` and any :class:`~spire.composite.base.HDLComposite`
(``Array``, records/interfaces, ``FixedPoint``, ``FloatingPoint``). Each composite stage is a
:class:`CompositeRegister`, one packed word, and the result is the
last stage's ``.value`` view, so ``.bits`` / field access / arithmetic all keep working on the
delayed value. A ``CompositeRegister`` input is delayed as the value it holds and comes back as
its ``.value`` type.

Stages are named ``<base>_d1 … <base>_dN``, with ``<base>`` taken from ``name=``, else the
input signal's name, else the variable the result is bound to. A composite's returned view is
named by ``CompositeRegister`` (``<base>_dN_<field path>``, or ``<base>_dN_q`` for one leaf).
"""
from __future__ import annotations

from typing import overload

from spire.composite.base import HDLComposite
from spire.composite.register import CompositeRegister
from spire.control_structures import _ConditionalContext
from spire.expr import Expr, ExprLike, Register, Signal, as_expr
from spire.signal_name_inference import (infer_expression_binding_name,
                                         sanitize_signal_name)

__all__ = ["pipeline"]


@overload
def pipeline[T: HDLComposite](
    value: CompositeRegister[T], cycles: int = 1, *,
    init: ExprLike | None = None, reset: bool = True,
    enable: ExprLike | None = None, name: str | None = None,
) -> T: ...


@overload
def pipeline[T: HDLComposite](
    value: T, cycles: int = 1, *,
    init: ExprLike | None = None, reset: bool = True,
    enable: ExprLike | None = None, name: str | None = None,
) -> T: ...


@overload
def pipeline(
    value: ExprLike, cycles: int = 1, *,
    init: ExprLike | None = None, reset: bool = True,
    enable: ExprLike | None = None, name: str | None = None,
) -> Expr: ...


def pipeline(
    value: ExprLike | HDLComposite,
    cycles: int = 1,
    *,
    init: ExprLike | None = None,
    reset: bool = True,
    enable: ExprLike | None = None,
    name: str | None = None,
) -> Expr | HDLComposite:
    """Delay ``value`` by ``cycles`` clock cycles.

    Args:
        value: what to delay — an ``Expr``/``Signal``, an int/bool literal, or any
            ``HDLComposite``. Composites come back as a new same-shaped instance; a
            ``CompositeRegister`` comes back as its structured ``.value`` type.
        cycles: number of register stages (default 1). At zero cycles, literals
            become expressions and composite registers return their current value.
        init: reset value applied to **every** stage; must be a constant (an ``int`` for a
            composite, interpreted as the packed reset pattern).
        reset: whether reset initializes each stage. With False, omit ``init`` and
            wait for valid data to pass through all stages before using the result.
        enable: 1-bit stall control. While low, every stage holds its value.
        name: base name for the stages, overriding the inferred one.

    Raises:
        ValueError: Negative cycle count or a reset value on a reset-free stage.
    """
    if isinstance(cycles, bool) or not isinstance(cycles, int):
        raise TypeError(f"pipeline(): cycles must be an int, got {type(cycles).__name__}")
    if cycles < 0:
        raise ValueError(f"pipeline(): cycles must be >= 0, got {cycles}")

    if isinstance(value, CompositeRegister):
        # Delay what the register holds. The result is a value, so it comes back as the
        # register's structured `.value` type, not as another register. Stages are named
        # after the register unless `name` says otherwise.
        name = name or value.name
        value = value.value

    base = _base_name(value, name)

    source = value if isinstance(value, HDLComposite) else as_expr(value)
    if cycles == 0:
        return source

    en = None if enable is None else as_expr(enable)
    prev = source
    for stage in range(1, cycles + 1):
        stage_name = f"{base}_d{stage}"
        storage = CompositeRegister if isinstance(source, HDLComposite) else Register
        r = storage(source.typ, init=init, reset=reset, name=stage_name)
        if en is None:
            r <<= prev
        else:
            # Guard the stage without starting or replacing the caller's if_/else_ chain.
            with _ConditionalContext(en):
                r <<= prev
        prev = r
    return prev.value if isinstance(prev, CompositeRegister) else prev


def _base_name(value, name: str | None) -> str:
    """Prefix for the stage names: ``name=``, else the input's own name, else the variable the
    result is assigned to (``y = pipeline(x)`` -> ``y``), else ``"pipe"``."""
    if name:
        return sanitize_signal_name(name)
    if isinstance(value, Signal) and not getattr(value, "_anonymous_name", False):
        own = value.name  # an anonymous CSE wire (`sig_7`) is renumbered at emission: no basis
    else:
        own = getattr(value, "_suggested_name", None)  # `s = a + b` tags the Expr with "s"
    return sanitize_signal_name(own or infer_expression_binding_name(__file__) or "pipe")
