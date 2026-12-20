from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

from spire.composite.base import HDLComposite
from spire.expr import Expr, ExprLike, Wire, as_expr, fit_width
from spire.hdl_traits import BitSerializable
from spire.shape import HDLCompositeType

if TYPE_CHECKING:
    from spire.arithmetic.int_arithmetic_config import AdderConfig, MultiplierConfig


@dataclass(frozen=True)
class FloatingPointType(HDLCompositeType["FloatingPoint"]):
    """Floating-point format description.

    exponent_width : number of exponent bits
    fraction_width : number of fraction bits (excluding hidden bit)
    """

    exponent_width: int
    fraction_width: int
    subnormal_support: bool = False
    always_subnormal_rounding: bool = False

    def __post_init__(self) -> None:
        if self.exponent_width < 1:
            raise ValueError("FloatingPointType.exponent_width must be >= 1")
        if self.fraction_width < 0:
            raise ValueError("FloatingPointType.fraction_width must be >= 0")
        object.__setattr__(self, "width", self.width_total)

    @property
    def width_total(self) -> int:
        return 1 + self.exponent_width + self.fraction_width


class FloatingPoint(HDLComposite[FloatingPointType]):
    """Flat floating-point composite backed by a single Expr/Signal."""

    def __init__(
        self,
        ftype: FloatingPointType,
        name: Optional[str] = None,
        bits: Optional[ExprLike] = None,
        adder_cfg: Optional[AdderConfig] = None,
        mult_cfg: Optional[MultiplierConfig] = None,
    ):
        self._layout = ftype
        self.adder_cfg = adder_cfg
        self.mult_cfg = mult_cfg
        packed = ftype.to_hdl_type()
        self._bits: Expr = Wire(packed, name=name) if bits is None else fit_width(as_expr(bits), packed)

    # ---- Introspection ----
    @property
    def bits(self) -> Expr:
        return self._bits

    @property
    def typ(self) -> FloatingPointType:
        assert self._layout is not None
        return self._layout

    @property
    def ftype(self) -> FloatingPointType:
        """Alias for the numeric format."""
        return self.typ

    @property
    def exponent(self) -> Expr:
        lo = self.typ.fraction_width
        hi = lo + self.typ.exponent_width
        return self._bits[lo:hi]

    @property
    def fraction(self) -> Expr:
        return self._bits[0 : self.typ.fraction_width]

    @property
    def sign(self) -> Expr:
        return self._bits[self.width - 1]

    # ---- HDLComposite API ----
    def to_list_first_level(self) -> List[BitSerializable]:
        return [self._bits]

    # ---------------------------------
    # Floating-point add helper
    # ---------------------------------
    def add(self, other: "FloatingPoint") -> "FloatingPoint":
        if not isinstance(other, FloatingPoint):
            raise TypeError(f"Expected FloatingPoint, got {type(other)}")
        if self.typ != other.typ:
            raise ValueError("FloatingPoint add requires matching types")

        from spire.arithmetic.floating_point.float_add import FpAdd

        core = FpAdd(EW=self.typ.exponent_width, FW=self.typ.fraction_width, adder_cfg=self.adder_cfg, subnormals=self.typ.subnormal_support)

        core.io.a <<= self.bits
        core.io.b <<= other.bits

        return FloatingPoint(self.typ, bits=core.io.y, adder_cfg=self.adder_cfg, mult_cfg=self.mult_cfg)

    def __add__(self, other: "FloatingPoint") -> "FloatingPoint":
        return self.add(other)

    # ---------------------------------
    # Floating-point multiply helper
    # ---------------------------------
    def mul(self, other: "FloatingPoint") -> "FloatingPoint":
        if not isinstance(other, FloatingPoint):
            raise TypeError(f"Expected FloatingPoint, got {type(other)}")
        if self.typ != other.typ:
            raise ValueError("FloatingPoint multiply requires matching types")

        EW = self.typ.exponent_width
        FW = self.typ.fraction_width
        if self.typ.subnormal_support or self.typ.always_subnormal_rounding:
            from spire.arithmetic.floating_point.float_mult_sn import FpMulSN

            core = FpMulSN(
                EW=EW, FW=FW, mult_cfg=self.mult_cfg,
                subnormals=self.typ.subnormal_support,
                always_subnormal_rounding=self.typ.always_subnormal_rounding,
            )
        else:
            from spire.arithmetic.floating_point.float_mult import FpMul

            core = FpMul(EW=EW, FW=FW, mult_cfg=self.mult_cfg)

        core.io.a <<= self.bits
        core.io.b <<= other.bits

        return FloatingPoint(self.typ, bits=core.io.y, adder_cfg=self.adder_cfg, mult_cfg=self.mult_cfg)

    def __mul__(self, other: "FloatingPoint") -> "FloatingPoint":
        return self.mul(other)

    def __repr__(self) -> str:
        t = self.typ
        return f"FloatingPoint(exp={t.exponent_width}, frac={t.fraction_width})"
