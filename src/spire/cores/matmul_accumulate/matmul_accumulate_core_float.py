from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from spire.composite.array import Array, ArrayType
from spire.composite.floating_point import FloatingPointType
from spire.composite.record import CompositeRecord
from spire.arithmetic.int_arithmetic_config import AdderConfig, MultiplierConfig
from spire.construction import Input, Output
from spire.component import Component


@dataclass
class FpMMAcIO(CompositeRecord):
    A: Array  # dim_m x dim_k, FloatingPoint elements
    B: Array  # dim_k x dim_n, FloatingPoint elements
    C: Array  # dim_m x dim_n, FloatingPoint elements
    Y: Array  # dim_m x dim_n, FloatingPoint elements


@dataclass
class FpMMAcDims:
    dim_m: int
    dim_n: int
    dim_k: int


@dataclass
class FpMMAcCfg:
    dims: FpMMAcDims
    ftype: FloatingPointType
    adder_cfg: Optional[AdderConfig] = None
    mult_cfg: Optional[MultiplierConfig] = None


class FpMatmulAccumulateCore(Component):
    io: FpMMAcIO


class FpMatmulAccumulateComponent(FpMatmulAccumulateCore):

    def __init__(self, cfg: FpMMAcCfg) -> None:
        self.cfg = cfg
        ft = cfg.ftype.with_config(cfg.adder_cfg, cfg.mult_cfg)
        dims = cfg.dims
        self.A = Input(ArrayType(ft, dims.dim_m, dims.dim_k), name="a")
        self.B = Input(ArrayType(ft, dims.dim_k, dims.dim_n), name="b")
        self.C = Input(ArrayType(ft, dims.dim_m, dims.dim_n), name="c")
        self.Y = Output(ArrayType(cfg.ftype, dims.dim_m, dims.dim_n), name="y")

        self.elaborate()
        self.io = FpMMAcIO(A=self.A, B=self.B, C=self.C, Y=self.Y)

    def elaborate(self) -> None:
        dims = self.cfg.dims

        for i in range(dims.dim_m):
            for j in range(dims.dim_n):
                dot = None
                for k in range(dims.dim_k):
                    prod = self.A[i, k] * self.B[k, j]
                    dot = prod if dot is None else dot + prod
                self.Y[i, j] <<= dot + self.C[i, j]
