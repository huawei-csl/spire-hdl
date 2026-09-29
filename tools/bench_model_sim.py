"""Simulation time of a matmul-accumulate core built as its implementation vs as its ``model()``.

Four configurations: {plain per-product core, fused compressor-tree core} x {``elaborate()``, ``model()``}. The
model is the same for both cores — one ``*``/``+`` node per term — so it also serves as the differential reference
between the two implementations. Under ``build_context(variant="model")`` only the model graph is constructed
and lowered; the emitted Verilog is asserted identical with and without a ``model()`` on the class.

    python tools/bench_model_sim.py [--dim 4] [--width 8] [--vectors 20]
"""
from __future__ import annotations

import argparse
import time

from spire import Simulator, VerifiedComponent, build_context
from spire.arithmetic.int_arithmetic_config import AdderConfig, MultiplierOption, TwoInputAritEncodings
from spire.arithmetic.int_arithmetic_config import MultiplierConfig as PlainMultiplierConfig
from spire.arithmetic.int_multipliers.eval.multiplier_stage_options_demo_lib import FSAOption, PPAOption, PPGOption
from spire.arithmetic.int_multipliers.eval.testvector_generation import Encoding
from spire.composite.array import Array
from spire.cores.matmul_accumulate import matmul_accumulate_core as plain
from spire.cores.matmul_accumulate import matmul_accumulate_core_fused as fused
from spire.cores.matmul_accumulate.matmul_test_vectors import generate_matmul_vectors
from spire.expr import Signal, reset_shared_cache
from spire.helpers import run_vectors_on_simulator

ENCODING = Encoding.twos_complement


def _model_matmul(self) -> None:
    """One multiply and one add per term: y_ij = sum_k a_ik * b_kj + c_ij on SInt carriers. Runs in place of
    elaborate(), so it creates the output signals the same way (the cores assemble self.io after build())."""
    rows = []
    for i in range(self.cfg.dims.dim_m):
        row = []
        for j in range(self.cfg.dims.dim_n):
            acc = self.C[i, j]
            for k in range(self.cfg.dims.dim_k):
                acc = acc + self.A[i, k] * self.B[k, j]
            y = Signal(name=f"y_{i}_{j}", typ=self.io_hdl_type(self.y_width), kind="output")
            y <<= acc
            row.append(y)
        rows.append(Array(row))
    self.Y = Array(rows)


class PlainMatmul(plain.MatmulAccumulateComponent):
    """Per-product stage-based multipliers (Baugh-Wooley / Wallace / ripple) + adder tree."""


class PlainMatmulWithModel(PlainMatmul, VerifiedComponent):
    y_width = 0                     # output width of the implementation core, set by build() below
    model = _model_matmul


class FusedMatmul(fused.MatmulAccumulateComponent):
    """All partial products, corrections and the c term in one compressor tree."""


class FusedMatmulWithModel(FusedMatmul, VerifiedComponent):
    y_width = 0
    model = _model_matmul


def _cfg(kind: str, dim: int, width: int):
    dims = plain.MMAcDims(dim_m=dim, dim_n=dim, dim_k=dim)
    c_width = plain.max_y_width_unsigned(width, width, dim, include_carry_from_add=False)
    widths = plain.MMAcWidths(a_width=width, b_width=width, c_width=c_width)
    if kind == "plain":
        return plain.MMAcCfg(
            dims=dims, widths=widths,
            mult_cfg=PlainMultiplierConfig(
                multiplier_opt=MultiplierOption.STAGE_BASED_MULTIPLIER,
                encodings=TwoInputAritEncodings.with_enc(ENCODING),
                ppg_opt=PPGOption.BAUGH_WOOLEY, ppa_opt=PPAOption.WALLACE_TREE, fsa_opt=FSAOption.RIPPLE_CARRY),
            add_cfg=AdderConfig(fsa_opt=FSAOption.RIPPLE_CARRY, encoding=ENCODING))
    return fused.MMAcFusedCfg(
        dims=dims, widths=widths, encoding=ENCODING,
        mult_cfg=fused.MultiplierConfig(
            ppg_opt=PPGOption.BAUGH_WOOLEY, ppa_opt=PPAOption.WALLACE_TREE, fsa_opt=FSAOption.RIPPLE_CARRY))


def build(kind: str, dim: int, width: int, *, with_model: bool = True, variant: str = "impl"):
    """Construct one core; returns (core, construction seconds). SInt carriers: `*`/`+` in the model are signed."""
    reset_shared_cache()
    cls = {("plain", False): PlainMatmul, ("plain", True): PlainMatmulWithModel,
           ("fused", False): FusedMatmul, ("fused", True): FusedMatmulWithModel}[kind, with_model]
    t0 = time.perf_counter()
    with build_context(variant):
        core = cls(_cfg(kind, dim, width), signed_io_type=True)
    return core, time.perf_counter() - t0


def run(core, vectors):
    t0 = time.perf_counter()
    sim = Simulator(core)
    t_lower = time.perf_counter() - t0
    t0 = time.perf_counter()
    run_vectors_on_simulator(sim, vectors, use_signed=False, raise_on_fail=True, print_on_pass=False)
    return len(sim.m._signals), t_lower, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=4)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--vectors", type=int, default=20)
    args = ap.parse_args()

    rows = []
    for kind in ("plain", "fused"):
        impl, t_impl = build(kind, args.dim, args.width, with_model=False)
        modelled, _ = build(kind, args.dim, args.width)
        assert impl.to_verilog("mm") == modelled.to_verilog("mm"), "a model() must not change the emitted RTL"
        type(modelled).y_width = impl.Y[0, 0].typ.width
        model, t_model = build(kind, args.dim, args.width, variant="model")
        assert model.to_netlist().variant == "model"
        vectors = generate_matmul_vectors(impl, encoding=ENCODING, num_vectors=args.vectors)
        rows.append((kind, "impl", t_impl, *run(modelled, vectors)))
        rows.append((kind, "model", t_model, *run(model, vectors)))

    n = args.vectors
    print(f"\n{args.dim}x{args.dim}x{args.dim} matmul-accumulate, {args.width}-bit two's complement, {n} vectors\n")
    print(f"{'core':<7} {'graph':<6} {'signals':>8} {'construct [s]':>13} {'lower [s]':>10} {'run [s]':>9} "
          f"{'per vector [ms]':>16} {'speedup':>8} {'incl. build':>12}")
    base = {}
    for kind, graph, tc, nsig, tl, tr in rows:
        if graph == "impl":
            base[kind] = (tc + tl, tr)
        eb, er = base[kind]
        print(f"{kind:<7} {graph:<6} {nsig:>8} {tc:>13.3f} {tl:>10.3f} {tr:>9.3f} {1e3 * tr / n:>16.2f} "
              f"{er / tr:>7.1f}x {(eb + er) / (tc + tl + tr):>11.1f}x")
    print("\nspeedup = impl run / model run (vectors only); incl. build also counts construction and Simulator()\n"
          "lowering — under build_context(variant=\"model\") only the model graph is ever constructed.")


if __name__ == "__main__":
    main()
