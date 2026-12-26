"""The emitted MLIR and Spire's Verilog describe the same hardware (formal check, see circt.py)."""
from __future__ import annotations

import re

import pytest

from spire import Component, Input, IORecord, Output, SInt, UInt
from spire.arithmetic.floating_point.float_mult import FpMul
from spire.cores.output_stationary_matmul import TiledMatmul, TiledMatmulConfig
from spire.structured import Fold, IRComposite, Scan, append, cons, drop, head, tail, take, zip_with
from spire.expr import Bool, Register, flat_emit, mux, reset_shared_cache
from spire.primitives import FIFOPrimitive, MemoryPrimitive, RamPrimitive, RomPrimitive
from testing.differential.harness import fresh_ir, gen_random_module, output_like
from testing.differential.test_leaf_conformance import BINARY_OPS, UNARY_OPS, WIDTH_PAIRS
from testing.differential.test_nested_shapes import SHAPES
from testing.riscv.rv32i import RV32ISimple

from .circt import check_equivalent, check_mlir_against_verilog, needs_circt

pytestmark = needs_circt


# ------------------------------------------------------------- expressions

def _typ(signed: bool, width: int):
    return SInt(width) if signed else UInt(width)


@pytest.mark.parametrize("op", BINARY_OPS)
def test_binary_operator(op, tmp_path):
    """All sign and width combinations of one operator, as the outputs of one design."""
    m = fresh_ir("leaf")
    for i, (wa, wb) in enumerate(WIDTH_PAIRS):
        for sa in (False, True):
            for sb in (False, True):
                k = f"{i}{int(sa)}{int(sb)}"
                output_like(m, BINARY_OPS[op](m.input(_typ(sa, wa), f"a{k}"), m.input(_typ(sb, wb), f"b{k}")), f"y{k}")
    check_equivalent(m, tmp_path)


@pytest.mark.parametrize("op", UNARY_OPS)
def test_unary_operator(op, tmp_path):
    m = fresh_ir("leaf")
    for w in (1, 2, 4):
        for s in (False, True):
            output_like(m, UNARY_OPS[op](m.input(_typ(s, w), f"a{w}{int(s)}")), f"y{w}{int(s)}")
    check_equivalent(m, tmp_path)


@pytest.mark.parametrize("build,flat", [pytest.param(b, f, id=b.__name__) for b, f, _ in SHAPES])
def test_nested_shape(build, flat, tmp_path):
    with flat_emit(flat):
        m = fresh_ir("nested")
        build(m)
        check_equivalent(m, tmp_path)


@pytest.mark.parametrize("seed", range(5000, 5025))
def test_random_circuit(seed, tmp_path):
    m, _ = gen_random_module(seed)
    check_equivalent(m, tmp_path)


def test_multibit_selector_and_wide_constant(tmp_path):
    m = fresh_ir("dut")
    a, sel = m.input(UInt(100), "a"), m.input(UInt(3), "sel")
    output_like(m, mux(sel, a, (1 << 99) + 5), "y")
    check_equivalent(m, tmp_path)


@pytest.mark.parametrize("node", [Fold, Scan])
def test_structured_iteration(node, tmp_path):
    """The Kogge-Stone adder of docs/README_structured_ir.md; `carries` is a slice that keeps a dimension."""
    def combine(hi, lo):
        g, p, g2, p2 = head(hi), head(tail(hi)), head(lo), head(tail(lo))
        return cons(g | (p & g2), cons(p & p2, []))

    def level(acc, dist):
        return append(take(dist, acc), zip_with(combine, drop(dist, acc), acc))

    m = fresh_ir("adder")
    x, y = m.input(UInt(5), "x"), m.input(UInt(5), "y")
    levels = node(level, IRComposite([[x[k] & y[k], x[k] ^ y[k]] for k in range(5)]), [1, 2, 4])
    last = () if node is Fold else (3,)   # a scan holds every accumulator, the initial one first
    output_like(m, IRComposite([x[0] ^ y[0]] + [x[k] ^ y[k] ^ levels[(*last, k - 1, 0)] for k in range(1, 5)]), "s")
    output_like(m, levels[(*last, slice(None), 0)], "carries")
    check_equivalent(m, tmp_path)


# ------------------------------------------------------------- state

class _Dut(Component):
    """A component from an IO record and a function that wires it."""

    def __init__(self, wire, **io):
        self.io = IORecord(**io)
        self._wire = wire
        self.elaborate()

    def elaborate(self):
        self._wire(self.io)


def _expose(make):
    """A design whose ports are the ports of the component returned by `make`."""
    reset_shared_cache()
    inner = make()
    ports = {s.name: (Input if s.kind == "input" else Output)(s.typ) for s in inner.get_ios().signals()}

    def wire(io):
        for s in inner.get_ios().signals():
            dst, src = (s, getattr(io, s.name)) if s.kind == "input" else (getattr(io, s.name), s)
            dst <<= src

    return _Dut(wire, **ports).to_ir("dut")


@pytest.mark.parametrize("resettable", [True, False])
def test_registers(resettable, tmp_path):
    def wire(io):
        count = Register(UInt(4), init=9 if resettable else None, reset=resettable)
        level = Register(SInt(5), init=-3 if resettable else None, reset=resettable)
        plain = Register(UInt(4), reset=False)
        count <<= count + 1
        level <<= mux(io.en, io.d, level)
        plain <<= count
        io.count <<= count
        io.level <<= level
        io.plain <<= plain

    reset_shared_cache()
    dut = _Dut(wire, en=Input(Bool()), d=Input(SInt(3)), count=Output(UInt(4)), level=Output(SInt(8)),
               plain=Output(UInt(4)))
    check_equivalent(dut.to_ir("dut"), tmp_path, steps=6)


INIT = [0x11, 0xA2, 0x33, 0xC4, 0x55]
MEMORIES = {
    "ram": lambda: RamPrimitive(UInt(8), 4),
    "ram_depth_1": lambda: RamPrimitive(UInt(8), 1),
    "ram_depth_3": lambda: RamPrimitive(UInt(8), 3),
    "ram_registered_read": lambda: RamPrimitive(UInt(8), 4, registered_read=True),
    "ram_multi_port": lambda: RamPrimitive(UInt(4), 4, num_read_ports=2, num_write_ports=2),
    "ram_masked": lambda: RamPrimitive(UInt(8), 4, num_write_ports=2, mask_chunks=4),
    "ram_rw_write_first": lambda: RamPrimitive(UInt(4), 4, num_read_ports=0, num_write_ports=0, rw_ports=2,
                                               read_under_write="writeFirst"),
    "ram_init": lambda: RamPrimitive(UInt(8), 4, num_write_ports=2, init=INIT[:4]),
    "ram_init_masked": lambda: RamPrimitive(UInt(8), 4, num_write_ports=2, mask_chunks=2, init=INIT[:4]),
    "ram_init_depth_5": lambda: RamPrimitive(UInt(8), 5, init=INIT),
    "memory_reset_arm": lambda: MemoryPrimitive(UInt(8), 4, with_reset_arm=True, reset_value=0x5A),
    "memory_reset_arm_init": lambda: MemoryPrimitive(UInt(8), 4, with_reset_arm=True, init=INIT[:4],
                                                     registered_read=True),
    "rom": lambda: RomPrimitive(UInt(8), 4, INIT[:4]),
    "rom_depth_5": lambda: RomPrimitive(UInt(8), 5, INIT),
    "rom_registered_read": lambda: RomPrimitive(SInt(8), 4, [-1, 2, -128, 127], registered_read=True),
    "fifo": lambda: FIFOPrimitive(UInt(4), 4),
}


@pytest.mark.parametrize("name", MEMORIES)
def test_memory(name, tmp_path):
    check_equivalent(_expose(MEMORIES[name]), tmp_path, steps=7, memories=True)


# ------------------------------------------------------------- designs

def test_floating_point_multiplier(tmp_path):
    reset_shared_cache()
    check_equivalent(FpMul(EW=4, FW=3).to_ir("dut"), tmp_path)


def test_rv32i(tmp_path):
    reset_shared_cache()
    check_equivalent(RV32ISimple().to_ir("dut"), tmp_path, induction=True)


def test_tiled_matmul(tmp_path):
    reset_shared_cache()
    dut = TiledMatmul(TiledMatmulConfig(M=2, N=2, K=2, T=1, in_width=2))
    check_equivalent(dut.to_ir("dut"), tmp_path, steps=5, memories=True)


# ------------------------------------------------------------- the check itself

@pytest.mark.parametrize("other", [[*INIT[:3], 0], [0, *INIT[1:4]]])
@pytest.mark.parametrize("make", [lambda init: RomPrimitive(UInt(8), 4, init),
                                  lambda init: RamPrimitive(UInt(8), 4, init=init)], ids=["rom", "ram"])
def test_bounded_check_detects_a_difference(make, other, tmp_path):
    gate, gold = _expose(lambda: make(INIT[:4])), _expose(lambda: make(other))
    gate.name, gold.name = "gate", "gold"
    with pytest.raises(AssertionError, match="proof did fail"):
        check_mlir_against_verilog(gate.to_mlir(), gold.to_verilog(), tmp_path, steps=2, memories=True)


@pytest.mark.parametrize("old,new,error", [
    ("comb.add", "comb.sub", "unproven .equiv cells in"),
    ("comb.icmp ult", "comb.icmp slt", "unproven .equiv cells in"),
    ("reset async", "reset sync", "unproven .equiv cells in"),
    (r"(%pc = seq.firreg .*) : i32", r"\1 preset 4 : i32", "proof did fail"),   # start value: beyond induction
])
def test_induction_detects_a_difference(old, new, error, tmp_path):
    reset_shared_cache()
    ir = RV32ISimple().to_ir("gate")
    mlir = ir.to_mlir()
    mutated, count = re.subn(old, new, mlir, count=1)
    assert count == 1
    ir.name = "gold"
    with pytest.raises(AssertionError, match=error):
        check_mlir_against_verilog(mutated, ir.to_verilog(), tmp_path, induction=True)


@pytest.mark.parametrize("registered", [False, True])
def test_reused_definitions_and_inline_rtl(registered, tmp_path):
    from testing.test_hierarchy import Acc, Pair, Tile

    top = Pair((Acc if registered else Tile).define())
    mlir = top.to_ir("gate").to_mlir()
    assert "hw.instance" in mlir
    for inline in (False, True):
        rtl = top.to_verilog("gold", inline=inline)
        check_mlir_against_verilog(mlir, rtl, tmp_path, steps=4 if registered else 1,
                                   induction=registered and not inline)


def test_registered_feedback(tmp_path):
    from testing.test_generate_for import Ring

    top = Ring()
    for inline in (False, True):
        mlir = top.to_ir("gate").to_mlir(inline=inline)
        assert mlir.count("hw.instance") == (0 if inline else 3)
        check_mlir_against_verilog(mlir, top.to_verilog("gold", inline=not inline), tmp_path, steps=6)


def test_changed_child_cannot_hide_behind_same_module_name(tmp_path):
    from testing.test_hierarchy import Inc, Pair

    top = Pair(Inc.define())
    mlir = top.to_ir("gate").to_mlir().replace("comb.add", "comb.sub")
    with pytest.raises(AssertionError, match="proof did fail"):
        check_mlir_against_verilog(mlir, top.to_verilog("gold"), tmp_path)
