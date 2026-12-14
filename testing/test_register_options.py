"""Register options: ``reset=False`` (the reset does not load it) and ``keep=True`` (synthesis keeps the flop).

Checked where each has an opinion: the emitted always blocks, the constructor's refusals, the Python simulator's
reset semantics (both kinds of reset), the AIGER export (round-tripped through the importer), Yosys (plain copies
of one value merge, kept copies do not), and -- where Verilator is installed -- the emitted RTL replayed against
the Python simulator's trace for every reset style, with a mid-run reset that tells the options apart.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile

import pytest

from spire import Bool, Component, ImportedComponent, Input, IORecord, Output, Reset, Simulator, UInt
from spire.expr import Register, cat, reset_shared_cache
from spire.ir import Netlist
from spire.verilog_testbench import TestbenchGenSimulator

STYLES = [
    Reset(),
    Reset.sync(),
    Reset.asynchronous(active_low=True),
    Reset.sync(active_low=True, name="rst_ni"),
]
IDS = ["async-high", "sync-high", "async-low", "sync-low-rst_ni"]


class _Mixed(Component):
    """A counter the reset loads (init 5), one it does not (`free`), and two kept copies of `en`."""

    def __init__(self):
        self.io = IORecord(en=Input(Bool()), q=Output(UInt(4)), f=Output(UInt(4)), k=Output(UInt(2)))
        self.elaborate()

    def elaborate(self):
        en = self.io.en
        cnt = Register(UInt(4), init=5, name="cnt")
        cnt <<= cnt + en
        free = Register(UInt(4), name="free", reset=False)
        free <<= free + en
        k0 = Register(Bool(), init=0, name="k0", keep=True)
        k0 <<= en
        k1 = Register(Bool(), name="k1", reset=False, keep=True)
        k1 <<= en
        self.io.q <<= cnt
        self.io.f <<= free
        self.io.k <<= cat(k0, k1)


class _Plain(Component):
    """The same counter with no option at all: what every design written before the options emits."""

    def __init__(self):
        self.io = IORecord(en=Input(Bool()), q=Output(UInt(4)))
        self.elaborate()

    def elaborate(self):
        r = Register(UInt(4), init=5, name="cnt")
        r <<= r + self.io.en
        self.io.q <<= r


def _mixed(style, name="mix"):
    reset_shared_cache()
    return _Mixed().to_netlist(name=name, with_reset=style)


def _blocks(text):
    """Each always block's header line and the names it assigns, in order."""
    out = []
    for m in re.finditer(r"^  ((?:\(\* keep \*\) )?always @\([^)]*\)) begin\n(.*?)^  end$", text, re.S | re.M):
        body = m.group(2)
        reset_arm = re.search(r"if \(!?\w+\) begin\n(.*?)end else begin", body, re.S)
        out.append((m.group(1), sorted(set(re.findall(r"(\w+) <=", body))),
                    sorted(set(re.findall(r"(\w+) <=", reset_arm.group(1)))) if reset_arm else []))
    return out


# --- construction --------------------------------------------------------------------------------------------------

def test_defaults():
    reset_shared_cache()
    r = Register(UInt(4))
    assert (r._reset, r._keep) == (True, False)


def test_a_register_without_reset_takes_no_init():
    reset_shared_cache()
    with pytest.raises(ValueError, match="no init"):
        Register(UInt(4), init=3, reset=False)
    r = Register(UInt(4), reset=False)
    with pytest.raises(ValueError, match="reset=False"):
        r.set_init(1)


def test_netlist_reg_takes_the_options():
    m = Netlist("n", with_clock=True, with_reset=Reset.sync())
    a = m.input(UInt(4), "a")
    r = m.reg(UInt(4), "r", reset=False, keep=True)
    y = m.output(UInt(4), "y")
    r <<= a
    y <<= r
    assert _blocks(m.to_verilog()) == [("(* keep *) always @(posedge clk)", ["r"], [])]


# --- emission ------------------------------------------------------------------------------------------------------

def test_a_design_without_options_emits_the_one_block_it_always_did():
    reset_shared_cache()
    text = _Plain().to_verilog(name="cnt", with_reset=Reset.sync())
    assert "(* keep *)" not in text
    assert _blocks(text) == [("always @(posedge clk)", ["cnt"], ["cnt"])]


@pytest.mark.parametrize("style", STYLES, ids=IDS)
def test_emitted_blocks(style):
    text = _mixed(style).to_verilog()
    clock_only = "always @(posedge clk)"
    assert _blocks(text) == [
        (f"always @({style.sensitivity('clk')})", ["cnt"], ["cnt"]),      # the reset loads it
        (clock_only, ["free"], []),                                         # reset=False: clock alone
        (f"(* keep *) always @({style.sensitivity('clk')})", ["k0"], ["k0"]),  # keep, with its reset arm
        (f"(* keep *) {clock_only}", ["k1"], []),                           # keep, no reset
    ]


def test_without_a_reset_port_every_register_is_in_the_clock_block():
    reset_shared_cache()
    text = _Mixed().to_verilog(name="mix", with_reset=False)
    assert _blocks(text) == [
        ("always @(posedge clk)", ["cnt", "free"], []),
        ("(* keep *) always @(posedge clk)", ["k0"], []),
        ("(* keep *) always @(posedge clk)", ["k1"], []),
    ]


# --- the Python simulator ------------------------------------------------------------------------------------------

def _counted(style):
    sim = Simulator(_mixed(style))
    sim.reset(True)
    sim.step()
    sim.deassert_reset()
    sim.set("en", 1)
    sim.step(3)
    assert (sim.get("q"), sim.get("f")) == (8, 3)
    return sim


@pytest.mark.parametrize("style", STYLES, ids=IDS)
def test_the_reset_leaves_a_free_register_alone(style):
    sim = _counted(style)
    sim.reset(True)
    if style.is_async:
        assert (sim.get("q"), sim.get("f")) == (5, 3)       # init at once; `free` untouched
    sim.step()
    assert (sim.get("q"), sim.get("f")) == (5, 4)           # in reset `cnt` holds init, `free` still counts
    assert sim.peek_next("free") == 5 and sim.peek_next("cnt") == 5
    sim.deassert_reset()
    sim.step()
    assert (sim.get("q"), sim.get("f")) == (6, 5)


# --- AIGER ---------------------------------------------------------------------------------------------------------

def test_aiger_export_gives_a_free_register_no_reset_term():
    reset_shared_cache()
    aag = _Mixed().to_aag(name="mix", with_reset=Reset.sync(name="reset"))
    reset_shared_cache()
    imported = ImportedComponent(IORecord(reset=Input(Bool()), en=Input(Bool()), q=Output(UInt(4)),
                                          f=Output(UInt(4)), k=Output(UInt(2)))).from_aag_lines(aag)
    sim = Simulator(imported)
    sim.set("reset", 0)
    sim.set("en", 1)
    sim.step(2)
    assert (sim.get("q"), sim.get("f")) == (2, 2)            # AIGER latches start at 0
    sim.set("reset", 1)
    sim.step()
    assert (sim.get("q"), sim.get("f")) == (5, 3)            # the reset mux on `cnt` only


# --- synthesis: kept copies survive opt_merge -----------------------------------------------------------------------

class _Copies(Component):
    """Four registers of one input, each the enable of a quarter of a 4-bit register: copies of one value,
    each driving part of its fan-out -- the case `keep` is for."""

    def __init__(self, keep):
        self.keep = keep
        self.io = IORecord(e=Input(Bool()), d=Input(UInt(4)), q=Output(UInt(4)))
        self.elaborate()

    def elaborate(self):
        from spire.expr import mux
        bits = []
        for i in range(4):
            en = Register(Bool(), init=0, name=f"en{i}", keep=self.keep)
            en <<= self.io.e
            b = Register(Bool(), name=f"q{i}", reset=False)
            b <<= mux(en, self.io.d[i], b)
            bits.append(b)
        self.io.q <<= cat(*bits)


def _flops(verilog):
    """Flip-flop cells after a flat generic `synth`, all types summed."""
    from pyosys import libyosys as ys
    with tempfile.TemporaryDirectory() as tmp:
        src, stat = os.path.join(tmp, "c.v"), os.path.join(tmp, "stat.json")
        with open(src, "w") as f:
            f.write(verilog)
        ys.run_pass("design -reset")
        ys.run_pass(f"read_verilog {src}")
        ys.run_pass("synth -flatten -noabc -top c")
        ys.run_pass(f"tee -q -o {stat} stat -json")
        with open(stat) as f:
            cells = json.load(f)["modules"]["\\c"]["num_cells_by_type"]
    return sum(n for t, n in cells.items() if "DFF" in t)


@pytest.mark.parametrize("keep,expected", [(True, 4 + 4), (False, 4 + 1)], ids=["kept", "plain"])
def test_yosys_keeps_kept_copies_and_merges_plain_ones(keep, expected):
    """Kept, the four enables survive a flat synthesis as four flops; plain, opt_merge folds them into one."""
    pytest.importorskip("pyosys")
    reset_shared_cache()
    text = _Copies(keep).to_verilog(name="c", with_reset=Reset.sync())
    assert text.count("(* keep *)") == (4 if keep else 0)
    assert _flops(text) == expected


# --- the emitted RTL against the Python simulator, under Verilator ---------------------------------------------------

def _trace(style):
    m = _mixed(style)
    tb = TestbenchGenSimulator(m)
    tb.reset(True)
    tb.step()
    tb.eval()
    tb.deassert_reset()
    tb.set("en", 1)
    tb.step(3)
    tb.eval()
    tb.reset(True)
    tb.eval()
    tb.step()
    tb.eval()
    tb.deassert_reset()
    tb.step()
    tb.eval()
    return m, tb


def _verilate(tmp_path, rtl, tb_text):
    (tmp_path / "mix.v").write_text(rtl)
    (tmp_path / "tb.v").write_text(tb_text)
    build = subprocess.run(["verilator", "--binary", "--timing", "-Wno-fatal", "--top-module", "mix_tb",
                            "-Mdir", str(tmp_path / "obj"), str(tmp_path / "tb.v"), str(tmp_path / "mix.v")],
                           capture_output=True, text=True, timeout=600)
    assert build.returncode == 0, build.stderr[-2000:]
    return subprocess.run([str(tmp_path / "obj" / "Vmix_tb")], capture_output=True, text=True, timeout=60)


needs_verilator = pytest.mark.skipif(shutil.which("verilator") is None, reason="verilator not installed")


@needs_verilator
@pytest.mark.parametrize("style", STYLES, ids=IDS)
def test_emitted_rtl_matches_the_simulator(tmp_path, style):
    m, tb = _trace(style)
    run = _verilate(tmp_path, m.to_verilog(), tb.to_testbench_str(dump_vcd=False))
    assert run.returncode == 0, (run.stdout + run.stderr)[-2000:]


@needs_verilator
def test_the_replay_catches_a_free_register_emitted_with_a_reset(tmp_path):
    """The check above can fail: `free` moved into the reset arm clears at the mid-run reset."""
    m, tb = _trace(Reset.sync())
    good = m.to_verilog()
    rtl = re.sub(r"(  always @\(posedge clk\) begin\n)    free <= ([^;]*);\n",
                 r"\1    if (rst) free <= 4'd0; else free <= \2;\n", good, count=1)
    assert rtl != good
    run = _verilate(tmp_path, rtl, tb.to_testbench_str(dump_vcd=False))
    assert run.returncode != 0 and "Expected f=" in run.stdout + run.stderr
