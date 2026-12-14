"""The reset is configurable: synchronous or asynchronous, active high or low, any port name (spire.reset.Reset).

Checked at every layer that has an opinion about the reset: the emitted always block, the reserved port names,
the Python simulator's semantics, the AIGER export (round-tripped through the importer), the custom-Verilog
FIFOs, both testbench generators, and -- where Verilator is installed -- the emitted RTL replayed against the
Python simulator's own trace for every style.
"""
import shutil
import subprocess

import pytest

from spire import Bool, Component, ImportedComponent, Input, IORecord, Output, Reset, Simulator, UInt
from spire.design_db.verify_sim import _tb_text
from spire.expr import Register, reset_shared_cache
from spire.ir import Netlist
from spire.primitives.primitive_fifo import FIFOPrimitive
from spire.primitives.primitive_fifo_via_reg import FIFOPrimitive_via_reg
from spire.verilog_testbench import TestbenchGenSimulator

STYLES = [
    Reset(),
    Reset.sync(),
    Reset.asynchronous(active_low=True),
    Reset.sync(active_low=True, name="rst_ni"),
]
IDS = ["async-high", "sync-high", "async-low", "sync-low-rst_ni"]


class _Counter(Component):
    """4-bit counter with a non-zero init, so 'reset' and 'power-on zero' are told apart."""

    def __init__(self):
        self.io = IORecord(en=Input(Bool()), q=Output(UInt(4)))
        self.elaborate()

    def elaborate(self):
        r = Register(UInt(4), init=5)
        r <<= r + self.io.en
        self.io.q <<= r


def _counter(style, name="cnt"):
    reset_shared_cache()
    return _Counter().to_netlist(name=name, with_reset=style)


def _always_lines(text):
    return [line.strip() for line in text.splitlines() if "always" in line or line.strip().startswith("if (")]


# --- the value itself --------------------------------------------------------------------------------------------

def test_defaults_and_port_names():
    assert Reset() == Reset("async", False, None)
    assert Reset().port_name == "rst" and Reset(active_low=True).port_name == "rst_n"
    assert Reset.sync(name="srst").port_name == "srst"
    assert (Reset().asserted_level, Reset(active_low=True).asserted_level) == (1, 0)


@pytest.mark.parametrize("bad", [dict(kind="level"), dict(name="1rst"), dict(name="clk")])
def test_invalid_styles_are_refused(bad):
    with pytest.raises(ValueError):
        Reset(**bad)


def test_with_reset_rejects_other_types():
    with pytest.raises(TypeError):
        _Counter().to_netlist(with_reset="sync")


# --- emission ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("style,expected", [
    (Reset(), ["always @(posedge clk or posedge rst) begin", "if (rst) begin"]),
    (Reset.sync(), ["always @(posedge clk) begin", "if (rst) begin"]),
    (Reset.asynchronous(active_low=True), ["always @(posedge clk or negedge rst_n) begin", "if (!rst_n) begin"]),
    (Reset.sync(active_low=True, name="rst_ni"), ["always @(posedge clk) begin", "if (!rst_ni) begin"]),
], ids=IDS)
def test_emitted_always_block(style, expected):
    m = _counter(style)
    text = m.to_verilog()
    assert _always_lines(text) == expected
    assert [p.name for p in m._ports][:2] == ["clk", style.port_name]


def test_true_is_the_default_style_byte_for_byte():
    assert _counter(True).to_verilog() == _counter(Reset()).to_verilog()


def test_netlist_constructor_takes_a_style():
    m = Netlist("n", with_clock=True, with_reset=Reset.sync(name="srst"))
    a = m.input(UInt(4), "a")
    r = m.reg(UInt(4), "r", init=0)
    y = m.output(UInt(4), "y")
    r <<= a
    y <<= r
    assert _always_lines(m.to_verilog()) == ["always @(posedge clk) begin", "if (srst) begin"]


def test_a_second_style_on_the_same_module_is_refused():
    m = _counter(Reset.sync())
    with pytest.raises(ValueError, match="already has"):
        m._attach_clock_reset(True, Reset())


# --- reserved names ------------------------------------------------------------------------------------------------

class _HasRstPort(Component):
    def __init__(self, port="rst"):
        self.io = IORecord(**{port: Input(Bool())}, q=Output(UInt(1)))
        self.elaborate()

    def elaborate(self):
        r = Register(UInt(1), init=0)
        r <<= list(self.io.to_list())[0]
        self.io.q <<= r


def test_a_data_port_named_rst_is_allowed_when_the_reset_has_another_name():
    reset_shared_cache()
    m = _HasRstPort("rst").to_netlist(with_reset=Reset.sync(active_low=True, name="rst_ni"))
    assert [p.name for p in m._ports] == ["clk", "rst_ni", "rst", "q"]


def test_a_data_port_named_like_the_reset_is_refused():
    reset_shared_cache()
    with pytest.raises(ValueError, match="framework|with_clock"):
        _HasRstPort("rst_ni").to_netlist(with_reset=Reset.sync(name="rst_ni"))


# --- the Python simulator ------------------------------------------------------------------------------------------

def _advanced(style):
    sim = Simulator(_counter(style))
    sim.reset(True)
    sim.step()
    sim.deassert_reset()
    sim.set("en", 1)
    sim.step(3)
    assert sim.get("q") == 8
    return sim


@pytest.mark.parametrize("style", [s for s in STYLES if s.is_async], ids=["async-high", "async-low"])
def test_async_assertion_loads_init_without_an_edge(style):
    sim = _advanced(style)
    sim.reset(True)
    assert sim.get("q") == 5


@pytest.mark.parametrize("style", [s for s in STYLES if not s.is_async], ids=["sync-high", "sync-low"])
def test_sync_assertion_waits_for_the_edge(style):
    sim = _advanced(style)
    sim.reset(True)
    assert sim.get("q") == 8
    sim.step()
    assert sim.get("q") == 5
    sim.step()                         # held: stays in reset
    assert sim.get("q") == 5
    sim.deassert_reset()
    sim.step()
    assert sim.get("q") == 6


def test_active_low_pin_levels_and_driving_the_pin_directly():
    style = Reset.sync(active_low=True, name="rst_ni")
    sim = _advanced(style)
    assert sim.get("rst_ni") == 1                  # deasserted is high
    sim.set("rst_ni", 0)                           # driving the pin low is asserting it
    sim.step()
    assert sim.get("q") == 5
    sim.reset(False)
    assert sim.get("rst_ni") == 1


def test_simulator_lowers_a_component_with_a_style():
    reset_shared_cache()
    sim = Simulator(_Counter(), with_reset=Reset.sync())
    assert sim.m.reset_style == Reset.sync()
    with pytest.raises(ValueError):
        Simulator(_counter(Reset()), with_reset=Reset.sync())


# --- AIGER ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("style,pin", [(Reset.sync(name="reset"), "reset"),
                                       (Reset.sync(active_low=True, name="reset_n"), "reset_n")],
                         ids=["high", "low"])
def test_aiger_export_keys_the_latches_on_the_asserted_level(style, pin):
    """Round trip: export, re-import (the reset pin comes back as a data input), simulate."""
    reset_shared_cache()
    aag = _Counter().to_aag(name="cnt", with_reset=style)
    reset_shared_cache()
    imported = ImportedComponent(IORecord(**{pin: Input(Bool())}, en=Input(Bool()), q=Output(UInt(4)))).from_aag_lines(aag)
    sim = Simulator(imported)
    on, off = style.asserted_level, style.deasserted_level
    sim.set(pin, on)
    sim.set("en", 0)
    sim.step()
    assert sim.get("q") == 5                       # init, through the latch's reset mux
    sim.set(pin, off)
    sim.set("en", 1)
    sim.step()
    assert sim.get("q") == 6


# --- custom-Verilog primitives ---------------------------------------------------------------------------------------

def _fifo_top(cls):
    class _FifoTop(Component):
        def __init__(self):
            self.io = IORecord(push=Input(Bool()), pop=Input(Bool()), din=Input(UInt(8)),
                               dout=Output(UInt(8)), empty=Output(Bool()))
            self.elaborate()

        def elaborate(self):
            fifo = cls(UInt(8), depth=4)
            fifo.io.push <<= self.io.push
            fifo.io.pop <<= self.io.pop
            fifo.io.din <<= self.io.din
            self.io.dout <<= fifo.io.dout
            self.io.empty <<= fifo.io.empty

    reset_shared_cache()
    return _FifoTop()


@pytest.mark.parametrize("cls", [FIFOPrimitive, FIFOPrimitive_via_reg])
def test_fifo_blocks_follow_the_module_style(cls):
    text = _fifo_top(cls).to_verilog(name="f", with_reset=Reset.sync(active_low=True, name="rst_ni"))
    assert "posedge rst" not in text and "(rst)" not in text
    assert "if (!rst_ni) begin" in text
    assert "or negedge" not in text                # synchronous: the reset is not in a sensitivity list
    default = _fifo_top(cls).to_verilog(name="f", with_reset=True)
    assert "always @(posedge clk or posedge rst) begin" in default and "if (rst) begin" in default


# --- testbench generators ------------------------------------------------------------------------------------------

def test_replay_testbench_starts_an_active_low_reset_deasserted():
    tb = TestbenchGenSimulator(_counter(Reset.asynchronous(active_low=True)))
    tb.reset(True)
    tb.step()
    text = tb.to_testbench_str(dump_vcd=False)
    first = text.index("rst_n = 1'b1;")
    assert first < text.index("rst_n = 1'b0;")


def test_design_db_testbench_holds_an_active_low_reset_low():
    text = _tb_text("gen", [], [], "clk", "rst_ni", rst_active_low=True)
    assert text.index("rst_i = 0;") < text.index("rst_i = 1;")
    high = _tb_text("gen", [], [], "clk", "rst", rst_active_low=False)
    assert high.index("rst_i = 1;") < high.index("rst_i = 0;")


# --- the emitted RTL against the Python simulator, under Verilator ---------------------------------------------------

def _trace(style):
    """Reset, count, assert reset mid-run (async shows init at once, sync at the next edge), release."""
    m = _counter(style)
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
    (tmp_path / "cnt.v").write_text(rtl)
    (tmp_path / "tb.v").write_text(tb_text)
    build = subprocess.run(["verilator", "--binary", "--timing", "-Wno-fatal", "--top-module", "cnt_tb",
                            "-Mdir", str(tmp_path / "obj"), str(tmp_path / "tb.v"), str(tmp_path / "cnt.v")],
                           capture_output=True, text=True, timeout=600)
    assert build.returncode == 0, build.stderr[-2000:]
    return subprocess.run([str(tmp_path / "obj" / "Vcnt_tb")], capture_output=True, text=True, timeout=60)


needs_verilator = pytest.mark.skipif(shutil.which("verilator") is None, reason="verilator not installed")


@needs_verilator
@pytest.mark.parametrize("style", STYLES, ids=IDS)
def test_emitted_rtl_matches_the_simulator(tmp_path, style):
    m, tb = _trace(style)
    run = _verilate(tmp_path, m.to_verilog(), tb.to_testbench_str(dump_vcd=False))
    assert run.returncode == 0, (run.stdout + run.stderr)[-2000:]


@needs_verilator
def test_the_replay_catches_a_sync_design_emitted_as_async(tmp_path):
    """The check above can fail: an asynchronous sensitivity list on a synchronous design shows init at the
    mid-run assertion, where the simulator still holds the count."""
    m, tb = _trace(Reset.sync())
    rtl = m.to_verilog().replace("always @(posedge clk) begin", "always @(posedge clk or posedge rst) begin")
    run = _verilate(tmp_path, rtl, tb.to_testbench_str(dump_vcd=False))
    assert run.returncode != 0 and "Expected q=8" in run.stdout + run.stderr
