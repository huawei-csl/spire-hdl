"""The gate never depends on PATH (here: yosys / yosys-abc / abc hidden, like a plain-pip CI): AAG
conversion and BLIF synthesis run through pyosys in a child interpreter, Tier-0 CEC through the
``yosys-abc`` bundled in the pyosys wheel — the same tools as every other launch option. A bad candidate must be a
clean rejection — never a dead host process (pyosys ``log_error`` exits, which is why the child
interpreter exists)."""
import shutil

import pytest

pytest.importorskip("pyosys", reason="the no-binary path needs the pyosys wheel")

from spire import UInt
from spire.component import Netlist
from spire.design_db import (VerificationFailed, insert_design, register_slot, seed_original,
                             pick_design)
from spire.design_db.store import DB_ENV


@pytest.fixture
def db(tmp_path, monkeypatch):
    root = tmp_path / "design_db"
    monkeypatch.setenv(DB_ENV, str(root))
    return root


@pytest.fixture
def no_binaries(monkeypatch):
    """Hide the yosys / yosys-abc binaries on PATH (shutil.which is process-global)."""
    real = shutil.which

    def fake(name, *a, **kw):
        return None if name in ("yosys", "yosys-abc", "abc") else real(name, *a, **kw)

    monkeypatch.setattr(shutil, "which", fake)


def _adder_slot():
    m = Netlist("adder", with_clock=False, with_reset=False)
    a = m.input(UInt(8), "a")
    b = m.input(UInt(8), "b")
    y = m.output(UInt(8), "y")
    y <<= a + b
    return register_slot(m)


# Equivalent carry-save form — with the ports deliberately declared in a DIFFERENT order than
# the golden: CEC must pair ports by NAME (abc's cec on named BLIFs), not index.
CARRY_SAVE_SWAPPED_PORTS = """\
module cand(input [7:0] b, input [7:0] a, output [7:0] y);
  wire [8:0] cs = {1'b0, a ^ b} + {(a & b), 1'b0};
  assign y = cs[7:0];
endmodule
"""

WRONG = """\
module cand(input [7:0] a, input [7:0] b, output [7:0] y);
  assign y = a - b;
endmodule
"""


def test_gate_without_binaries(db, no_binaries):
    key = _adder_slot()
    seeded = seed_original(key)                    # golden: pyosys-child AAG + bundled-abc CEC vs itself
    assert seeded.design_id.startswith("original:")
    res = insert_design(key, CARRY_SAVE_SWAPPED_PORTS, source="verilog")
    assert not res.deduped                         # structurally new, name-matched ports, admitted
    with pytest.raises(VerificationFailed):        # clean rejection — the host process survives
        insert_design(key, WRONG, source="verilog")
    again = insert_design(key, CARRY_SAVE_SWAPPED_PORTS, source="verilog")
    assert again.deduped
    assert pick_design(key, objective="area") is not None


def test_bundled_yosys_abc_is_found_without_path(no_binaries, monkeypatch):
    """CEC and abc_optimize share one lookup (spire._eda_tools), and it returns the pyosys wheel's yosys-abc;
    out-of-process yosys is the pyosys child, never a PATH binary."""
    import sys
    from pathlib import Path
    import pyosys
    from spire._eda_tools import find_yosys_abc, yosys_argv
    from spire.optimize.optimize import _find_abc_binary
    monkeypatch.delenv("SPIRE_ABC", raising=False)
    bundled = Path(pyosys.__file__).parent / "yosys-abc"
    assert bundled.is_file(), "the pinned pyosys wheel must bundle yosys-abc"
    assert find_yosys_abc() == str(bundled)
    assert _find_abc_binary() == str(bundled)
    assert yosys_argv(["help"])[0] == sys.executable
