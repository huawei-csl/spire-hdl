"""Single-frame OptiLean mesh. The three memory edges terminate at the top-level pins."""
from pathlib import Path

from spire import ArrayType, Component, IORecord, Input, Output, Register, UInt
from spire.backends.lean import LeanExportOptions, interface_to_lean, ir_ports
from spire.backends.lean.project import SEMANTICS_FILE
from spire.composite.array import Array
from spire.expr import Const, mux
from spire.structured import GenerateFor

from leaves import Core, Router, PROOF

N = 4
STAGE = dict(rda_req=1, rda_addr=4, rdw_req=1, rdw_addr=4, rda_valid=1, rda_data=16,
             rdw_valid=1, rdw_data=16, full=1, wr_addr=4, wr_data=44)
REQ = dict(valid=1, hop=2, addr=4)
RSP = dict(valid=1, hop=2, data=16)
LINKS = dict(xq=REQ, xr=RSP, wq=REQ, wr=RSP, yw=dict(**REQ, data=44))


def links(channel, field, width):
    """Index 0 or 4 at the unconnected end is constant zero. Read responses start at the memory port."""
    w = UInt(width)
    pad = Const(0, w)

    def link(r, c):
        if (channel == "xq" and c == N) or (channel == "wq" and r == N) or (channel == "yw" and c == 0):
            return pad
        # Index writes by sending router, responses by receiving router, as in RouterGrid.Grid.
        col = c - 1 if channel == "yw" else c
        return Register(w, name=f"{channel}_{field}_{r}_{col}")

    rows = N + int(channel.startswith("w"))
    cols = N + int(not channel.startswith("w"))
    return Array([Array([link(r, c) for c in range(cols)]) for r in range(rows)])


class Mesh(Component):
    def __init__(self):
        ports = {f"{p}_data": Input(ArrayType(UInt(16), N)) for p in ("xr", "wr")}
        for ch in ("xq", "wq", "yw"):
            for field, width in LINKS[ch].items():
                ports[f"{ch}_{field}"] = Output(ArrayType(UInt(width), N))
        self.io = IORecord(**ports, done=Output(ArrayType(UInt(1), N, N)))
        self.elaborate()

    def elaborate(self):
        core, router = Core.define(), Router.define()
        stage = {k: Register(ArrayType(UInt(w), N, N), name="st_" + k) for k, w in STAGE.items()}
        nets = {(ch, f): links(ch, f, w) for ch, fields in LINKS.items() for f, w in fields.items()}

        with GenerateFor(N, N) as (r, c):
            a, b = core().io, router().io
            self.io.done[r, c] <<= a.done
            for f in ("rda_req", "rda_addr", "rdw_req", "rdw_addr"):
                stage[f][r, c] <<= getattr(a, f)
                getattr(b, "c_" + f).assign(stage[f][r, c])
            for f in ("rda_valid", "rda_data", "rdw_valid", "rdw_data"):
                stage[f][r, c] <<= getattr(b, "c_" + f)
                getattr(a, f).assign(stage[f][r, c])

            full = stage["full"][r, c]
            a.wr_ready <<= mux(full, 0, 1)
            b.c_wr_valid <<= full
            stage["full"][r, c] <<= mux(full, mux(b.c_wr_ready, 0, 1), a.wr_valid)
            for f in ("wr_addr", "wr_data"):
                held = stage[f][r, c]
                getattr(b, "c_" + f).assign(held)
                stage[f][r, c] <<= mux(full, held, mux(a.wr_valid, getattr(a, f), held))

            # One register per directed link. The unused last response at each far edge is pruned.
            for (ch, field), net in nets.items():
                here = r, c
                ahead = (r + 1, c) if ch.startswith("w") else (r, c + 1)
                src, dst = (ahead, here) if ch in ("xq", "wq") else (here, ahead)
                getattr(b, f"{ch}_i_{field}").assign(net[src])
                net[dst] <<= getattr(b, f"{ch}_o_{field}")

        for k in range(N):
            for ch, edge in (("xq", (k, 0)), ("wq", (0, k)), ("yw", (k, N))):
                for f in LINKS[ch]:
                    getattr(self.io, f"{ch}_{f}")[k] <<= nets[ch, f][edge]
            for p, edge in (("x", (k, 0)), ("w", (0, k))):
                for f in ("valid", "hop"):
                    nets[p + "r", f][edge] <<= nets[p + "q", f][edge]
                nets[p + "r", "data"][edge] <<= getattr(self.io, p+"r_data")[k]


def export():
    out = Path("build")
    out.mkdir(exist_ok=True)
    ir = Mesh().to_ir()
    assert len(ir._instances) == 32 and len(list(ir.definitions())) == 3
    assert (PROOF / "slot/SpireSemantics.lean").read_bytes() == SEMANTICS_FILE.read_bytes()
    (out / "Mesh.v").write_text(ir.to_verilog())
    (out / "MeshIO.lean").write_text(interface_to_lean(ir_ports(ir), module="MeshIO"))
    source = ir.to_lean(options=LeanExportOptions(namespace="RTL", interface_module="MeshIO"))
    assert source.count("Fin 4 → Fin 4 → Child0.State") == 1
    (out / "MeshRTL.lean").write_text(source)
    # Generating automatic extensionality tactics for a 434-field record is expensive.
    # Omit just that attribute in the proof build. All machine definitions are verbatim.
    (out / "Kernel.lean").write_text(source.replace("@[ext] structure", "structure"))


if __name__ == "__main__":
    export()
