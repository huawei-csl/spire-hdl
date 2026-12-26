"""Generate repetitive named projections only. Lean checks the register map against the emitted machine."""
from pathlib import Path
from mesh import LINKS, STAGE


def record(fields):
    return "  { " + ",\n    ".join(f"{k} := {v}" for k, v in fields.items()) + " }\n"


def generate():
    text = """import Claim
import ArrayInstance

open RouterArray
namespace MeshProof

abbrev R := GoldenCircuit.machine
abbrev C := D63b6b55d79_Circuit.machine
abbrev Model := World GoldenCircuit.State D63b6b55d79_Circuit.State

def router (s : GoldenCircuit.State) : RTL.Child0.State :=
  ⟨s.ph, s.x_n, s.x_f0, s.x_f1, s.w_n, s.w_f0, s.w_f1⟩

def core (s : D63b6b55d79_Circuit.State) : RTL.Child1.State :=
  ⟨s.state, s.row, s.got_a, s.got_w, s.wrote, s.tl, s.mc, s.ti, s.tj, s.pi, s.acc, s.pr,
   s.a_buf0, s.a_buf1, s.a_buf2, s.a_buf3, s.b_buf0, s.b_buf1, s.b_buf2, s.b_buf3⟩

def encode (w : Model) : RTL.State :=
"""
    regs = dict(child0="fun r c => router (w.g.s r c)", child1="fun r c => core (w.cs r c)")
    outputs = {}
    for r in range(4):
        for c in range(4):
            for name in STAGE:
                regs[f"st_{name}_{r}_{c}"] = f"(w.st {r} {c}).{name}"
            for ch, fields in LINKS.items():
                for field in fields:
                    key = f"{ch}_{field}_{r}_{c}"
                    v = field if field in ("valid", "hop") else "pay"
                    if ch == "yw" and v == "pay":
                        v += ".1" if field == "addr" else ".2"
                    regs[key] = f"(w.g.{ch} {r} {c}).{v}"
                    if (ch == "xq" and c == 0) or (ch == "yw" and c == 3) or (ch == "wq" and r == 0):
                        outputs[f"{ch}_{field}_{c if ch == 'wq' else r}"] = regs[key]
            outputs[f"done_{r}_{c}"] = f"(coreOut C w {r} {c}).done"
    text += record(regs) + "\ndef expected (w : Model) : MeshIO.Outputs :=\n" + record(outputs)
    Path("build/Layout.lean").write_text(text + "\n\nend MeshProof\n")


if __name__ == "__main__":
    generate()
