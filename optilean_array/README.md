# OptiLean matmul from one Spire array

[`Mesh`](mesh.py) builds a 4×4 array with `GenerateFor`. Each tile has a core, a router, registered
read paths and a one-entry write buffer. All inter-router links are registered. A single call to
`Mesh().to_ir()` supplies both the Verilog and the Lean machine used for the proof.

## What Lean proves

[`fullArray`](Correct.lean) proves [`MeshProof.Claim`](Claim.lean) for one fault-free frame from reset,
for every choice of input matrices. Each of the 16 tiles computes its own 8×8 matrix product with
signed 4-bit operands. Each of its 16 output words packs four signed 11-bit results, lowest column first.

| Time from reset release | Guarantee |
| --- | --- |
| First `done` at cycle `t ≤ 888` | The tile keeps `done` high from this cycle onward. |
| Cycle `t + 28` and later | Every Y word for that tile holds its correct value. |
| Cycle 916 and later | All 256 words across the array are correct simultaneously. |

Cycle 0 is the initial state before the first active edge. A write observed in cycle `u` is included
in memory at cycle `u + 1`. A consumer of Y must allow time for buffered and in-flight writes after `done`.

## Memory boundary

The memories are external. [Claim.lean](Claim.lean) uses the published OptiLean `xmem`, `wmem` and
`ymem` functions. X reads leave the west edge by row and W reads leave the north edge by column.
The hop field selects the other tile coordinate. Memory returns the selected word combinationally.
The mesh registers the response data, valid bit and hop count. Lean checks that the observable outputs
are independent of same-cycle memory inputs, so the feedback is well defined.

Valid Y writes leave the east edge of row `r` and go to tile `(r, 3 - hop)`. The proof derives each
tile's write history from these output pins. The bounds assume this memory timing and a single run
without further resets. They do not cover additional memory stalls, faults or multiple frames.

## How the proof connects to the hardware

1. [leaves.py](leaves.py) loads the published core and router from the
   [pinned OptiLean revision](https://github.com/huawei-csl/optilean/tree/0b06afae38ece1838c779047f70e3143ae8686c2).
   [mesh.py](mesh.py) emits `build/Mesh.v`, `build/MeshIO.lean` and `build/MeshRTL.lean`.
   The proof compiles `build/Kernel.lean`, which omits the costly automatic `@[ext]` lemmas on
   structures. All machine definitions are unchanged.
2. [layout.py](layout.py) maps the published model's state to the 432 parent registers and two
   arrays of child states. [Bridge.lean](Bridge.lean) proves reset, output and one-step agreement.
   This checks the actual wiring, including the write-buffer control and two-bit hop decrement.
3. [Correct.lean](Correct.lean) lifts this relation to every cycle and applies OptiLean's
   `ArrayInstance.golden_array`. It proves that a finished core accepts no further writes and
   uses that fact to show that the delivered results stay correct indefinitely.
4. [check.py](check.py) builds the statement separately from the proof, checks the exported theorem,
   rechecks the certificates and runs kernel replay. The formal guarantee targets the emitted Lean
   machine. The Verilog comparison is a simulation check.

## Reproduce

Run from this folder with the parent Spire checkout's Python dependencies, Git, and Lean 4.36.0
including `leanexport` and `leanchecker`. If you use a separate elan installation, set `ELAN_HOME`
and put its `bin` directory first on `PATH`. The first run fetches the pinned checkout into `upstream/`.
The checker runs locally with `sandbox=False`. Use trusted sources.

```bash
./run.sh --rtl
```

Omit `--rtl` to skip Icarus Verilog (`iverilog` and `vvp`). Use `--seed N` to change the simulation
inputs. The proof is independent of the seed. The full checker log is in `build/check/report.txt`.

After the first build, inspect the theorem signatures and test a deliberate wiring error with

```bash
lake env lean Audit.lean
PYTHONPATH=../src:.. python negative.py
```

The negative test swaps two X responses in a separate IR and requires Lean to reject exactly the
parent-register equality in `advance_encode`. It leaves the original generated machine intact.

## Verified run

The checker accepted `fullArray`, rechecked 254 certificates, reported three standard axioms and
passed kernel replay. With seed 2026 the last tile asserted `done` at cycle 554 and the last Y write
reached memory at cycle 561. The independent Python multiplication matched all 256 words. Icarus
matched all 56 output ports on every cycle from 0 through 916. The swapped-response test also passed.
