# Design DB

> Registration, gated insertion, the selection decorator, simulation/CEC
> verification tiers, and the CLI are implemented. Candidate generation and campaign enrichment
> live in RTLScout; see the RTLScout README for those flows.

`spire.design_db` is a content-addressed library of correct implementations for reusable
subcircuits. Each subcircuit is a **slot**. A slot stores its golden implementation, its port
specification, its verification oracle, and any number of admitted candidate implementations.

The core idea is simple:

1. A producer inserts a candidate into a slot.
2. The DB verifies the candidate against the slot's golden.
3. Only passing candidates are admitted and stamped with metrics.
4. A consumer later selects the best admitted candidate for a chosen objective.

Generation and selection are deliberately separate. Filling a slot once makes every later build
able to reuse the stored implementations without rerunning the search that found them.

## Core Concepts

### Slot identity

A slot is identified by its **`spec_key`**:

```
sha256(structural golden AAG + port spec [+ slot parameters])
```

Slot parameters are for contract slots that share a starting point and differ in the contract (`slot_params` in
the benchmark folder's metadata, see `README_lean_gate.md`, "Contract slots"); a slot without them has the key of
the first two alone. The key is 64 hex characters and is also the slot directory name. Python APIs use the key directly:

```python
pick_design(spec_key, ...)
insert_design(spec_key, ...)
```

Slots can also have human names in the DB manifest, such as `adder8`. A name is an alias for one
`spec_key`, not a second identity. Within one DB, the binding is permanent:

- registering the same structure under the same name is idempotent;
- registering different logic under an existing name raises;
- several names may alias the same slot;
- `spec_key`s remain universal across DBs.

The CLI accepts a manifest name, a full key, or a unique key prefix of at least 8 characters.

### Designs

An admitted implementation is stored under:

```
designs/<source>:<hash10>/
```

That full string is the **`design_id`**. The `source` part is the tag supplied at insert time and
may itself contain colons, so parse IDs from the right if needed:

```
agent:rtl-subcircuit-depth:15d010c21e
```

means source `agent:rtl-subcircuit-depth`, structural hash prefix `15d010c21e`.

Use exact `design_id`s for reproducibility pins. Take them from `spire db show <slot>`.

### Verification

Every slot has one acceptance oracle. Every `insert` and `verify` call uses that oracle, so all
designs in a slot are judged by the same yardstick.

Combinational slots get Tier-0 CEC by default at registration. Sequential slots register
successfully but stay unverified until a simulation tier is frozen.

The slot's record, `verification.json`, names the oracle with two fields:

| Field | Values | Meaning |
|---|---|---|
| `method` | `cec`, `lean-sat`, `lean`, `sim` | how a design is checked: yosys/abc CEC, a whole-design `bv_decide` the gate writes, a Lean proof the author writes, simulation |
| `spec` | `golden`, `contract` | against what: equivalence to the slot's golden, or the task of the benchmark folder the slot was frozen from (`set-verification --from`) |

`cec` and `lean-sat` are equivalence checks and go with `golden` only; `lean` and `sim` go with either. With
`contract`, `lean` proves the folder's `Spec.lean` statement and `sim` runs the folder's own testbench and checks
(`README_lean_gate.md`, "Contract slots"). Read the record with `spire.design_db.read_verification`.

Deprecated: records written before the two fields existed (schema 1) have no `spec`; there `method: testbench`
meant `sim` with `contract`, and `method: lean` with a `statement` meant `lean` with `contract`. Such records are
still read (`verify.current_record` maps them, the file stays as it is), so the DBs of earlier runs remain
usable. Nothing writes this form any more.

**Cost settings.** Independent of method and spec, a slot's record can say what ranks its designs and how they
are measured. One function validates these entries for every freeze (`verify_sim.cost_settings`), and the gate,
`spire db cost` and the selection read them from the record:

| Entry | Meaning |
|---|---|
| `objective` | the slot's cost. Spec `golden`: `area`, `delay`, `adp` or `edap`. Spec `contract`: one of the cycle objectives (`arp`, `warp`, `acp`, `wacp`, `swacp`), since only a contract's testbench reports cycles |
| `objective_constants` | with `swacp` only: the constants of the system the design is a part of |
| `delay_limit` | a design whose delay is above it is rejected |
| `keep_registers` | the metrics count every register of a design as written, duplicated ones too |
| `rtlscout_metric` | area and delay, the limit's too, are measured by an RTLScout cost, e.g. `{"name": "area", "technology": "asap7", "target_delay": 500}`; the gate stamps that measurement into every design's metrics as a system of its own |

A contract slot has them from its benchmark folder's `metadata.json` (`README_lean_gate.md`, "Contract slots"). A
slot judged against its golden takes the same entries as one JSON file:

```bash
spire db set-verification --slot mmac --cec --settings settings.json     # also --lean-sat, --lean, --auto, --stimulus
```

The golden is held to them at the freeze like every later design (measured with the `rtlscout_metric`, within the
`delay_limit`), so set them at the first freeze: a slot that already holds designs refuses them, because those
designs were admitted without the slot's measurement. A measurement with RTLScout needs RTLScout importable where
the freeze and the gate run.

### Lean tier (proof-gated admission)

Step-by-step flow with commands, generated files and checks: `README_lean_gate.md`.

A slot can be gated by a machine-checked Lean 4 proof instead of CEC or simulation. The slot's
canonical spec is generated at freeze and never changes:

```lean
def Spec.Correct (eval : Inputs → Outputs) : Prop := ∀ i, eval i = GoldenCircuit.eval i
```

`GoldenCircuit.eval` is the golden's IR translated to Lean (captured at registration into
`golden_lean.json`). A candidate is admitted when its submitted proof of
`implements : Spec.Correct D<hash>_Circuit.eval` checks, where `D<hash>_Circuit.lean` is generated from
the candidate's IR by the gate. **The package never writes a proof**; agents or humans do.

Nicer, proven-equivalent formulations are added as **spec layers**, append-only:

```bash
spire db set-verification --slot mmac --lean                       # freeze: no author, no proof; seeds the golden
spire db add-spec --slot mmac Mmac Mmac.lean MmacProof.lean --author agent:lean-spec-author
#   Mmac.lean: def Mmac.Correct e := ∀ i, (e i).y.toInt = c + Σ a·b  (integers)
#   MmacProof.lean: theorem Mmac.equiv : ∀ e, Mmac.Correct e ↔ Spec.Correct e
spire db verify --slot mmac cand.py --workspace ws                 # no proof yet: writes ws/ (frozen files, layers,
                                                                   #   admitted designs, D<hash>_Circuit.lean) and says which file to write
spire db verify --slot mmac cand.py --proof ws/D<hash>_Proof.lean
spire db insert --slot mmac cand.py --proof ws/D<hash>_Proof.lean --source agent:rtl-lean-proof
```

A proof may import any layer and any admitted design, so it can be short:

```lean
-- through a layer: prove the integer statement, convert
theorem implements : Spec.Correct Da_Circuit.eval := (Mmac.equiv _).mp (by intro i; and_intros <;> (simp [Da_Circuit.eval]; ac_rfl))
-- delta against an admitted design b that differs by one local rewrite
theorem step (i : Inputs) : Da_Circuit.eval i = Db_Circuit.eval i := by simp only [Da_Circuit.eval, Db_Circuit.eval, mulSS, BitVec.mul_comm]
theorem implements : Spec.Correct Da_Circuit.eval := fun i => (step i).trans (Db_Proof.implements i)
```

New Lean slots use [strict verification](README_lean_gate.md#submitted-proofs) by default.
Use `--proof-check basic` for trusted submissions. Contract folders set `lean.proof_check`.
Adding a layer preserves the frozen `Spec.Correct` statement.

Rejections: `ProofFailed` (does not build; Lean log attached), `ProofRejected` (builds but weakens the
statement, uses `sorry`, or a disallowed axiom), `SpecRejected` (a layer's `equiv` fails),
`VerificationFailed` (not spire-native, no proof, custom Verilog, untranslatable construct). Admitted
designs keep `lean/D<hash>_Circuit.lean`, `lean/D<hash>_Proof.lean`, `lean/axioms.json`, the build log,
and `depends_on` (the proof's imports) in provenance. `lake` must be installed; its absence is an error,
never a silent pass. Spire-native candidates only; translated: `+ - *` in any signedness mix, bitwise,
shifts, comparisons, mux, concat, slice, resize, and registers — a clocked design becomes a Mealy
`Machine` and the spec becomes trace equivalence, proven by a simulation relation (see
`README_lean_gate.md`). `bv_decide` is allowed anywhere in a proof, including on the whole design.

Sim and Lean tiers follow the same shape — freeze an oracle, seed, verify, insert — and differ by design in
three places: the Lean oracle needs no authored input at all; Lean candidates must be spire-native and carry
a `--proof`; and specs can be refined afterwards with `add-spec`. `metadocs/LEAN_GATE_TEST_REPORT.md` §3a has
the stage-by-stage table.

### Selection

Selection is a pure query over admitted designs and their stored metric blocks. It does not generate
new designs, update the manifest, or spend verification budget. If no eligible design exists,
selection returns `None`; the decorator falls back to the original logic.

## Quick Start: Use a Slot from Source

```python
from spire import Bool, Component, IORecord, Input, Output, UInt
from spire.design_db import from_design_db
from spire.expr import mux

@from_design_db(objective="area")
def mac_step(a, b, acc, en, thresh):
    p = mux(en, a * b, 0)
    t = acc + p
    s = mux(t[8], 255, t[0:8])
    return mux(s > thresh, s, 0)

class Top(Component):
    def __init__(self):
        self.io = IORecord(
            a=Input(UInt(4)),
            b=Input(UInt(4)),
            c=Input(UInt(8)),
            en=Input(Bool()),
            thresh=Input(UInt(8)),
            y=Output(UInt(8)),
        )
        self.elaborate()

    def elaborate(self):
        self.io.y <<= mac_step(
            self.io.a, self.io.b, self.io.c, self.io.en, self.io.thresh
        )
```

A decorated function is treated as one optimization unit. Candidates may restructure across the
function body as long as they remain equivalent to the slot golden.

`@from_design_db` is a reader:

1. The best admitted implementation is selected for `objective` and `metric`.
2. The selected implementation is spliced into the circuit.
3. On a miss, the original function body is used inline.

The decorator never generates designs unless you explicitly provide `fill=`.

Decorator arguments:

| Argument | Meaning |
|---|---|
| `objective=` | Objective to minimize: `area`, `delay`, `adp`, `edap`, `arp`, `warp`, `acp`, `wacp`, `swacp`, or a combinator. |
| `metric=` | Measurement system to use, such as `aig`, `transistors`, or `asap7`. |
| `pin=` | Exact `design_id` to splice. Missing pins raise. |
| `fill=` | Optional miss hook. Called once, then selection is retried. |
| `name=` | Manifest name. Defaults to the function qualname and is a permanent binding. |
| `db=` | Explicit DB root. |

The `fill` hook is called as:

```python
fill(spec_key, db_root=..., objective=..., metric=...)
```

It must populate the slot through the normal insert gate. If it succeeds, the decorator reselects
and can splice the new design in the same compile. RTLScout ships a ready-made hook,
`make_rtlscout_fill`.

### First compile with an empty DB

Decorating code is cheap when the DB is empty:

1. The traced call registers the slot.
2. If no DB exists, write paths create `./design_db` and print one note.
3. The slot receives `spec.json`, `golden.v`, default CEC verification for combinational slots,
   `starting_point.py` when source capture succeeds, and a manifest entry.
4. Selection misses, so the original function body is used inline.

The emitted circuit is structurally identical to the undecorated function. No CEC, yosys run, or
generation budget is spent on this miss path.

Two cases intentionally behave differently:

- `pin=` raises if the pinned design is absent;
- `fill=` runs the generation hook before falling back.

## Quick Start: Fill a Slot

Filling is independent of the decorator flow above — any registered slot can be filled. Here a
fresh 8-bit adder slot, registered directly:

```python
from spire import Component, IORecord, Input, Output, UInt
from spire.design_db import insert_design, register_slot

class Adder(Component):
    def __init__(self):
        self.io = IORecord(a=Input(UInt(8)), b=Input(UInt(8)), s=Output(UInt(9)))
        self.elaborate()

    def elaborate(self):
        self.io.s <<= self.io.a + self.io.b

key = register_slot(Adder(), name="adder8")

candidate = """
module cand_add(input [7:0] a, input [7:0] b, output [8:0] s);
  assign s = {1'b0, a} + {1'b0, b};
endmodule
"""

res = insert_design(key, candidate, source="handwritten")
print(res.design_id, res.metrics["transistors"]["metrics"], res.metrics["aig"]["metrics"])
```

An incorrect candidate raises `VerificationFailed` and leaves no admitted design behind. A
candidate with incompatible ports is rejected before admission. Re-inserting a structurally
identical design returns `deduped=True`.

Spire-native producers can pass a `Component` or `SpireIR` directly:

```python
insert_design(key, MyOtherAdder(), source="spire")
```

Python design files are also accepted when they define `build() -> Component/SpireIR`; the gate
elaborates them and stores both the canonical Verilog and the Python source provenance.

### Seed the baseline

`spire db set-verification` seeds the golden automatically after freezing (any tier; `--no-seed` to
skip). `seed_original(spec_key)` or `spire db seed --slot <slot>` does the same by hand: it inserts the
slot golden as a design with `source="original"`. This gives selection a floor: an argmin cannot pick something worse than the
original if the original is present and eligible.

Seeding is idempotent through structural dedup. It is not automatic during registration because
registration must stay cost-free; fillers are expected to seed before generating.

A contract slot frozen with `"starting_point_admitted": false` (`README_lean_gate.md`) is never seeded: its starting
point does not meet the contract, `set-verification` skips the seed, `seed` refuses, and the slot holds no design
until one is admitted through the gate.

## Component-level slots: `VerifiedComponent` and `build_context`

`@from_design_db` works on a function. `VerifiedComponent` is the same idea at the class level, with the roles made
explicit: the class carries its **spec** as `model()` — a second, cycle-accurate implementation of the same IO built
from coarse nodes — and its **implementation** as `elaborate()`. Passed through the DB, `model()` is the slot golden
and `elaborate()` the design that goes through the gate.

```python
from spire import IORecord, Input, Output, Simulator, UInt, VerifiedComponent, build_context

class Mul8(VerifiedComponent):
    slot_name = "mul8"                      # optional stable manifest name (permanent binding); default Mul8:<key10>

    def __init__(self, w=8):
        self.io = IORecord(a=Input(UInt(w)), b=Input(UInt(w)), p=Output(UInt(2 * w)))
        self.build()                        # instead of self.elaborate()

    def elaborate(self):                    # impl: emitted, exported, gated
        ...                                 # Booth / Dadda / whatever

    def model(self):                        # spec: same IO, cycle-accurate, never emitted from this instance
        self.io.p <<= self.io.a * self.io.b

    # def lean_proof(self): return "proofs/mul8.lean"       # Lean-gated slots only, see below
```

`build()` constructs **one** graph per instance. Which one, and whether the DB is involved, comes from a scoped policy
that is active while components are constructed — nested components inherit it, blocks nest, innermost wins:

```python
Mul8().to_verilog("mul")                                        # no context: elaborate(), DB untouched
with build_context(variant="model"):
    sim = Simulator(Mul8())                                     # model() only; the impl graph is never built
with build_context(verify=True, db="design_db"):
    rtl = Mul8()                                                # elaborate() gated against model(); raises on FAIL
    rtl.design_db.design_id                 # AdmitResult: spec_key, slot_name, design_id, deduped, method
with build_context(variant="model", verify=True):
    sim = Simulator(Mul8())                                     # same gate; the model you simulate is the proven spec
```

| context | graph built and lowered | design DB |
|---|---|---|
| none | `elaborate()` | untouched |
| `variant="model"` | `model()`; a class without one elaborates | untouched |
| `db=...` | as above | `register_slot(model)` — slot created on first use |
| `verify=True` | as above | register, `ensure_verification`, `insert_design(impl)`; FAIL raises, writes nothing |

`to_ir()`, the emitters and `Simulator` are unchanged: they lower and run whatever was built. A class that
defines `model()` must call `build()`; a plain `Component` (whose `build()` is `elaborate()`) is unaffected.
`VerifiedComponent` mixes into an existing component: `class Fast(Existing, VerifiedComponent)`.

**How the second graph is built.** By default, `clone()` reruns the constructor with the original arguments
to build the other variant. Override `clone()` to reuse configuration generated during construction.

**What the DB does, in `spire.design_db.build.admit()`.** `register_slot(model)` keys the slot by
the model's IR and ports. With `verify`, `ensure_verification` settles the oracle where the DB itself refuses to
choose: a combinational slot keeps the CEC default; `lean_proof()` defined on the class selects the Lean tier (fresh
slot or CEC default; a slot frozen with another method raises); `tier="sim"` freezes the auto simulation harness on a
sequential slot; otherwise a sequential slot raises `SlotUnverified` with the `set-verification` hint. Then
`insert_design(impl)` runs the slot's gate — a structurally known design is a dedup hit and the gate does not run
again. `lean_proof()` returning `None` (or a missing path) on a Lean slot writes the proof workspace (`workspace=`)
and raises, naming the `D<hash>_Proof.lean` to write; the second build with the proof is admitted.

**Several implementations, one slot.** Put `model()` and `slot_name` in a spec base class and subclass it once per
implementation; all of them hash to the same golden and are admitted into the same slot:

```python
class Mul4Spec(VerifiedComponent):
    slot_name = "mul4"
    def model(self): self.io.p <<= self.io.a * self.io.b
    ...

class ShiftAdd4(Mul4Spec):
    def elaborate(self): ...

class Dadda4(Mul4Spec):
    def elaborate(self): ...
```

`model()` must match `elaborate()` cycle for cycle — the slot's class (registers or not) is taken from the golden,
so a combinational model with a pipelined implementation fails the gate by design, as in the simulation tier.
Model-mode simulation speed is documented in `README_model_bench.md`.

## Selection and Metrics

```python
from spire.design_db import constrained, lexicographic, pareto_front, pick_design, weighted

pick_design(key, objective="area")
pick_design(key, objective="delay", metric="aig")
pick_design(key, objective=constrained(minimize="area", subject_to={"delay": 500}))
pick_design(key, objective=weighted({"area": 1.0, "delay": 0.1}))
pick_design(key, objective=lexicographic(("area", "delay")))
pick_design(key, pin="spire:1a2b3c4d5e")
pareto_front(key)
```

Built-in objective axes are `area`, `delay`, `adp`, `edap`, `arp`, `warp`, `acp`, `wacp` and `swacp`. `adp` is derived as
`area * delay` when a metric system maps `area` and `delay` but not `adp`. Other axes are available
only when the metric system defines them. `arp` and `warp` are for task-level (contract) slots:
`area * cycles * delay`, with the area and delay of the metric system and the cycles the gate recorded
for the design, not per system: `arp` the testbench's mean cycles per run (`testbench.cycles_mean`),
`warp` the worst-case cycles (`worst_cycles.value`, the design's proved `WORST_CYCLES` in a Lean slot,
the longest run observed in a simulation slot). `acp` and `wacp` are the two without the delay,
`area * cycles`, for a contract slot that limits the delay instead (its `delay_limit`: a design above
it is rejected at the gate). `swacp` is `wacp` for a slot whose design is one part of a fixed system
(a router next to a core): `(bound - slope * (cap - cycles)) * (area + area_of_the_rest)`, the system's
worst-case cycles times the system's area, with the constants of the slot's `objective_constants`
(stamped into every design's `metrics.json`; the area of the rest is given per metric system, and the
objective is not measurable under a system without one). A design without those cycles is not eligible for the
objective. `rank_designs(key, "arp", metric="asap7")` (CLI: `spire db show <slot> --objective arp
--metric asap7`) lists every design ranked by one objective, with its area, delay and cycles (for `swacp` also
`system_cycles` and `system_area`, the two factors), and the
designs it cannot be computed for (`unmeasured`, e.g. not yet scored on that system).

### Metric systems

Each design's `metrics.json` contains one block per measurement system. The insert gate stamps:

- `aig`: structural nodes, depth, and latch count;
- `transistors`: yosys heavy-pipeline transistor estimate, with delay borrowed from `aig`: the logic as yosys
  `stat -tech cmos` counts it, plus a fixed 16 transistors per register bit (`register_bits`: every flip-flop and
  latch; yosys itself prices only a plain flip-flop, at 16, and leaves out those with a reset or an enable).

Additional systems, such as `asap7`, can be added with `annotate`. A contract slot with an `rtlscout_metric`
setting has one more that the gate itself stamps on every design (see `README_lean_gate.md`, *Area and delay from a
technology*).

When `metric=None`, selection resolves deterministically in this order:

1. the alphabetically first non-built-in technology system, if any exists;
2. `transistors`;
3. `aig`.

Constraints are evaluated in the same system as the objective.

Example metric block:

```json
{
  "aig": {
    "metrics": {"aig_nodes": 105, "aig_depth": 12, "aig_latches": 8},
    "objectives": {"area": "aig_nodes", "delay": "aig_depth"}
  },
  "transistors": {
    "metrics": {"transistors_heavy": 330, "register_bits": 8},
    "objectives": {"area": "transistors_heavy", "delay": "aig.aig_depth"}
  }
}
```

The `objectives` map tells selection which metric field backs each axis. A value like
`aig.aig_depth` borrows from a sibling system instead of duplicating the number.

### Pins and selection logs

`pin=` always requires an exact `design_id`. It does not accept prefixes, because a prefix that is
unique today can become ambiguous as a slot grows. A missing pin raises instead of falling back to
metric selection.

Selection itself is not recorded in the DB. To audit what a compile actually spliced, set:

```bash
SPIREHDL_DB_SELECTION_LOG=selection.jsonl python design.py
```

Each splice appends one JSON line:

```json
{"spec_key": "...", "name": "adder8", "design_id": "...", "objective": "area", "metric": "aig"}
```

The log belongs to the compiled artifact. The library does not store "last selected" state.

### Temporary selection overrides

Use overrides for what-if compiles, A/B measurements, or reproducing one composition without
changing source:

```python
from spire.design_db import selection_overrides

with selection_overrides({"adder8": "verilog:e218599799"}):
    Top().to_verilog_file("design.v")
```

The same map can cross process boundaries — RTLScout's `measure_db_compositions.py` uses it to
measure every splice combination of a run:

```bash
SPIREHDL_DB_PINS='{"adder8": "verilog:e218599799"}' python design.py
```

Keys are exact `spec_key`s or manifest names. Values are exact `design_id`s. An explicit source
`pin=` wins over an override. Scopes nest (innermost wins) and overlay the environment. Overrides
are never written to the manifest.

### Inspecting a slot from Python

The Python API works on `spec_key`s. Starting from a manifest name is one lookup:

```python
from spire.design_db import DesignDB, pick_design

d = DesignDB.open()
spec_key = d.read_json(d.manifest_path)["slots"]["adder8"]["spec_key"]

for design_id, info in d.read_index(spec_key).items():
    print(design_id, info["source"], info["metrics"]["transistors"])
    sel = pick_design(spec_key, pin=design_id)
```

From the shell:

```bash
spire db show adder8 | jq -r '.designs | keys[]'
```

The per-slot index maps each `design_id` to its source, creation time, structural hash, metrics,
and rediscovery info. It is derived from the `designs/` directories on every read; `index.json`
is only a self-healing cache for inspection.

Timestamps are Unix epoch seconds (UTC by definition); `spire db ls` and `spire db show` render
them in local time. Sorting the index by `created` gives the slot's improvement timeline. A
design's `rediscoveries` count and `last_rediscovered` stamp are bumped whenever an insert dedups
against it, so rising rediscoveries without new admissions mean the search has converged.

## Adding Technology Metrics

The insert gate records only metrics Spire can compute itself, except in a contract slot whose `rtlscout_metric`
setting makes the gate call an RTLScout cost. Otherwise richer per-technology PPA comes from
external tools and is attached with `annotate`; RTLScout's `db-score` is exactly such a producer:

```bash
spire db annotate --slot adder8 --design agent:9f3c1a2b7d --tech asap7 area=118.3 delay=94.6
```

```python
from spire.design_db import annotate

annotate(key, "agent:9f3c1a2b7d", tech="asap7", values={"area": 118.3, "delay": 94.6})
```

`design_ref` may be an exact `design_id` or a unique prefix within the slot. That looseness is for
interactive commands only; reproducibility pins still require exact IDs.

This adds an `asap7` block to `metrics.json` without changing the gate-stamped `aig` or
`transistors` blocks:

```json
{
  "aig": {
    "metrics": {"aig_nodes": 105, "aig_depth": 12, "aig_latches": 8},
    "objectives": {"area": "aig_nodes", "delay": "aig_depth"}
  },
  "transistors": {
    "metrics": {"transistors_heavy": 330, "register_bits": 8},
    "objectives": {"area": "transistors_heavy", "delay": "aig.aig_depth"}
  },
  "asap7": {
    "metrics": {"area": 118.3, "delay": 94.6},
    "objectives": {"area": "area", "delay": "delay"}
  }
}
```

After that, `pick_design(key, objective="area", metric="asap7")` and
`@from_design_db(metric="asap7")` can rank designs using ASAP7 area.

Rules for annotation:

- reserved systems such as `aig` and `transistors` cannot be overwritten;
- re-annotating the same technology requires `--force`;
- `values` must be numeric;
- standard axes in `values` (`area`, `delay`, `adp`, `edap`) become selectable;
- other numeric keys are stored but not used for selection;
- `--raw <file>` stores an optional full tool-stats JSON blob under `.raw`;
- every design in a slot must use the same `objectives` map for a given technology.

Annotate all designs in a slot before selecting on a technology metric. A technology counts as
present once any design has it, and designs missing that system are ineligible in that metric
system. This includes the seeded `original:*` design if you use it as the baseline. Until coverage
is complete, keep `metric=` explicit — the default resolver prefers technology systems and would
otherwise select in a system that excludes the floor.

## Verification

Every insert runs the slot's configured verification. Passing designs are admitted; failing designs
leave no admitted implementation behind.

| Tier | Method | Applies to | Status |
|---:|---|---|---|
| 0 | CEC against `golden.v` using yosys and `yosys-abc cec` | combinational only | implemented |
| 1 | Auto simulation harness: corners plus seeded random stimulus (exhaustive for tiny input spaces), golden-simulated outputs, frozen `tb.sv` and `vectors.dat` | sequential, or combinational by choice | implemented |
| 2 | Authored Python stimulus generator: `generate(ports, n_vectors, seed)` | protocol-heavy sequential designs | implemented |
| 3 | Lean proof: candidate IR → Lean model, kernel-checked `implements : Spec.Correct D<hash>_Circuit.eval` (`.machine`, trace equivalence, for clocked designs); `Spec.Correct` = equivalence to the golden; proven-equivalent spec layers via `add-spec`; proofs may import admitted designs (delta proofs) | combinational and sequential, spire-native candidates | implemented (see *Lean tier* above) |

### CEC

Combinational slots receive CEC verification by default. CEC runs with a bounded budget
(`budget_s`, default 120 seconds). A timeout raises `CECTimeout` and leaves the slot unchanged.
Requesting CEC for a sequential slot raises `CECInapplicable`.

### Simulation tiers

Simulation tiers check cycle-accurate trace equivalence under frozen stimulus. Expected outputs are
always produced by simulating the golden with Verilator. A sequential candidate must match the
golden output trace cycle for cycle; a design with different latency is rejected.

Freezing a sim verification:

1. simulates the golden with the chosen stimulus;
2. stores the input and expected-output trace as `vectors.dat`;
3. stores the replay testbench as `tb.sv`;
4. marks both files read-only;
5. writes `verification.json`, recording tier, method, vector count, `author` and `frozen`
   (Tier-1 records `auto`; authored freezes record `--author`, or null when omitted).

After that, every candidate is checked against exactly that trace. The frozen `tb.sv` follows the
RTLScout testbench contract (`TB_SUMMARY total=N errors=M`, then `PASS`) and binds the DUT by name
via `-DDUT=<top>`. Re-freezing is refused because it would change the yardstick for designs
already admitted to the slot. A CEC slot may still be switched once to a sim tier; that sim
freeze is then final.

Use `--check` before freezing authored stimulus:

```bash
spire db set-verification --slot mypipe --stimulus stim.py --check
```

The dry run loads the generator and produces masked vectors against the slot interface, but it does
not simulate, write, or freeze anything. The API equivalent is `check_stimulus(...)`.

## DB Location

DB root resolution is zero-config:

1. explicit `db=` or `--db`;
2. `$SPIREHDL_DB_PATH`;
3. nearest existing `design_db/` directory upward from the current working directory;
4. auto-create `./design_db` for write paths only.

## On-Disk Layout

Schema `v1`:

```text
design_db/v1/<spec_key>/        # spec_key = sha256(structural AAG + port spec [+ slot parameters])
    spec.json                   # name, ports, class, clock, golden_sha, source_ref, registered_from
    golden.v                    # golden reference candidates are verified against
    starting_point.py           # captured decorated function source, when available
    verification.json           # configured/frozen verification; absent means inserts are refused
    tb.sv, vectors.dat          # sim tiers only; read-only after freeze
    golden_lean.json            # golden's Lean circuit model + shapes, when translatable (Lean tier input)
    lean/                       # Lean tier only, write-once: SpireSemantics, Structured, Interface, GoldenCircuit, Spec (.lean)
    lean/specs/                 # admitted spec layers, append-only: <Name>.lean, <Name>Proof.lean, <Name>.json
    lean/build/                 # the frozen files as compiled at freeze (Lake's outputs); a check starts from a copy
    designs/<source>:<hash>/    # one admitted implementation
        design.v                # canonical IR
        design.aag              # precomputed splice input
        design.py               # Python source when known
        source/<rel>.py         # vendored project-local imports for .py inserts
        metrics.json            # measurement blocks
        provenance.json         # source, created time, verification verdict, Python provenance
        lean/                   # Lean tier: D<hash>_Circuit.lean, D<hash>_Proof.lean, axioms.json, build.log
    index.json                  # derived cache; designs/ is the source of truth
design_db/v1/manifest.json      # name -> {spec_key, class}
```

Everything is plain JSON and Verilog, so a DB is inspectable, diffable, and committable. A committed
DB makes builds reproducible because selection is deterministic and nothing regenerates during a
read.

Spec keys hash the structural AAG and port spec, not Verilog text. Verilog wire names can depend on
build context; structural AAG avoids that instability.

For decorator-registered slots, source capture stores:

- `starting_point.py`, tagged by capture fidelity;
- `source_ref` in `spec.json`, including file, qualname, and line.

## Concurrency

Admission uses one atomic directory rename. The slot index is derived from the admitted
`designs/` directories, and each design carries its own `metrics.json` and `provenance.json`.
Concurrent inserts cannot lose a design.

Manifest writes are rare and serialized with an `fcntl` lock. Parallel fills of one DB are
supported. For efficiency, run one filler per slot at a time when possible.

## Python API

| Symbol | Purpose |
|---|---|
| `@from_design_db(objective=, metric=, pin=, fill=, name=, db=)` | Register, select, and splice. Misses use the original logic. |
| `register_slot(ir_or_component, db=None, *, name=None, params=None) -> spec_key` | Register a slot idempotently. `params`: slot parameters, part of the key. |
| `VerifiedComponent` — `model()`, `lean_proof()`, `slot_name`, `build()` | Class-level slot: `model()` is the golden, `elaborate()` the design; `build()` constructs one graph per instance. |
| `VerifiedComponent.clone()` | Builds a fresh instance under the active build context. Override to reuse resolved configuration. |
| `build_context(variant="impl"\|"model", *, db=, verify=, tier=, source=, budget_s=, workspace=)` / `BuildPolicy` | Scoped policy for `build()`; nested constructions inherit it. |
| `admit(model_ir, impl_ir, *, name=, name_prefix=, proof=NO_PROOF, tier=, verify=, source=, budget_s=, workspace=, provenance=, db=) -> AdmitResult` | Register the golden, settle the oracle, gate the design (what `build()` calls). |
| `ensure_verification(spec_key, *, lean=False, tier=None, db=None) -> method` | Freeze an oracle where the slot has none and the caller chose (`lean`, or `tier="sim"`); returns the method. |
| `insert_design(spec_key, design, *, source, db=None, budget_s=None, python_copy=None, provenance=None, proof=None)` | Verify, dedup, stamp metrics, record provenance, and admit atomically. `proof`: Lean tier. |
| `check_design(spec_key, design=None, *, design_id=None, db=None, budget_s=None, proof=None, workdir=None)` | Advisory verification of a candidate or admitted design. For Lean, `workdir` keeps the project and `design_id` selects the stored proof. |
| `cost_design(spec_key, design=None, *, design_id=None, db=None, objective=None, metric=None)` | Measure a candidate or admitted design under the slot's cost settings. |
| `seed_original(spec_key, *, db=None, budget_s=None, recheck_proof=False, sandbox=None)` | Admit the golden as `source="original"`. On fresh admission, `recheck_proof=True` rebuilds a Lean contract’s proof. |
| `annotate(spec_key, design_ref, *, tech, values, raw=None, force=False, db=None)` | Attach a technology metric block to a stored design. |
| `pick_design(spec_key, *, objective=, metric=, pin=, sources=, db=)` | Deterministic pure selection query. |
| `selection_overrides({slot: design_id, ...})` / `$SPIREHDL_DB_PINS` | Temporary what-if pins. |
| `$SPIREHDL_DB_SELECTION_LOG` | Compile-scoped JSONL log of decorator splices. |
| `pareto_front(spec_key, objectives=("area", "delay"), *, metric=None, db=None)` | Non-dominated set. |
| `rank_designs(spec_key, objective, *, metric=None, db=None)` | Every design ranked by one objective (lowest first) with area, delay and, for a cycle objective, cycles (for `swacp` also the system's cycles and area); plus the `unmeasured` ones. |
| `constrained / weighted / lexicographic` | Objective combinators. |
| `resolve_db_root(db=None, *, create=True)` / `DesignDB` | DB-root resolution and low-level store access. |
| `cec_check(design_v, golden_v, workdir, *, budget_s=...)` | Standalone Tier-0 CEC. |
| `freeze_sim_verification(spec_key, *, stimulus_file=None, n_vectors=, seed=, sim_budget_s=, stimulus_author=None, settings=None, db=None)` | Freeze Tier-1 or Tier-2 simulation verification. |
| `check_stimulus(spec_key, *, stimulus_file, n_vectors=, seed=, db=)` | Dry-run an authored stimulus generator against the slot interface; writes nothing (`set-verification --check`). |
| `run_frozen_tb(spec_key, candidate_v, workdir, *, db=None, budget_s=None)` | Run the frozen simulation oracle. |
| `freeze_lean_verification(spec_key, *, author=None, lake_budget_s=600, dry_run=False, keep_dir=None, auto=False, settings=None, db=None)` | Freeze the Lean oracle: Spec = golden equivalence (`set-verification --lean`; `auto`: `--lean-sat`). `settings`: the slot's cost settings. |
| `freeze_cec_verification(spec_key, *, budget_s=120, settings=None, db=None)` | Set Tier-0 CEC with its budget (`set-verification --cec`). `settings`: the slot's cost settings. |
| `read_verification(d, spec_key, default=None)` | A slot's record in the current form (`method`, `spec`); the one way to read `verification.json`. |
| `freeze_sim_contract(folder, *, author=None, sim_budget_s=600, dry_run=False, db=None)` | Register and freeze a contract slot judged by the folder's own testbench and python checks, the simulation arm (`set-verification --testbench --from`; `README_lean_gate.md`, "Contract slots"). |
| `freeze_lean_contract(folder, *, author=None, lake_budget_s=600, dry_run=False, keep_dir=None, db=None)` | Register and freeze a contract slot from a benchmark folder: its `Spec.lean`, its starting point as the golden, its `GoldenCircuitProof.lean` checked at freeze and on `verify --golden` (`set-verification --lean --from`; `README_lean_gate.md`, "Contract slots"). |
| `add_spec(spec_key, name, spec_lean, proof_lean, *, author=None, lake_budget_s=600, dry_run=False, keep_dir=None, db=None)` | Admit a spec layer with its `equiv` proof (`add-spec`). |
| `run_lean_gate(spec_key, ir, proof, workdir, *, hash10, budget_s, db=None)` | Check a translated candidate or the frozen golden against the slot’s specification. |
| `detect_class(module)` | Return `"combinational"` or `"sequential"`. |
| Exceptions | `VerificationFailed`, `CECTimeout`, `SimTimeout`, `CECInapplicable`, `SlotUnverified`, `VerificationError`, `DesignDBError`; Lean tier: `ProofFailed`, `ProofRejected` (both `VerificationFailed`), `SpecRejected` (`VerificationError`). |

`import spire.design_db` is dependency-light. Heavy modules such as pyosys and aigverse are imported
only when insertion, verification, or splicing needs them.

## CLI

The console entry point is `spire`; the module form drops the `db` prefix
(`spire db ls` ≡ `python -m spire.design_db ls`).

```bash
spire db init
spire db ls
spire db ls --json
spire db show adder8 --pareto
spire db show accel --objective arp --metric asap7

spire db verify cand.py --slot adder8
spire db verify cand.v --slot adder8
spire db verify --slot adder8 --design 9f3c1a2b7d
spire db verify --slot adder8 --golden

spire db cost cand.py --slot accel            # what the design would cost: no gate run, no proof, no write

spire db cost --slot adder8 --design 9f3c1a2b7d
spire db cost --slot adder8 --golden

spire db insert cand.py --slot adder8 --source agent:rtl-subcircuit
spire db insert cand.v --slot adder8 --source handwritten --budget 300
spire db seed --slot adder8

spire db annotate --slot adder8 --design 9f3c1a2b7d --tech asap7 area=118.3 delay=94.6

spire db set-verification --slot mypipe --auto --vectors 256 --seed 0 --budget 300
spire db set-verification --slot mypipe --stimulus stim.py --check
spire db set-verification --slot mypipe --stimulus stim.py
spire db set-verification --slot mypipe --stimulus stim.py --author agent:rtl-dv-prep
spire db set-verification --slot adder8 --cec --budget 300
```

Both `verify` and `cost` accept a file, `--design ID` or `--golden`. The ID can be a full
design ID from `show` or its ten-character hash. Both commands rebuild the selected design
and check its key, including any declared contract bounds. For Python designs this executes
the stored `design.py` with its helper modules, so the database must be trusted. Verilog
entries use `design.v`. A seeded original uses the frozen golden, just like `--golden`.

On Lean slots, `verify --design` loads the stored proof automatically. `cost` measures the
design without running a proof check. Neither command re-admits the design.

| Command | Scope | Writes? | Purpose |
|---|---:|---:|---|
| `set-verification` | slot | yes | Choose the oracle used by later checks and seed the golden (`--no-seed` to skip). Sim tiers freeze a trace; `--lean` freezes golden equivalence as the spec; `--lean --from FOLDER` registers and freezes a contract slot from a benchmark folder, `--testbench --from FOLDER` its simulation-arm twin. `--check` dry-runs either. |
| `add-spec NAME SPEC PROOF` | slot | yes | Lean tier: admit a proven-equivalent spec layer (append-only). |
| `verify <design>` | candidate | no | Run the slot oracle and report `PASS` or `FAIL` (a `FAIL` also prints its full reason, e.g. the Lean errors, on stderr, as `insert` does). Lean tier: `--proof FILE`; `--workspace DIR` keeps the Lean project (without `--proof`: writes the workspace and names the proof file to write). |
| `insert <design>` | candidate | yes, on pass | Run the same check, then admit the candidate. |

`insert` and `verify` accept `.py`, `.v`, and `.sv` inputs (Lean-gated slots: `.py` only, and `insert`
needs `--proof`). A `.py` design file must define
`build() -> Component/SpireIR`; the gate elaborates it and stores the generated Verilog as
`design.v`, which is the DB's canonical intermediate representation. Project-local Python imports
are vendored under the design's `source/` directory and listed in provenance. External Verilog
inserts remain supported; they simply carry no Python source.

`ls`, `show`, and `verify` never create a DB; the only write among them is `show` refreshing the
self-healing `index.json` cache. `annotate` writes `metrics.json`, but it
opens an existing DB only and does not auto-create one. Write paths such as registration, `init`,
`insert`, `seed`, and `set-verification` may create a DB. Verification failures from `insert` exit
with code 2 and print `REJECTED (...)`.

### CLI ↔ Python equivalents

Most operations exist on both sides; the gaps are deliberate:

| CLI | Python | Remarks |
|---|---|---|
| `spire db init` | `resolve_db_root(create=True)` | |
| `spire db ls` | — | Compose from `DesignDB` primitives (manifest + `read_index`); see *Inspecting a slot from Python*. |
| `spire db show` | — | Same primitives; `--pareto` corresponds to `pareto_front()`, `--objective` to `rank_designs()`; `--metric` picks the measurement system for both. |
| `spire db insert` | `insert_design()` | |
| `spire db seed` | `seed_original()` | |
| `spire db verify` | `check_design()` | |
| `spire db cost` | `cost_design()` | The area and delay the gate would stamp, a contract slot's cycles from its testbench, the slot's objective (or `--objective`), the best admitted design and `ratio_to_best`. Not a correctness check; in a Lean slot ranked by `warp`, `wacp` or `swacp` the cycles are the declared `WORST_CYCLES`. For `swacp` also `system_cycles`, `system_area` and the slot's `objective_constants`. A design above the slot's `delay_limit` has no cost. |
| `spire db annotate` | `annotate()` | |
| `spire db set-verification --auto / --stimulus` | `freeze_sim_verification()` | |
| `spire db set-verification --check` | `check_stimulus()` / `freeze_lean_verification(dry_run=True)` | |
| `spire db set-verification --lean` | `freeze_lean_verification()` | `--workspace DIR` ↔ `keep_dir=` |
| `spire db set-verification --cec` | `freeze_cec_verification()` | |
| `spire db set-verification … --settings FILE` | `settings=` of the three freezes above and `freeze_sim_verification()` | The slot's cost settings, a JSON object; not with `--from`. |
| `spire db set-verification --lean --from FOLDER` | `freeze_lean_contract()` | Also registers the slot, from the folder's `context/starting_point.py`. |
| `spire db set-verification --testbench --from FOLDER` | `freeze_sim_contract()` | Same, judged by the folder's testbench. |
| `spire db add-spec` | `add_spec()` | |
| `spire db verify --proof / --workspace` | `check_design(proof=, workdir=)` | |
| `spire db insert --proof` | `insert_design(proof=)` | |
| `spire db set-verification --cec` | — | CLI-only; combinational slots already get CEC by default at registration. |
| — | `register_slot()` / `@from_design_db` | Registration needs a live `Component`/`SpireIR`, so it is Python-only (exception: `set-verification --lean --from` registers a benchmark folder's starting point). |
| — | `pick_design()` + combinators | Selection is Python-only; from the shell, parse `show` JSON. |
| — | `selection_overrides()` | `$SPIREHDL_DB_PINS` is its shell / cross-process form. |

## Tool Requirements

A plain pip install is enough for insertion and CEC. The gate runs yosys as the pyosys wheel in a child
interpreter, so candidate failures stay isolated from the caller process. CEC always uses ABC's `cec`
(ports matched by name) from the `yosys-abc` the pyosys wheel bundles. System binaries on `PATH` are not
used, so every launch option (pip, dev container, CI) runs the same tool builds; the choice lives in
`spire/_eda_tools.py`.

Verilator is required only for simulation tiers. Sim-tier unit tests skip when Verilator is absent.
