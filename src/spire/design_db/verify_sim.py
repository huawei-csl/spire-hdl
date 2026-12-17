"""Tier-1/2 sim verification: stimulus → golden-simulated vectors → a frozen tb — and the gate check.

**Semantics: cycle-accurate trace equivalence under the frozen stimulus.** Expected outputs are
always produced by simulating the golden (Verilator); a candidate must reproduce the golden's
output trace exactly (for sequential slots cycle for cycle — a re-pipelined design with different
latency is rejected, by design for v1). Combinational slots may freeze a sim verification too —
the explicit caller choice after a CEC timeout.

Stimulus is **auto** (per-input corners + seeded random; exhaustive for tiny combinational input
spaces) or a **human-authored generator** (the non-agentic Tier-2 path): a Python file defining
``generate(ports, n_vectors, seed) -> iterable of {input_name: int}``.

The frozen artifacts (``tb.sv`` + ``vectors.dat``) follow the rtlscout testbench contract
(``module tb`` … ``TB_SUMMARY total=N errors=M`` … ``PASS``), so external fillers can reuse them
directly. The DUT module name is bound at compile time via the ``DUT`` macro (``-DDUT=<top>``).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
import runpy
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from spire.design_db.store import DesignDB, DesignDBError, now_ts
from spire.design_db.verify import (VERIFICATION_SCHEMA, TestbenchDisagrees, VerificationError, VerificationFailed,
                                    read_verification)

DEFAULT_N_VECTORS = 256
DEFAULT_SIM_BUDGET_S = 300.0
EXHAUSTIVE_BITS = 12
_RANDOM_INIT = "-DSPIRE_RANDOM_INIT"       # registers without reset start with random values (Register(reset=False))
_VL_FLAGS = ["--sv", "-Wno-fatal", "-Wno-lint", _RANDOM_INIT]


class SimTimeout(VerificationError):
    """Verilator build/run blew past its budget. Raise ``--budget`` or trim the stimulus."""


# --- ports & stimulus -----------------------------------------------------------------------


def _ports_split(spec: Dict[str, Any]) -> Tuple[List[dict], List[dict], Optional[str], Optional[str]]:
    clock = spec.get("clock") or {}
    clk, rst = clock.get("clk"), clock.get("rst")
    ins = [p for p in spec["ports"] if p["dir"] == "input" and p["name"] not in (clk, rst)]
    outs = [p for p in spec["ports"] if p["dir"] == "output"]
    return ins, outs, clk, rst


def _mask(v: int, w: int) -> int:
    return v & ((1 << w) - 1)


def generate_auto_stimulus(ins: List[dict], n_vectors: int, seed: int,
                           sequential: bool) -> List[Dict[str, int]]:
    """Corners + seeded random; exhaustive when a combinational input space is tiny."""
    total_bits = sum(p["width"] for p in ins)
    if not sequential and total_bits <= EXHAUSTIVE_BITS:
        ranges = [range(1 << p["width"]) for p in ins]
        return [{p["name"]: v for p, v in zip(ins, combo)}
                for combo in itertools.product(*ranges)]
    corners: Dict[str, List[int]] = {}
    for p in ins:
        w = p["width"]
        vals = [0, _mask(-1, w), 1, _mask(-2, w),
                _mask(0xAAAAAAAAAAAAAAAA, w), _mask(0x5555555555555555, w)]
        corners[p["name"]] = list(dict.fromkeys(vals))       # dedup, keep order
    n_corner = max(len(v) for v in corners.values())
    vectors = [{name: vals[i % len(vals)] for name, vals in corners.items()}
               for i in range(n_corner)]
    rng = random.Random(seed)
    while len(vectors) < max(n_vectors, n_corner):
        vectors.append({p["name"]: rng.randrange(1 << p["width"]) for p in ins})
    return vectors[:max(n_vectors, n_corner)]


def load_stimulus_file(path: Path, ins: List[dict], n_vectors: int,
                       seed: int) -> List[Dict[str, int]]:
    ns = runpy.run_path(str(path))
    gen = ns.get("generate")
    if not callable(gen):
        raise DesignDBError(f"stimulus file {path} must define generate(ports, n_vectors, seed)")
    vectors = [{p["name"]: _mask(int(vec[p["name"]]), p["width"]) for p in ins}
               for vec in gen([dict(p) for p in ins], n_vectors, seed)]
    if not vectors:
        raise DesignDBError("stimulus generator produced no vectors")
    return vectors


def check_stimulus(spec_key: str, *, stimulus_file: str | Path,
                   n_vectors: int = DEFAULT_N_VECTORS, seed: int = 0,
                   db: Optional[Any] = None) -> Dict[str, Any]:
    """Dry-run an authored stimulus generator against a slot's interface — the cheap front half
    of a ``--stimulus`` freeze with **no side effects**: nothing is simulated, written, or
    frozen. The iteration aid for stimulus authors, since the freeze itself is one-shot."""
    d = DesignDB.open(db, create=False)
    slot = d.slot_dir(spec_key)
    spec = d.read_json(slot / "spec.json", None)
    if spec is None:
        raise DesignDBError(f"unknown slot {spec_key[:12]}… — register it first")
    ins, outs, _clk, _rst = _ports_split(spec)
    if not ins or not outs:
        raise DesignDBError("slot has no data inputs/outputs to stimulate")
    try:
        vectors = load_stimulus_file(Path(stimulus_file), ins, n_vectors, seed)
    except DesignDBError:
        raise
    except Exception as exc:            # generator bugs surface as a clean check verdict
        raise DesignDBError(f"stimulus check failed: {type(exc).__name__}: "
                            f"{str(exc).splitlines()[0][:300]}") from exc
    return {"check": "ok", "n_vectors": len(vectors),
            "data_inputs": [p["name"] for p in ins],
            "note": "generator loads and produces masked vectors (clk/rst are driven by the "
                    "testbench, not the generator); freeze with: spire db verify --slot <key> "
                    "--stimulus <file> [--author …]"}


# --- testbench generation -------------------------------------------------------------------


def _decl(name: str, w: int) -> str:
    return f"  logic {name};" if w == 1 else f"  logic [{w - 1}:0] {name};"


def _tb_text(mode: str, ins: List[dict], outs: List[dict], clk: Optional[str],
             rst: Optional[str]) -> str:
    """One template, two modes: ``gen`` (drive golden, record outputs) / ``check`` (compare)."""
    seq = clk is not None
    L: List[str] = ["module tb;", "  int total_checks;", "  int total_errors;", ""]
    for p in ins:
        L.append(_decl(p["name"], p["width"]))
    for p in outs:
        L.append(_decl(p["name"], p["width"]))
    if mode == "check":
        for p in outs:
            L.append(_decl("expected_" + p["name"], p["width"]))
    if seq:
        L.append("  logic clk_i, rst_i;")
        L.append("  always #5 clk_i = ~clk_i;")
    L.append("")
    ports = [f".{p['name']}({p['name']})" for p in ins + outs]
    if seq:
        ports.append(f".{clk}(clk_i)")
        if rst:
            ports.append(f".{rst}(rst_i)")
    L.append(f"  `DUT dut ({', '.join(ports)});")
    L += ["", "  integer fd, rc, line_num;", "  string line_buf;"]
    if mode == "gen":
        L.append("  integer ofd;")
    L += ["", "  initial begin", "    total_checks = 0;", "    total_errors = 0;"]
    if seq:
        L += ["    clk_i = 0;"] + ([f"    rst_i = 1;"] if rst else [])
        L += [f"    {p['name']} = 0;" for p in ins]
        L += ["    repeat (2) @(posedge clk_i);", "    #1;"]
        if rst:
            L.append("    rst_i = 0;")
    src = "inputs.dat" if mode == "gen" else "vectors.dat"
    L += [f'    fd = $fopen("{src}", "r");',
          "    if (fd == 0) begin",
          f'      $display("ERROR: cannot open {src}");',
          "      $fatal(1);",
          "    end"]
    if mode == "gen":
        L += ['    ofd = $fopen("vectors.dat", "w");']
    read_names = [p["name"] for p in ins] + \
        (["expected_" + p["name"] for p in outs] if mode == "check" else [])
    fmt = " ".join(["%d"] * len(read_names))
    L += ["    line_num = 0;",
          "    while (!$feof(fd)) begin",
          "      line_num = line_num + 1;",
          "      void'($fgets(line_buf, fd));",
          "      if (line_buf.len() == 0) continue;",
          '      if (line_buf.substr(0, 0) == "#") continue;',
          f'      rc = $sscanf(line_buf, "{fmt}", {", ".join(read_names)});',
          f"      if (rc != {len(read_names)}) continue;"]
    if seq:
        L += ["      @(negedge clk_i);", "      @(posedge clk_i);", "      #1;"]
    else:
        L += ["      #1;"]
    L.append("      total_checks = total_checks + 1;")
    if mode == "gen":
        wfmt = " ".join(["%0d"] * (len(ins) + len(outs)))
        wargs = ", ".join([p["name"] for p in ins] + [p["name"] for p in outs])
        L.append(f'      $fdisplay(ofd, "{wfmt}", {wargs});')
    else:
        for p in outs:
            n = p["name"]
            L += [f"      if ({n} !== expected_{n}) begin",
                  f'        $display("TB_ERROR line=%0d expected_{n}=%0d actual_{n}=%0d", '
                  f"line_num, expected_{n}, {n});",
                  "        total_errors = total_errors + 1;",
                  "      end"]
    L += ["    end", "    $fclose(fd);"]
    if mode == "gen":
        L.append("    $fclose(ofd);")
    L += ['    $display("TB_SUMMARY total=%0d errors=%0d", total_checks, total_errors);',
          '    if (total_errors != 0) $fatal(1, "FAIL");',
          '    $display("PASS");',
          "    $finish;",
          "  end",
          "endmodule"]
    return "\n".join(L) + "\n"


# --- verilator ------------------------------------------------------------------------------


def _top_module_name(verilog_text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", verilog_text, flags=re.S)
    for line in text.splitlines():
        m = re.match(r"\s*module\s+([A-Za-z_]\w*)", line.split("//")[0])
        if m:
            return m.group(1)
    raise VerificationError("could not find a module declaration in the design")


def _sub(args: List[str], cwd: Path, budget_s: float, what: str,
         env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(args, cwd=str(cwd), capture_output=True, text=True,
                              timeout=budget_s, env=env)
    except subprocess.TimeoutExpired:
        raise SimTimeout(f"{what} timed out after {budget_s:g} s — raise the sim budget "
                         f"(--budget / verification.json sim_budget_s)") from None


def _run_verilator(sources: List[Path], workdir: Path, dut_top: str, budget_s: float) -> str:
    if shutil.which("verilator") is None:
        raise VerificationError("verilator not found on PATH — sim verification unavailable")
    args = (["verilator", "--binary", "--top-module", "tb", "-o", "simv"] + _VL_FLAGS
            + [f"-DDUT={dut_top}"] + [str(s.resolve()) for s in sources])
    build = _sub(args, workdir, budget_s, "verilator build")
    if build.returncode != 0:
        raise VerificationError("verilator build failed:\n" + (build.stdout + build.stderr)[-800:])
    run = _sub([str(workdir / "obj_dir" / "simv")], workdir, budget_s, "simulation")
    out = run.stdout + run.stderr
    # A tb $fatal exits non-zero but still prints TB_SUMMARY; anything else non-zero is a crash.
    if run.returncode != 0 and "TB_SUMMARY" not in out:
        raise VerificationError(f"simulation crashed (rc={run.returncode}):\n"
                                + (out[-800:] or "(no output)"))
    return out


def _parse_summary(out: str) -> Tuple[int, int, bool]:
    m = re.search(r"TB_SUMMARY total=(\d+) errors=(\d+)", out)
    if not m:
        raise VerificationError("simulation produced no TB_SUMMARY:\n" + out[-800:])
    total, errors = int(m.group(1)), int(m.group(2))
    return total, errors, errors == 0 and "PASS" in out


# --- contract slots: the folder's own testbench -----------------------------------------------

# The vanilla RTLScout flow's Verilator flags (rtlscout/correctness.py): the same cycle counts as in the agent image.
_TB_FLAGS = ["--sv", "-Wall", "-Wno-DECLFILENAME", "-Wno-WIDTHEXPAND", "-Wno-UNUSEDSIGNAL", "--Wno-EOFNEWLINE",
             "-Wno-BLKSEQ", "-Wno-fatal", "--timescale", "1ns/10ps", _RANDOM_INIT]
TB_PARAM = re.compile(r"-G[A-Za-z_][A-Za-z0-9_]*=[0-9]+")          # the only arguments a check may pass
_TB_COUNT = re.compile(r"^TB_(CYCLES|READS|WRITES) total=(\d+)", re.M)
_TB_RUNSTATS = re.compile(r"^TB_RUNSTATS runs=(\d+) mean=([0-9.]+) max=(\d+)", re.M)


def run_contract_tb(tb_dir: Path, design_v: Path, workdir: Path, *, args: Sequence[str] = (),
                    budget_s: float = DEFAULT_SIM_BUDGET_S) -> Dict[str, Any]:
    """Run a contract slot's testbench (`tb.sv` + `vectors.dat` in `tb_dir`, `module tb` instantiating the task's
    module) on a design, with the vanilla flow's Verilator flags; `args` are `-G<param>=<int>` overrides only.
    Returns {pass, cycles (TB_CYCLES), reads, writes, runs, cycles_mean, cycles_max (TB_RUNSTATS), log}; a count the
    testbench does not print is None. The verdict is TB_SUMMARY with no errors and PASS."""
    if shutil.which("verilator") is None:
        raise VerificationError("verilator not found on PATH — a contract slot's gate runs the slot's testbench")
    bad = [a for a in args if not TB_PARAM.fullmatch(a)]
    if bad:
        raise VerificationError(f"testbench arguments must be -G<param>=<int> overrides, got {bad}")
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    for name in ("tb.sv", "vectors.dat"):
        shutil.copyfile(Path(tb_dir) / name, workdir / name)
    shutil.copyfile(design_v, workdir / "design.v")
    build = _sub(["verilator", "--binary", "--top-module", "tb", "-o", "simv", *_TB_FLAGS, *args, "design.v", "tb.sv"],
                 workdir, budget_s, "verilator build")
    if build.returncode != 0:
        raise VerificationFailed("the slot's testbench does not build with this design (module name and ports as in "
                                 "the task):\n" + (build.stdout + build.stderr)[-800:])
    run = _sub([str(workdir / "obj_dir" / "simv")], workdir, budget_s, "testbench")
    out = run.stdout + run.stderr
    if run.returncode != 0 and "TB_SUMMARY" not in out:
        raise VerificationError(f"testbench crashed (rc={run.returncode}):\n" + (out[-800:] or "(no output)"))
    _total, _errors, ok = _parse_summary(out)
    counts = {k.lower(): int(v) for k, v in _TB_COUNT.findall(out)}
    stats = _TB_RUNSTATS.search(out)
    return {"pass": ok, "cycles": counts.get("cycles"), "reads": counts.get("reads"), "writes": counts.get("writes"),
            "runs": int(stats.group(1)) if stats else None, "cycles_mean": float(stats.group(2)) if stats else None,
            "cycles_max": int(stats.group(3)) if stats else None, "log": out[-1500:]}


def slot_objective(objective: Any, where: Any, arm: str = "lean", *, spec: str = "contract") -> Optional[str]:
    """Validate the `objective` of a slot's cost settings: the slot's cost, or None. A cycle objective needs cycles,
    which only a contract's testbench reports: spec `contract` takes one of select.CYCLE_OBJECTIVES, spec `golden`
    one of the other select.OBJECTIVES (`area`, `delay`, `adp`, `edap`)."""
    from spire.design_db.select import CYCLE_OBJECTIVES, OBJECTIVES
    allowed = CYCLE_OBJECTIVES if spec == "contract" else tuple(o for o in OBJECTIVES if o not in CYCLE_OBJECTIVES)
    if objective is not None and objective not in allowed:
        why = "" if spec == "contract" else " (a slot judged against its golden has no cycles to count)"
        raise DesignDBError(f"{where}: {arm}.objective must be one of {allowed}, got {objective!r}{why}")
    return objective


def slot_objective_constants(constants: Any, objective: Optional[str], where: Path,
                             arm: str = "lean") -> Optional[Dict[str, Any]]:
    """Validate `<arm>.objective_constants` of a folder's metadata: the constants of a system objective
    (select.SYSTEM_OBJECTIVES, see `select.system_cycles` and `select.system_area`), needed with one and refused
    without: `bound`, `slope`, `cap` and `area` per measurement system, positive numbers, slope × cap at most bound
    (the system's cycles stay positive)."""
    from spire.design_db.select import SYSTEM_OBJECTIVES
    if objective not in SYSTEM_OBJECTIVES:
        if constants is not None:
            raise DesignDBError(f"{where}: {arm}.objective_constants is for the objectives {SYSTEM_OBJECTIVES}, not "
                                f"for {objective!r}")
        return None
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
    ok = (isinstance(constants, dict) and set(constants) == {"bound", "slope", "cap", "area"}
          and all(num(constants[k]) for k in ("bound", "slope", "cap")) and isinstance(constants["area"], dict)
          and bool(constants["area"]) and all(num(v) for v in constants["area"].values())
          and constants["slope"] * constants["cap"] <= constants["bound"])
    if not ok:
        raise DesignDBError(f"{where}: {arm}.objective {objective!r} needs {arm}.objective_constants, expected "
                            '{"bound": 661, "slope": 17, "cap": 18, "area": {"transistors": 15498}} (positive '
                            f"numbers, slope × cap at most bound), got {constants!r}")
    return constants


COST_SETTINGS = ("objective", "objective_constants", "delay_limit", "keep_registers", "rtlscout_metric")


def cost_settings(raw: Any, where: Any, *, spec: str, arm: str = "settings") -> Dict[str, Any]:
    """A slot's cost settings, validated: what ranks its designs and how they are measured. The one function for every
    freeze, whatever the method and the spec (verify.METHODS, verify.SPECS); the gate, `spire db cost` and the
    selection read the same entries from the slot's record.

    - `objective`: the slot's cost (`slot_objective`; which ones a slot can have depends on `spec`);
    - `objective_constants`: with a system objective, and only with one (`slot_objective_constants`);
    - `delay_limit`: a design whose delay is above it is rejected (`slot_delay_limit`);
    - `keep_registers`: the metrics count every register of a design as written, duplicated ones too;
    - `rtlscout_metric`: area and delay, the limit's too, are measured by an RTLScout cost (`slot_rtlscout_metric`).

    `raw`: an object with any of these entries (`folder_cost_settings` for a benchmark folder; the file of
    `set-verification --settings` for a slot judged against its golden); `arm` names them in an error. Returns all
    five, None where not set (`keep_registers`: False); `settings_entries` gives what a record carries of them."""
    if not isinstance(raw, dict) or set(raw) - set(COST_SETTINGS):
        raise DesignDBError(f"{where}: {arm} must be an object with entries of {COST_SETTINGS}, got {raw!r}")
    objective = slot_objective(raw.get("objective"), where, arm, spec=spec)
    constants = slot_objective_constants(raw.get("objective_constants"), objective, where, arm)
    return {"objective": objective, "objective_constants": constants,
            "delay_limit": slot_delay_limit(raw.get("delay_limit"), where, arm),
            "keep_registers": bool(raw.get("keep_registers")),
            "rtlscout_metric": slot_rtlscout_metric(raw.get("rtlscout_metric"), where, arm, constants=constants)}


def folder_cost_settings(meta: Dict[str, Any], arm: str, where: Path) -> Dict[str, Any]:
    """`cost_settings` of a benchmark folder's metadata for one arm (`lean` or `sim`): the arm's own entries and the
    top-level `rtlscout_metric`, which both arms share."""
    block = meta.get(arm) or {}
    raw = {k: block.get(k) for k in COST_SETTINGS if k != "rtlscout_metric" and block.get(k) is not None}
    if meta.get("rtlscout_metric") is not None:
        raw["rtlscout_metric"] = meta["rtlscout_metric"]
    return cost_settings(raw, where, spec="contract", arm=arm)


def settings_entries(settings: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The entries a verification record carries for `cost_settings` (none for None, a slot without settings): the
    objective and `keep_registers` always, the others when set."""
    if settings is None:
        return {}
    return {"objective": settings["objective"], "keep_registers": settings["keep_registers"],
            **{k: settings[k] for k in ("objective_constants", "delay_limit", "rtlscout_metric")
               if settings[k] is not None}}


def golden_settings_entries(d: DesignDB, spec_key: str, raw: Any, where: Any = "set-verification") -> Dict[str, Any]:
    """The record entries of the cost settings a freeze against the golden was given (`{}` for None): validated
    (`cost_settings`), and the golden held to them like every later design, measured with the `rtlscout_metric` and
    within the `delay_limit` (`insert.check_delay_limit`). So a slot whose measurement does not run where it is
    frozen is refused before anything is written. Also refused when the slot already holds designs: they were
    admitted without these settings, and their metrics would lack the slot's measurement."""
    if raw is None:
        return {}
    settings = cost_settings(raw, where, spec="golden")
    if d.derive_index(spec_key):
        raise DesignDBError(f"slot {spec_key[:12]}… already holds designs, admitted without these settings — set "
                            "them when the verification is first frozen, before the golden is seeded")
    from spire.design_db.insert import check_delay_limit
    with tempfile.TemporaryDirectory(prefix="spire_ddb_set_") as td:
        check_delay_limit(settings, d.slot_dir(spec_key) / "golden.v", Path(td), err=DesignDBError, what="the golden")
    return settings_entries(settings)


def folder_slot_params(meta: Dict[str, Any], where: Path) -> Dict[str, Any]:
    """`slot_params` of a folder's metadata (top level: one slot, whichever arm freezes it), validated; {} if none.
    They enter the slot's key (`keys.spec_key`): folders with one starting point and different contracts are
    different slots."""
    from spire.design_db.keys import slot_params
    try:
        return slot_params(meta.get("slot_params"), where)
    except ValueError as exc:
        raise DesignDBError(str(exc)) from None


def folder_starting_point_admitted(meta: Dict[str, Any], where: Path) -> bool:
    """`starting_point_admitted` of a folder's metadata (top level, default true; one slot, whichever arm freezes
    it). False: the starting point does not meet the contract. It gives the slot its key, ports and files as
    always, but the freeze does not judge it (its delay and its testbench runs are recorded, not required to pass),
    it is not seeded, and the slot starts without a design. The contract every candidate is held to is the same."""
    admitted = meta.get("starting_point_admitted", True)
    if not isinstance(admitted, bool):
        raise DesignDBError(f"{where}: starting_point_admitted must be true or false, got {admitted!r}")
    return admitted


def slot_delay_limit(limit: Any, where: Path, arm: str = "lean") -> Optional[float]:
    """Validate `<arm>.delay_limit` of a folder's metadata: the largest delay a design of the slot may have, as the
    gate measures it (`insert.gate_delay`), or None."""
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit <= 0):
        raise DesignDBError(f"{where}: {arm}.delay_limit must be a positive number, got {limit!r}")
    return limit


def slot_rtlscout_metric(setting: Any, where: Path, arm: str = "lean", *,
                         constants: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Validate `rtlscout_metric` of a folder's metadata (top level: one setting, read by the freeze of either arm),
    or None: the slot's designs are measured by an RTLScout cost, `{"name": <a cost of rtlscout.cost.COST_METRICS>,
    …}`, every other entry a keyword argument of RTLScout's `make_cost_metric` (`technology`, `target_delay`,
    `run_netlist_sim`), e.g. `{"name": "area", "technology": "asap7", "target_delay": 500}`. The gate then stamps
    that measurement into every design's metrics as a measurement system of its own (`annotate.rtlscout_system`:
    named by `technology`, else by `name`), and the slot's cost and its `delay_limit` are in that system.
    `keep_registers` is no entry of it: the measurement follows the arm's own `keep_registers`
    (`insert._technology_block`). A system objective of `arm` needs the area constant of that system."""
    if setting is None:
        return None
    from spire.design_db.annotate import RESERVED_SYSTEMS, rtlscout_system
    scalar = lambda v: isinstance(v, (str, int, float, bool))
    if not (isinstance(setting, dict) and isinstance(setting.get("name"), str) and setting["name"]
            and all(isinstance(k, str) and k.isidentifier() and scalar(v) for k, v in setting.items())):
        raise DesignDBError(f"{where}: rtlscout_metric must be an RTLScout cost and its arguments, e.g. "
                            '{"name": "area", "technology": "asap7", "target_delay": 500}, got ' f"{setting!r}")
    system = rtlscout_system(setting)
    taken = RESERVED_SYSTEMS | {"objective_constants", "testbench", "worst_cycles", "notes"}
    if not (isinstance(system, str) and system.isidentifier()) or system in taken:
        raise DesignDBError(f"{where}: rtlscout_metric would write the measurement system {system!r}: not an "
                            "identifier, or a name the gate uses")
    if "keep_registers" in setting:
        raise DesignDBError(f"{where}: rtlscout_metric must not set keep_registers: the measurement follows "
                            f"{arm}.keep_registers")
    if constants is not None and system not in constants["area"]:
        raise DesignDBError(f"{where}: {arm}.objective_constants.area has no constant for {system!r}, the "
                            "measurement system of rtlscout_metric")
    return setting


def testbench_checks(checks: Any, where: Path, arm: str = "lean") -> List[Dict[str, Any]]:
    """Validate `<arm>.testbench_checks`: a list of {name, args (-G overrides), max_cycles (optional)}."""
    out = []
    for c in checks if isinstance(checks, list) else [None]:
        ok = (isinstance(c, dict) and set(c) <= {"name", "args", "max_cycles"} and isinstance(c.get("name"), str)
              and re.fullmatch(r"[a-z][a-z0-9_]*", c["name"]) is not None and isinstance(c.get("args"), list)
              and all(isinstance(a, str) and TB_PARAM.fullmatch(a) for a in c["args"])
              and ("max_cycles" not in c or (isinstance(c["max_cycles"], int) and c["max_cycles"] >= 0)
                   or (isinstance(c["max_cycles"], str) and re.fullmatch(r"<[A-Z][A-Z0-9_]*>", c["max_cycles"]))))
        if not ok:
            raise DesignDBError(f"{where}: {arm}.testbench_checks entry {c!r}: expected "
                                '{"name": "adversary", "args": ["-GENV=2"], "max_cycles": 1000 | "<WORST_CYCLES>"}')
        out.append({k: c[k] for k in ("name", "args", "max_cycles") if k in c})
    if len({c["name"] for c in out}) != len(out):
        raise DesignDBError(f"{where}: {arm}.testbench_checks names must be distinct")
    return out


def run_testbench(tb_dir: Path, design_v: Path, workdir: Path, *, checks: Sequence[Dict[str, Any]],
                  declared: Dict[str, int], err=TestbenchDisagrees, what: str = "the design",
                  budget_s: Optional[float] = None) -> Dict[str, Any]:
    """The contract testbench on one design: its frozen defaults (the cycles the cost uses), then every check with
    its overrides and limit (`<NAME>` → the design's declared value). Raises `err` on a failure; returns the
    `metrics.json` testbench block: cycles, reads, writes, runs, cycles_mean, cycles_max, checks."""
    budget = budget_s if budget_s is not None else DEFAULT_SIM_BUDGET_S
    base = run_contract_tb(tb_dir, design_v, workdir / "tb", budget_s=budget)
    if not base["pass"]:
        raise err(f"{what} fails the slot's testbench (frozen settings):\n{base['log']}")
    block = {k: base[k] for k in ("cycles", "reads", "writes", "runs", "cycles_mean", "cycles_max")}
    block["checks"] = {}
    for c in checks:
        limit = c.get("max_cycles")
        if isinstance(limit, str):
            limit = declared[limit[1:-1]]
        r = run_contract_tb(tb_dir, design_v, workdir / f"tb_{c['name']}", args=c["args"], budget_s=budget)
        ok = r["pass"] and (limit is None or (r["cycles_max"] is not None and r["cycles_max"] <= limit))
        block["checks"][c["name"]] = {"args": c["args"], "cycles_max": r["cycles_max"], "limit": limit, "pass": ok}
        if not ok:
            raise err(f"{what} fails the slot's testbench check {c['name']!r} ({' '.join(c['args'])}): "
                      + (f"longest run {r['cycles_max']} cycles, limit {limit}" if r["pass"] else "FAIL")
                      + f"\n{r['log']}")
    return block


def observe_testbench(tb_dir: Path, design_v: Path, workdir: Path, *, checks: Sequence[Dict[str, Any]],
                      budget_s: Optional[float] = None) -> Dict[str, Any]:
    """The contract testbench on a starting point that is not judged (`starting_point_admitted: false`): the frozen
    defaults and every check are run and what they give is returned for the freeze record; nothing has to pass, and
    a named limit (`<NAME>`) has no value here. A testbench that does not build with the starting point, or that
    crashes, still raises (`run_contract_tb`): the slot's later designs could not be judged either. Returns
    {pass, cycles_max, checks: {name: {args, pass, cycles_max, limit (a numeric one)}}}."""
    budget = budget_s if budget_s is not None else DEFAULT_SIM_BUDGET_S
    base = run_contract_tb(tb_dir, design_v, workdir / "tb", budget_s=budget)
    out: Dict[str, Any] = {"pass": base["pass"], "cycles_max": base["cycles_max"], "checks": {}}
    for c in checks:
        r = run_contract_tb(tb_dir, design_v, workdir / f"tb_{c['name']}", args=c["args"], budget_s=budget)
        limit = c.get("max_cycles")
        out["checks"][c["name"]] = {"args": c["args"], "pass": r["pass"], "cycles_max": r["cycles_max"],
                                    **({"limit": limit} if isinstance(limit, int) else {})}
    return out


# --- contract slots, simulation arm: the folder's own testbench is the oracle -------------------

SIM_CONTRACT_FILES = ("description.md", "tb.sv", "vectors.dat")    # copied from the folder to the slot
DEFAULT_CONTRACT_SIM_BUDGET_S = 600.0
_PY_FILE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_PY_ARG = re.compile(r"--?[A-Za-z0-9][A-Za-z0-9_=.-]*")


def python_checks(checks: Any, folder: Path, where: Path) -> List[Dict[str, Any]]:
    """Validate `sim.python_checks`: [{name, script, files, args}], a script of the folder run on the design as
    `python <script> <design.py> <args>` beside `files` (which include the script); it must print PASS."""
    out = []
    for c in checks if isinstance(checks, list) else [None]:
        ok = (isinstance(c, dict) and set(c) <= {"name", "script", "files", "args"} and isinstance(c.get("name"), str)
              and re.fullmatch(r"[a-z][a-z0-9_]*", c["name"]) is not None and isinstance(c.get("files"), list)
              and all(isinstance(f, str) and _PY_FILE.fullmatch(f) for f in c["files"])
              and isinstance(c.get("script"), str) and c["script"] in c["files"] and c["script"].endswith(".py")
              and isinstance(c.get("args", []), list)
              and all(isinstance(a, str) and _PY_ARG.fullmatch(a) for a in c.get("args", [])))
        if not ok:
            raise DesignDBError(f"{where}: sim.python_checks entry {c!r}: expected "
                                '{"name": "upsets", "script": "pysim.py", "files": ["pysim.py", "env.py"], '
                                '"args": ["--quiet"]}')
        missing = [f for f in c["files"] if not (folder / f).is_file()]
        if missing:
            raise DesignDBError(f"{where}: sim.python_checks {c['name']!r}: missing {missing}")
        out.append({"name": c["name"], "script": c["script"], "files": list(c["files"]),
                    "args": list(c.get("args", []))})
    if len({c["name"] for c in out}) != len(out):
        raise DesignDBError(f"{where}: sim.python_checks names must be distinct")
    return out


def read_sim_folder(folder: str | Path) -> Dict[str, Any]:
    """The parts of a benchmark folder that a simulation contract freeze reads, and nothing else:

    - `metadata.json`: `sim.objective` (optional, the slot's cost, one of select.CYCLE_OBJECTIVES),
      `sim.objective_constants` (with `swacp`: the constants of the system the design is a part of),
      `sim.delay_limit` (optional: a design whose delay is above it is rejected), `sim.keep_registers` (optional,
      default false: the slot's metrics count every register of a design as written, duplicated ones too),
      `sim.testbench_checks` (optional, extra testbench runs with `-G` overrides that must pass, a numeric
      `max_cycles` held; their longest runs count for the observed worst case) and `sim.python_checks` (optional,
      scripts run on the design file in Spire's simulator, e.g. C3's upsets); `slot_params` (optional, top level:
      the slot's parameters, part of its key), `rtlscout_metric` (optional, top level: area and delay are
      measured by an RTLScout cost, `slot_rtlscout_metric`) and `starting_point_admitted` (optional, top level,
      default true: `folder_starting_point_admitted`);
    - `context/starting_point.py`, whose `build()` is the golden;
    - `description.md`, `tb.sv`, `vectors.dat` and the python checks' files, copied into the slot."""
    folder = Path(folder).resolve()
    meta_path = folder / "metadata.json"
    if not meta_path.exists():
        raise DesignDBError(f"{folder}: no metadata.json — not a benchmark folder")
    meta = json.loads(meta_path.read_text())
    sim = meta.get("sim") or {}
    checks = testbench_checks(sim.get("testbench_checks") or [], meta_path, arm="sim")
    named = [c["name"] for c in checks if isinstance(c.get("max_cycles"), str)]
    if named:
        raise DesignDBError(f"{meta_path}: sim.testbench_checks {named}: a sim slot has no declared values, "
                            "max_cycles must be a number")
    paths = {"starting_point.py": folder / "context" / "starting_point.py",
             **{n: folder / n for n in SIM_CONTRACT_FILES}}
    missing = [str(p.relative_to(folder)) for p in paths.values() if not p.exists()]
    if missing:
        raise DesignDBError(f"{folder}: missing {', '.join(missing)}")
    return {"folder": folder, **folder_cost_settings(meta, "sim", meta_path),
            "slot_params": folder_slot_params(meta, meta_path),
            "starting_point_admitted": folder_starting_point_admitted(meta, meta_path),
            "checks": checks, "python_checks": python_checks(sim.get("python_checks") or [], folder, meta_path),
            "paths": paths, "metadata_sha": hashlib.sha256(meta_path.read_bytes()).hexdigest()}


def _value(text: str) -> Any:
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def run_python_check(files_dir: Path, check: Dict[str, Any], design_py: Path, workdir: Path, *,
                     budget_s: float) -> Dict[str, Any]:
    """One python check: `python <script> <design.py> <args>` in a directory holding its files, with this interpreter
    (Spire importable) and the design's directory on PYTHONPATH (its helper modules). The verdict is a `PASS` line
    and exit code 0; its `TB_<NAME> key=value …` lines (but TB_CASE) are kept as `summary`, e.g.
    {"faults": {"flips": 384, "hangs": 0, …}}."""
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    for name in check["files"]:
        shutil.copyfile(Path(files_dir) / name, workdir / name)
    design_dir = str(Path(design_py).resolve().parent)            # the design's own helper modules import
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",          # no __pycache__ beside the design or in the slot
           "PYTHONPATH": os.pathsep.join(p for p in (design_dir, os.environ.get("PYTHONPATH")) if p)}
    run = _sub([sys.executable, check["script"], str(Path(design_py).resolve()), *check["args"]], workdir, budget_s,
               f"python check {check['name']}", env=env)
    out = run.stdout + run.stderr
    summary = {name.lower(): {k: _value(v) for k, v in re.findall(r"(\w+)=(\S+)", rest)}
               for name, rest in re.findall(r"^TB_([A-Z_]+) (.*)$", out, re.M) if name != "CASE"}
    return {"pass": run.returncode == 0 and re.search(r"^PASS$", out, re.M) is not None, "summary": summary,
            "log": out[-1500:]}


def run_sim_contract(d: DesignDB, spec_key: str, design_v: Path, workdir: Path, *,
                     design_py: Optional[Path]) -> Dict[str, Any]:
    """The gate of a simulation contract slot (method `sim`, spec `contract`): the slot's testbench is the oracle. Its
    frozen defaults, every testbench check (must pass, a numeric limit held), then every python check on the design
    file. Returns the evidence: {"testbench": the metrics.json block, "worst_cycles": {"value": the longest run observed
    over the testbench runs, "kind": "observed"}}; raises VerificationFailed."""
    slot = d.slot_dir(spec_key)
    verification = read_verification(d, spec_key, {})
    budget = float(verification.get("sim_budget_s", DEFAULT_CONTRACT_SIM_BUDGET_S))
    block = run_testbench(slot, design_v, workdir, checks=verification.get("testbench_checks") or [], declared={},
                          err=VerificationFailed, what="the design", budget_s=budget)
    longest = [block["cycles_max"]] + [c["cycles_max"] for c in block["checks"].values()]
    for c in verification.get("python_checks") or []:
        if design_py is None:
            raise VerificationFailed(f"this slot's check {c['name']!r} runs the design in Spire's simulator: insert it "
                                     "as a .py file defining build()")
        r = run_python_check(slot / "harness", c, design_py, workdir / f"py_{c['name']}", budget_s=budget)
        block["checks"][c["name"]] = {"script": c["script"], "summary": r["summary"], "pass": r["pass"]}
        if not r["pass"]:
            raise VerificationFailed(f"the design fails the slot's check {c['name']!r}:\n{r['log']}")
    evidence: Dict[str, Any] = {"testbench": block}
    if all(v is not None for v in longest):
        evidence["worst_cycles"] = {"value": max(longest), "kind": "observed"}
    return evidence


def freeze_sim_contract(folder: str | Path, *, author: Optional[str] = None,
                        sim_budget_s: float = DEFAULT_CONTRACT_SIM_BUDGET_S, dry_run: bool = False,
                        db: Optional[str | Path] = None) -> Dict[str, Any]:
    """Register and freeze a simulation contract slot from a benchmark folder (`set-verification --testbench --from`;
    see `read_sim_folder` for what is read): the starting point becomes the golden and must pass the folder's
    testbench and checks, and keep the folder's delay limit if it has one; every later design is judged by them
    alone. Everything is checked before anything is written: on failure, or with `dry_run`, the DB is unchanged.
    Returns the verification record plus `spec_key`; the caller seeds the golden.

    With the folder's `starting_point_admitted: false` the starting point is not judged: its delay, its testbench
    runs and the python checks are run and recorded (`starting_point` in the record), none has to pass, and the
    caller does not seed it."""
    from spire.design_db.insert import _elaborate_python, check_delay_limit
    from spire.design_db.keys import golden_and_key
    from spire.design_db.store import register_slot
    src = read_sim_folder(folder)
    with tempfile.TemporaryDirectory(prefix="spire_ddb_simctr_") as td:
        _v, info = _elaborate_python(src["paths"]["starting_point.py"], Path(td))
    net = info["netlist"]
    golden_verilog, _ports, key = golden_and_key(net, src["slot_params"])
    d = DesignDB.open(db)
    existing = read_verification(d, key)
    if existing is not None and existing.get("method", "cec") != "cec":
        raise DesignDBError(f"slot {key[:12]}… already has a frozen verification (immutable)")
    text = {n: p.read_text() for n, p in src["paths"].items()}
    harness = {f: (src["folder"] / f).read_text() for c in src["python_checks"] for f in c["files"]}
    with tempfile.TemporaryDirectory(prefix="spire_ddb_simfrz_") as td:
        golden_v = Path(td) / "golden.v"; golden_v.write_text(golden_verilog)
        admitted = src["starting_point_admitted"]
        delay = check_delay_limit(src, golden_v, Path(td), err=DesignDBError, what="the starting point",
                                  enforce=admitted)
        if admitted:
            run_testbench(src["folder"], golden_v, Path(td), checks=src["checks"], declared={}, err=DesignDBError,
                          what="the starting point", budget_s=sim_budget_s)
        else:
            observed = observe_testbench(src["folder"], golden_v, Path(td), checks=src["checks"],
                                         budget_s=sim_budget_s)
        for c in src["python_checks"]:
            r = run_python_check(src["folder"], c, src["paths"]["starting_point.py"], Path(td) / f"py_{c['name']}",
                                 budget_s=sim_budget_s)
            if not admitted:
                observed["checks"][c["name"]] = {"script": c["script"], "pass": r["pass"]}
            elif not r["pass"]:
                raise DesignDBError(f"the starting point fails the slot's check {c['name']!r}:\n{r['log']}")
    sha = lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()
    verification = {"schema": VERIFICATION_SCHEMA, "method": "sim", "spec": "contract", **settings_entries(src),
                    **({} if admitted else {"starting_point": {"admitted": False, "delay": delay,
                                                               "testbench": observed}}),
                    **({"slot_params": src["slot_params"]} if src["slot_params"] else {}),
                    "testbench_checks": src["checks"], "python_checks": src["python_checks"],
                    "sim_budget_s": float(sim_budget_s),
                    "source": {"folder": str(src["folder"]), "metadata_sha": src["metadata_sha"],
                               "files_sha": {**{n: sha(text[n]) for n in SIM_CONTRACT_FILES},
                                             **{f"harness/{n}": sha(t) for n, t in harness.items()}}},
                    "author": author, "frozen": now_ts()}
    if dry_run:
        return {**verification, "spec_key": key, "dry_run": True}
    register_slot(net, db=db, params=src["slot_params"])
    slot = d.slot_dir(key)
    for name in SIM_CONTRACT_FILES:
        (slot / name).unlink(missing_ok=True)
        d.atomic_write_text(slot / name, text[name])
        (slot / name).chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    if harness:
        shutil.rmtree(slot / "harness", ignore_errors=True)
        (slot / "harness").mkdir()
        for name, t in harness.items():
            (slot / "harness" / name).write_text(t)
            (slot / "harness" / name).chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    if not (slot / "starting_point.py").exists():                 # seeding runs the python checks on it
        d.atomic_write_text(slot / "starting_point.py", text["starting_point.py"])
    d.write_json(slot / "verification.json", verification)
    return {**verification, "spec_key": key}


# --- freeze + gate check --------------------------------------------------------------------


def freeze_sim_verification(spec_key: str, *, stimulus_file: Optional[str | Path] = None,
                            n_vectors: int = DEFAULT_N_VECTORS, seed: int = 0,
                            sim_budget_s: float = DEFAULT_SIM_BUDGET_S,
                            stimulus_author: Optional[str] = None, settings: Optional[Dict[str, Any]] = None,
                            db: Optional[Any] = None) -> Dict[str, Any]:
    """Build + freeze a sim verification for a slot: golden-simulated ``vectors.dat`` + ``tb.sv``.

    Tier 1 with auto stimulus, Tier 2 with an authored generator file. ``stimulus_author``
    records who authored the generator (``None`` when not given — no assumed identity; agent
    layers pass e.g. ``"agent:rtl-dv-prep"``) — it only applies to a ``stimulus_file`` freeze;
    Tier-1 freezes always record ``"auto"``. Immutable once
    frozen (a re-freeze would silently change the oracle designs were admitted against).
    ``settings``: the slot's cost settings (``cost_settings``, spec ``golden``), kept in the record.
    """
    d = DesignDB.open(db)
    slot = d.slot_dir(spec_key)
    spec = d.read_json(slot / "spec.json", None)
    if spec is None:
        raise DesignDBError(f"unknown slot {spec_key[:12]}… — register it first")
    existing = read_verification(d, spec_key)
    if existing is not None and existing.get("method", "cec") != "cec":
        raise DesignDBError("this slot's sim verification is already frozen (immutable — a "
                            "re-freeze would change the oracle admitted designs were checked "
                            "against)")
    entries = golden_settings_entries(d, spec_key, settings)
    ins, outs, clk, rst = _ports_split(spec)
    if not ins or not outs:
        raise DesignDBError("slot has no data inputs/outputs to stimulate")
    if spec.get("class") == "sequential" and clk is None:
        raise DesignDBError("sequential slot without recorded clock info — re-register the slot")
    sequential = clk is not None

    authored = stimulus_file is not None
    if stimulus_author is not None and not authored:
        raise DesignDBError("stimulus_author only applies to an authored (stimulus-file) freeze — "
                            "auto stimulus is always recorded as \"auto\"")
    author = stimulus_author if authored else "auto"
    if authored:
        vectors = load_stimulus_file(Path(stimulus_file), ins, n_vectors, seed)
    else:
        vectors = generate_auto_stimulus(ins, n_vectors, seed, sequential)

    golden_text = (slot / "golden.v").read_text()
    dut_top = _top_module_name(golden_text)
    with tempfile.TemporaryDirectory(prefix="spire_ddb_sim_") as td:
        w = Path(td)
        (w / "golden.v").write_text(golden_text)
        (w / "inputs.dat").write_text(
            "# " + " ".join(p["name"] for p in ins) + "\n"
            + "\n".join(" ".join(str(v[p["name"]]) for p in ins) for v in vectors) + "\n")
        (w / "tb_gen.sv").write_text(_tb_text("gen", ins, outs, clk, rst))
        out = _run_verilator([w / "tb_gen.sv", w / "golden.v"], w, dut_top, sim_budget_s)
        total, _errors, passed = _parse_summary(out)
        if not passed or total != len(vectors):
            raise VerificationError(f"golden simulation failed while recording the trace "
                                    f"({total}/{len(vectors)} vectors):\n" + out[-800:])
        d.atomic_write_text(slot / "vectors.dat", (w / "vectors.dat").read_text())
    d.atomic_write_text(slot / "tb.sv", _tb_text("check", ins, outs, clk, rst))
    for f in (slot / "tb.sv", slot / "vectors.dat"):                # frozen = read-only
        f.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    verification = {"schema": VERIFICATION_SCHEMA, "method": "sim", "spec": "golden", **entries,
                    "stimulus": "authored" if authored else "auto",
                    "author": author, "n_vectors": len(vectors),
                    "seed": None if authored else seed, "sim_budget_s": sim_budget_s,
                    "sequential": sequential, "frozen": now_ts()}
    d.write_json(slot / "verification.json", verification)
    return verification


def run_frozen_tb(spec_key: str, candidate_v: Path, workdir: Path, *,
                  db: Optional[Any] = None, budget_s: Optional[float] = None) -> None:
    """The sim-tier gate check: run the slot's frozen tb against a candidate; raise on non-PASS."""
    d = DesignDB.open(db)
    slot = d.slot_dir(spec_key)
    tb, vectors = slot / "tb.sv", slot / "vectors.dat"
    if not tb.exists() or not vectors.exists():
        raise VerificationError("slot has no frozen sim verification artifacts (tb.sv/vectors.dat)")
    budget = float(budget_s) if budget_s is not None else \
        float(read_verification(d, spec_key, {}).get("sim_budget_s", DEFAULT_SIM_BUDGET_S))
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(vectors, workdir / "vectors.dat")
    dut_top = _top_module_name(Path(candidate_v).read_text())
    out = _run_verilator([tb, Path(candidate_v)], workdir, dut_top, budget)
    total, errors, passed = _parse_summary(out)
    if not passed:
        detail = "\n".join(line for line in out.splitlines() if "TB_ERROR" in line)[:600]
        raise VerificationFailed(f"candidate fails the frozen trace: {errors}/{total} vector "
                                 f"mismatches\n{detail}")
