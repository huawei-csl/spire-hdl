import contextlib
import ctypes
import os
import sys
import tempfile
from typing import Callable, List, Optional

from aigverse import DepthAig, aig_cut_rewriting, aig_resubstitution, balancing, sop_refactoring

from spire.aig.aig_aigerverse import _get_aag_sym, conv_aag_into_aig, conv_aig_into_aag
from spire.arithmetic.int_multipliers.eval.testvector_generation import TestVectors
from spire.expr import Expr, Op2
from spire.aiger import AigerExporter, AigerImporter
from spire.component import IOCollector
from spire.component import Netlist
from spire.simulator import Simulator


DEFAULT_N_ITER_OPTIMIZATIONS = 3
# The heavy flow's price of one register bit. yosys `stat -tech cmos` prices only a plain flip-flop ($_DFF_P_/$_DFF_N_,
# 16 transistors) and none with a reset or an enable (it prints `N+` and leaves them out), so the heavy flow takes every
# flip-flop and latch out of yosys' count and adds this fixed price per bit: yosys' own figure for a flip-flop.
TRANSISTORS_PER_REGISTER_BIT = 16
_REGISTER_CELLS = ("$_DFF", "$_SDFF", "$_ALDFF", "$_FF_", "$_DLATCH", "$_SR_")   # yosys' fine-grained state cells
_WORD_REGISTER_CELLS = ("$ff", "$dff", "$dffe", "$dffsr", "$dffsre", "$adff", "$adffe", "$aldff", "$aldffe", "$sdff",
                        "$sdffe", "$sdffce", "$dlatch", "$adlatch", "$dlatchsr", "$sr")   # and its word-level ones
# A slot's `keep_registers` setting: every register of the design as written counts. Synthesis otherwise merges
# registers with the same input, so a duplicated register costs nothing and the logic comparing the two copies folds
# to a constant. These passes run before synthesis and mark every flip-flop and latch `keep`: the copies stay two
# signals, so the logic that reads both stays too. The same passes serve the transistor flow below and the gate's
# AIG (`design_db.insert._candidate_aag`), so both measurement systems count the same registers.
KEEP_REGISTERS_PASSES = ("proc", "setattr -set keep 1 " + " ".join(
    [f"t:{c}" for c in _WORD_REGISTER_CELLS] + [f"t:{c}*" for c in _REGISTER_CELLS]))


@contextlib.contextmanager
def _suppress_output(stderr: bool = True):
    """Suppress all writes to stdout (and optionally stderr) at both Python and C/extension level."""
    sys.stdout.flush()
    if stderr:
        sys.stderr.flush()
    try:
        ctypes.CDLL(None).fflush(None)  # flush all C stdio buffers
    except Exception:
        pass
    saved_out = os.dup(1)
    saved_err = os.dup(2) if stderr else None
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    if stderr:
        os.dup2(devnull, 2)
    os.close(devnull)
    old_pyout = sys.stdout
    old_pyerr = sys.stderr
    sys.stdout = open(os.devnull, 'w')
    if stderr:
        sys.stderr = sys.stdout
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stdout.close()
        sys.stdout = old_pyout
        sys.stderr = old_pyerr
        try:
            ctypes.CDLL(None).fflush(None)
        except Exception:
            pass
        os.dup2(saved_out, 1)
        os.close(saved_out)
        if saved_err is not None:
            os.dup2(saved_err, 2)
            os.close(saved_err)


def _resolve_n_iter_optimizations(n_iter_optimizations: Optional[int]) -> int:
    """Resolve None to the shared default iteration count."""
    return DEFAULT_N_ITER_OPTIMIZATIONS if n_iter_optimizations is None else n_iter_optimizations


def optimize_aig_elaborate(aig_in, n_iter_optimizations: Optional[int] = None) -> dict:

    n_iter_optimizations = _resolve_n_iter_optimizations(n_iter_optimizations)

    best_gate = None
    best_depth = None

    best_stats = None
    best_aig = None

    op_seq_tuple = ([aig_resubstitution, sop_refactoring, aig_cut_rewriting], [aig_resubstitution, sop_refactoring, aig_cut_rewriting, balancing])

    for op_seq in op_seq_tuple:
        aig = aig_in.clone()
        for i in range(n_iter_optimizations):
            for op in op_seq:
                op(aig)
                depth_aig = DepthAig(aig)
                stats = {
                    "num_pis": len(aig.pis()),
                    "num_pos": len(aig.pos()),
                    "num_gates": len(aig.gates()),
                    "size": aig.size(),
                    "depth": depth_aig.num_levels(),
                }
                if best_gate is None or stats["num_gates"] < best_gate:
                    best_gate = stats["num_gates"]
                    best_depth = stats["depth"]
                    best_stats = stats
                    best_aig = aig
                elif stats["num_gates"] == best_gate and stats["depth"] < best_depth:
                    best_depth = stats["depth"]
                    best_stats = stats
                    best_aig = aig

    return best_aig, best_stats


def optimize_aig_simple(aig, n_iter_optimizations: Optional[int] = None) -> dict:
    n_iter_optimizations = _resolve_n_iter_optimizations(n_iter_optimizations)
    for i in range(n_iter_optimizations):
        for optimization in [aig_resubstitution, sop_refactoring, aig_cut_rewriting]: #, balancing]: balancing increases size
            optimization(aig)
    return aig

def optimize_aag(aag_lines: List[str], n_iter_optimizations: Optional[int] = None, simple=False) -> List[str]:

    aig = conv_aag_into_aig(aag_lines)

    if simple:
        aig = optimize_aig_simple(aig, n_iter_optimizations=n_iter_optimizations)
    else:
        aig, _ = optimize_aig_elaborate(aig, n_iter_optimizations=n_iter_optimizations)

    aag_optimized = conv_aig_into_aag(aig, symbols=_get_aag_sym(aag_lines))

    return aag_optimized


def refactor_module_to_aig(module: Netlist, optimize=True, n_iter_optimizations: Optional[int] = None) -> Netlist:
    # get AIG
    aag = AigerExporter(module).get_aag()
    if optimize:
        aag = optimize_aag(aag, n_iter_optimizations=n_iter_optimizations)
    m_aig = AigerImporter(aag).get_spire_netlist()
    try:
        spec = module.component.get_spec()
    except (AttributeError, TypeError):
        spec = module.get_spec()
    IOCollector().group(m_aig, spec) # regroup I/Os to match original port widths
    return m_aig


def get_aig_stats(m: Netlist, n_iter_optimizations: Optional[int] = None, simple=False) -> dict:
    aag_lines = AigerExporter(m).get_aag()
    aig = conv_aag_into_aig(aag_lines)

    if simple:
        aig = optimize_aig_simple(aig, n_iter_optimizations=n_iter_optimizations)
    else:
        aig, _ = optimize_aig_elaborate(aig, n_iter_optimizations=n_iter_optimizations)

    depth_aig = DepthAig(aig)

    stats = {
        'num_pis': len(aig.pis()),
        'num_pos': len(aig.pos()),
        'num_gates': len(aig.gates()),
        'size': aig.size(),
        'depth': depth_aig.num_levels(),
    }
    return stats


# -- sim

def run_vectors(
    m: Netlist, vectors: TestVectors, 
    decoder: Callable[[int], float] | None = None, exprs: Optional[List[Expr]] = None,
    use_signed: bool = False,
    raise_on_fail: bool = True,
    print_on_pass: bool = False,
) -> None:
    sim = Simulator(m)
    sim.trace_enabled = True if exprs is not None else False
    sim.traced_expressions = exprs if exprs is not None else []
    run_vectors_on_simulator(
        sim, vectors, decoder=decoder, use_signed=use_signed,
        raise_on_fail=raise_on_fail, print_on_pass=print_on_pass,
    )
    return sim.trace_history


def run_vectors_on_simulator(
    sim: Simulator, vectors: TestVectors,
    decoder: Callable[[int], float] | None = None,
    use_signed: bool = False,
    raise_on_fail: bool = True,
    print_on_pass: bool = False,
    with_clk: bool = False,
    test_name: Optional[str] = None,
) -> None:
    
    """
    Generic runner:
      vectors: list of (label, inputs{name->int}, expected{name->int})
    Prints mismatches; raises AssertionError at the end if any failed.
    """

    fails = 0
    for name, ins, outs in vectors:
        for k, v in ins.items():
            if k[0] == "_":
                continue
            sim.set(k, v)
        if with_clk:
            sim.step()
        sim.eval()
        bad = []
        for oname, exp in outs.items():
            if oname[0] == "_":
                continue
            got_raw = sim.peek(oname)
            got_signed = sim.get(oname)
            got = got_signed if use_signed else got_raw
            if got != exp:
                if decoder and oname == "y":
                    bad.append(f"{oname}: got=0x{got:0X} ({decoder(got):.8g})  exp=0x{exp:0X} ({decoder(exp):.8g})")
                else:
                    bad.append(f"{oname}: got=0x{got:0X}  exp=0x{exp:0X}")
            else:
                if print_on_pass:
                    if decoder and oname == "y":
                        print(f"PASS {name}: {oname}=0x{got:0X} ({decoder(got):.8g})")
                    else:
                        print(f"PASS {name}: {oname}=0x{got:0X} ({got})")
        if bad:
            fails += 1
            print(f"FAIL  {name}:  " + " | ".join(bad))
    
    test_name = "" if test_name is None else test_name + " - "
    print(f"{test_name}Number of vectors: {len(vectors)}, {fails} failures")
    if fails and raise_on_fail:
        raise AssertionError(f"{fails}/{len(vectors)} vectors failed")

    return fails

def get_switch_count(states_list) -> float:
    # get all ids from step 0
    ids = set(states_list[0].keys())
    # count number of switches per id
    switches = {i: 0 for i in ids}
    for i in ids:
        last = states_list[0][i]
        for s in states_list[1:]:
            if s[i] != last:
                switches[i] += 1
                last = s[i]
    # sum up all switches
    total_switches = sum(switches.values())
    return total_switches / len(states_list)  # average per vector


def sim_and_switch_count(module: Netlist, vectors: TestVectors) -> Netlist:

    m_aig = refactor_module_to_aig(module)

    # AIG network test sim
    run_vectors(m_aig, vectors[0:min(16, len(vectors))])  # smoke test

    exprs = m_aig.all_exprs()
    all_ands = [e for e in exprs if isinstance(e, Op2) and e.op == "&"]

    def run_and_count(vecs_run) -> int:
        states_list = run_vectors(m_aig, vecs_run, exprs=all_ands)
        return get_switch_count(states_list)             

    switches = run_and_count(vectors)

    return switches


def _run_yosys_metric_flow(read_cmd: str, deepsyn: bool = False, auto_top: bool = False, suppress_stderr: bool = True) -> dict:
    fd, stat_tmp_file = tempfile.mkstemp(suffix=".json")
    os.close(fd)

    abc_tmp_file = None
    if deepsyn:
        # create abc script temp file
        fd_abc, abc_tmp_file = tempfile.mkstemp(suffix=".abc")
        os.close(fd_abc)
        with open(abc_tmp_file, "w") as f:
            # I: stop after I iterations without improvement, J: random initializations, T: timeout (seconds)
            f.write("strash; &get -n; &deepsyn J 5 -T 100; &put\n")

    try:
        with _suppress_output(stderr=suppress_stderr):
            from pyosys import libyosys as ys  # lazy: yosys-backed entry points only
            ys.run_pass("design -reset")
            ys.run_pass(read_cmd)
            if auto_top:
                ys.run_pass("hierarchy -check -auto-top")
            ys.run_pass("rename -top top")
            ys.run_pass("hierarchy -check")
            ys.run_pass("proc; opt; fsm; memory; opt")
            if deepsyn:
                ys.run_pass(f"abc -script {abc_tmp_file}")
            ys.run_pass("techmap; opt; abc -fast; opt")
            ys.run_pass("rename -wire -suffix _reg t:*DFF*")
            ys.run_pass(f"tee -q -o {stat_tmp_file} stat -top top -tech cmos -json")

        # read stats from json file
        import json
        with open(stat_tmp_file, "r") as f:
            stats = json.load(f)
    finally:
        os.remove(stat_tmp_file)
        if abc_tmp_file and os.path.exists(abc_tmp_file):
            os.remove(abc_tmp_file)

    stats = stats["modules"]["\\top"]
    # plus in case of registers, because they are not counted
    stats["estimated_num_transistors"] = int(stats["estimated_num_transistors"].replace("+", ""))
    return stats


def extract_yosys_metrics(aag_lines: list[str], deepsyn=False) -> dict:
    fd, aag_tmp_file = tempfile.mkstemp(suffix=".aag")
    os.close(fd)
    with open(aag_tmp_file, "w") as f:
        f.write("\n".join(aag_lines) + "\n")

    try:
        return _run_yosys_metric_flow(f"read_aiger {aag_tmp_file}", deepsyn=deepsyn, auto_top=False)
    finally:
        os.remove(aag_tmp_file)


def extract_yosys_metrics_from_verilog(verilog_lines: list[str], deepsyn=False) -> dict:
    fd, verilog_tmp_file = tempfile.mkstemp(suffix=".v")
    os.close(fd)
    with open(verilog_tmp_file, "w") as f:
        f.write("\n".join(verilog_lines) + "\n")

    try:
        return _run_yosys_metric_flow(f"read_verilog -sv {verilog_tmp_file}", deepsyn=deepsyn, auto_top=True)
    finally:
        os.remove(verilog_tmp_file)


def extract_yosys_metrics_from_verilog_file(filename: str, deepsyn=False) -> dict:
    with open(filename, "r") as f:
        verilog_lines = f.read().splitlines()
    return extract_yosys_metrics_from_verilog(verilog_lines, deepsyn=deepsyn)


def _run_yosys_heavy_metric_flow(read_cmd: str, auto_top: bool = False,
                                  suppress_stderr: bool = True, keep_registers: bool = False) -> dict:
    """Yosys flow using the full `synth; clean -purge` pipeline.

    Mirrors `core/cost.py`'s `yosys_transistors` measurement: full multi-pass `synth` (proc/opt/wreduce/alumacc/share/peepopt/techmap/abc -fast/opt/etc.)
    followed by `clean -purge`. Reads the recursive `Estimated number of transistors:` line from text
    `stat -tech cmos -top top` for the logic, with the register cells deleted, and adds `TRANSISTORS_PER_REGISTER_BIT`
    per register bit (counted over the hierarchy by `stat -json`). `keep_registers`: no register of the design as
    written is merged or removed (`KEEP_REGISTERS_PASSES`).

    Returns the same flat dict as `_run_yosys_metric_flow` for caller convenience, plus `logic_transistors` and
    `register_bits`.
    """
    fd, stat_tmp_file = tempfile.mkstemp(suffix=".txt")
    os.close(fd)
    fd, cells_tmp_file = tempfile.mkstemp(suffix=".json")
    os.close(fd)

    try:
        with _suppress_output(stderr=suppress_stderr):
            from pyosys import libyosys as ys  # lazy: yosys-backed entry points only
            ys.run_pass("design -reset")
            ys.run_pass(read_cmd)
            if auto_top:
                ys.run_pass("hierarchy -check -auto-top")
            ys.run_pass("rename -top top")
            ys.run_pass("hierarchy -check")
            for keep_pass in KEEP_REGISTERS_PASSES if keep_registers else ():
                ys.run_pass(keep_pass)
            ys.run_pass("synth -top top")
            ys.run_pass("clean -purge")
            ys.run_pass(f"tee -q -o {cells_tmp_file} stat -json -top top")
            ys.run_pass("delete " + " ".join(f"t:{c}*" for c in _REGISTER_CELLS))
            ys.run_pass(f"tee -q -o {stat_tmp_file} stat -top top -tech cmos")
        text = open(stat_tmp_file).read()
        import json
        cells = json.load(open(cells_tmp_file))
    finally:
        for f in (stat_tmp_file, cells_tmp_file):
            if os.path.exists(f):
                os.remove(f)

    import re as _re
    matches = _re.findall(r"Estimated number of transistors:\s+(\d+)", text)
    if not matches:
        raise ValueError("Could not parse heavy transistor estimate from yosys stat output")
    # Last match is the hierarchy roll-up (or the sole module if flat).
    logic = int(matches[-1])
    by_type = (cells.get("design") or cells["modules"]["\\top"])["num_cells_by_type"]
    registers = sum(n for t, n in by_type.items() if t.startswith(_REGISTER_CELLS))
    return {"estimated_num_transistors": logic + TRANSISTORS_PER_REGISTER_BIT * registers,
            "logic_transistors": logic, "register_bits": registers}


def extract_yosys_heavy_metrics_from_verilog(verilog_lines: list[str], keep_registers: bool = False) -> dict:
    """Heavy-pipeline counterpart to `extract_yosys_metrics_from_verilog`.
    """
    fd, verilog_tmp_file = tempfile.mkstemp(suffix=".v")
    os.close(fd)
    with open(verilog_tmp_file, "w") as f:
        f.write("\n".join(verilog_lines) + "\n")
    try:
        return _run_yosys_heavy_metric_flow(
            f"read_verilog -sv {verilog_tmp_file}", auto_top=True, keep_registers=keep_registers)
    finally:
        os.remove(verilog_tmp_file)


def get_yosys_metrics(m: Netlist, n_iter_optimizations: Optional[int] = None, deepsyn=False, suppress_stderr: bool = True, via_aig=True) -> int:
    if via_aig:
        with _suppress_output(stderr=suppress_stderr):
            print("Exporting AAG...")
            aag_lines = AigerExporter(m).get_aag()
            print("Exporting AAG done")

            if n_iter_optimizations is None or n_iter_optimizations > 0:
                aag_lines = optimize_aag(aag_lines, n_iter_optimizations=n_iter_optimizations)

            print("Optimizing AAG done")
        stat = extract_yosys_metrics(aag_lines, deepsyn=deepsyn)
    else:
        with _suppress_output(stderr=suppress_stderr):
            stat = extract_yosys_metrics_from_verilog(m.to_verilog_lines(), deepsyn=deepsyn)
    return stat

def get_transistor_count_from_stats(stats: dict) -> int:
    return stats["estimated_num_transistors"]

def get_yosys_transistor_count(m: Netlist, n_iter_optimizations: Optional[int] = None, deepsyn=False, via_aig=True) -> int:
    stats = get_yosys_metrics(m, n_iter_optimizations=n_iter_optimizations, deepsyn=deepsyn, via_aig=via_aig)
    return get_transistor_count_from_stats(stats)
