"""Verilog backend: rewrites a Spire IR for emission and prints it as one flat module."""

from __future__ import annotations

from typing import List

from spire import VERILOG_BANNER
from spire.expr import WIRE_LIKE_KINDS, fit_width, get_shared_wires
from spire.signal_name_inference import is_legal_verilog_identifier


def ir_to_verilog_lines(ir, collect_signals, simplify, cse, balance_mux_trees, balance_mux_min_n, selection_emission,
                        selection_cfg) -> List[str]:
    """Emit a :class:`~spire.ir.SpireIR` as Verilog source lines (``SpireIR.to_verilog_lines()`` is the public entry
    point and documents the options)."""
    if collect_signals:
        ir.collect_signals()
        # Post-construction peephole simplification (opt_expr / opt_muxtree analogue): constant folding, boolean
        # identities, trivial-mux collapse, and mux-tree guard substitution. Runs before CSE so that any newly-
        # exposed shared sub-expressions (e.g. mux(c, x, x) → x exposes x as a sharing target) get collapsed
        # afterward. Re-collect signals so auto-shared wires orphaned by guard substitution drop out of _signals
        # (and don't emit as dead `assign sig_N = …` lines).
        if simplify:
            from spire.passes.simplify import apply_simplify
            if apply_simplify(ir):
                ir.collect_signals()
        # Optional mux-tree balance pass: detect linear cascades of the form
        #   mux(sel == Const(0), v_0, mux(sel == Const(1), v_1, ... mux(sel == Const(N-1), v_{N-1}, default)))
        # with full power-of-2 coverage and N >= balance_mux_min_n, and rewrite as a balanced binary mux tree
        # using BITS of sel. Yosys+abc often fails to tree-balance the linear cascade back, leaving a deep AOI/OAI
        # chain on the critical path (see `benchmarks/dr_rtl_spire/router/_debug/DEBUGGING.md` for the analysis).
        if balance_mux_trees:
            from spire.passes.simplify import apply_mux_tree_balance
            if apply_mux_tree_balance(ir, min_n=balance_mux_min_n):
                ir.collect_signals()
        # Selection-emission auto-detection (opt-in): rewrite mux cascades
        # above the config thresholds into their best legal log-depth form.
        # Scope-level requests (`with selection_topology(...)` / decorator) are
        # eager at construction and independent of this pass. See
        # spire/passes/selection_emission.py for modes and requirements.
        if selection_emission or selection_cfg is not None:
            from spire.passes.selection_emission import (
                SelectionEmissionConfig, apply_selection_emission)
            _sel_cfg = selection_cfg or SelectionEmissionConfig(
                enabled=bool(selection_emission))
            if apply_selection_emission(ir, _sel_cfg):
                ir.collect_signals()
        # Post-construction structural CSE (Common Subexpression Elimination): collapse any
        # duplicate subtrees. Then re-collect so the freshly-created shared wires land in ir._signals for emission.
        if cse:
            from spire.passes.cse import apply_structural_cse
            if apply_structural_cse(ir):
                ir.collect_signals()
        # Width isolation (always on, last — the passes above want the original nesting): wire every remaining
        # inline compound operand so IEEE context re-sizing cannot diverge from node-width semantics.
        from spire.passes.width_isolation import apply_width_isolation
        if apply_width_isolation(ir):
            ir.collect_signals()

    # Basic checks. Signals tagged `_no_emit_drive` (custom-Verilog replacement) are exempt — the custom block
    # provides their value. Memory stores (`_MemoryArray`) are sim-only and always no-emit, so they and their
    # rdata registers fall through these checks without special-casing.
    for s in ir._signals:
        if not is_legal_verilog_identifier(s.name):
            raise ValueError(f"Signal name {s.name!r} ({s.kind}) is not a legal Verilog identifier — rename it "
                             f"(reserved words and non-ASCII characters are not allowed)")
        if s._driver is not None or s._no_emit_drive:
            continue
        if ir.is_global_io(s, "output"):
            raise ValueError(f"Output '{s.name}' has no driver.")
        if s.kind == "reg":
            raise ValueError(f"Register '{s.name}' has no next-state assignment.")

    # Collect custom-Verilog blocks from any Component that owns part of this module's design graph (top-level
    # Component via `ir.component`, plus embedded Components reached through `_owning_component` back-edges
    # on IO wires). Called here so port-wire names are already uniquified.
    custom_blocks: list[str] = []
    seen_owners: set = set()
    def _maybe_collect(comp):
        if comp is None or id(comp) in seen_owners:
            return
        if hasattr(comp, "custom_verilog"):
            seen_owners.add(id(comp))
            custom_blocks.append(comp.custom_verilog())
    _maybe_collect(ir.component)
    for s in ir._signals:
        _maybe_collect(getattr(s, "_owning_component", None))

    lines: List[str] = [VERILOG_BANNER, ""]
    # Ports list
    port_names = [p.name for p in ir._ports]
    ports_csv = ", ".join(port_names)
    lines.append(f"module {ir.name} ({ports_csv});")

    # Declarations
    lines.append("// Ports")
    for p in ir._ports:
        dir_ = "input" if p.kind == "input" else "output"
        sign = "signed " if p.typ.signed else ""
        rng = p.typ.range_str()
        lines.append(f"  {dir_} {sign}{rng} {p.name};")

    wires = ir._internals_of(WIRE_LIKE_KINDS)
    if not collect_signals:
        wires += [s for s in get_shared_wires() if not any(s is w for w in wires)]

    regs_all = ir._internals_of(("reg",))
    regs = regs_all

    # Anything sequential needs a clock — also `_no_emit_drive` registers (their always block
    # lives in a primitive's custom Verilog). Async ROMs are clockless (needs_clock is False).
    clocked = ir._clocked_internals()
    if clocked and not ir.with_clock:
        raise ValueError(f"Registers/memories present (e.g. '{clocked[0].name}') but the module has "
                         f"no clock input; emit with with_clock=True")

    lines.append('// Wires')
    for w in wires:
        if w._no_emit_decl:
            continue
        sign = "signed " if w.typ.signed else ""
        rng = w.typ.range_str()
        lines.append(f"  wire {sign}{rng} {w.name};")
    lines.append('// Registers')
    for r in regs_all:
        if r._no_emit_decl:
            continue
        sign = "signed " if r.typ.signed else ""
        rng = r.typ.range_str()
        lines.append(f"  reg {sign}{rng} {r.name};")

    # Combinational assigns for wires/outputs. `_MemoryArray` port wires are no-emit (the wrapping primitive's
    # custom_verilog drives the storage), so they're skipped here via the `_no_emit_drive` guard.
    lines.append("// Combinational assignments")
    for s in [*wires, *ir._ports_of("output")]:
        if s._no_emit_drive:
            continue
        if s._driver is not None:
            rhs = fit_width(s._driver, s.typ).to_verilog()
            lines.append(f"  assign {s.name} = {rhs};")

    # Sequential logic for normal regs. Registers without reset (Register(..., reset=False)) get a clock-only
    # block, and in simulation with SPIRE_RANDOM_INIT defined a random start value.
    lines.append("// Sequential logic")
    emit_regs = [r for r in regs if not r._no_emit_drive]
    if emit_regs:
        if ir.clk is None:
            raise ValueError(f"module '{ir.name}' contains registers but was built with "
                             f"with_clock=False; registers need the global clock")
        reset_regs = [r for r in emit_regs if ir.with_reset and not r._no_reset]
        plain_regs = [r for r in emit_regs if not ir.with_reset or r._no_reset]
        if reset_regs:
            lines.append(f"  always @(posedge {ir.clk.name} or posedge {ir.rst.name}) begin")
            lines.append(f"    if ({ir.rst.name}) begin")
            for r in reset_regs:
                init = r._init.to_verilog() if r._init is not None else f"{r.typ.width}'d0"
                lines.append(f"      {r.name} <= {init};")
            lines.append("    end else begin")
            for r in reset_regs:
                lines.append(f"      {r.name} <= {fit_width(r._driver, r.typ).to_verilog()};")
            lines.append("    end")
            lines.append("  end")
        if plain_regs:
            lines.append(f"  always @(posedge {ir.clk.name}) begin")
            for r in plain_regs:
                lines.append(f"    {r.name} <= {fit_width(r._driver, r.typ).to_verilog()};")
            lines.append("  end")
        random_start = [r for r in emit_regs if r._no_reset]
        if random_start:
            lines += ["`ifdef SPIRE_RANDOM_INIT", "  // verilator lint_off WIDTHTRUNC", "  initial begin"]
            lines += [f"    {r.name} = {{{', '.join(['$urandom'] * ((r.typ.width + 31) // 32))}}};"
                      for r in random_start]
            lines += ["  end", "  // verilator lint_on WIDTHTRUNC", "`endif"]

    # Custom Verilog blocks (one per Component that provides `custom_verilog`).
    if custom_blocks:
        lines.append("// Custom Verilog")
        for block in custom_blocks:
            lines.extend(block.splitlines())

    lines.append("endmodule")
    return lines
