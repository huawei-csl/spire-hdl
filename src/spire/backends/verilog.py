"""Verilog backend: rewrites a Spire IR for emission and prints it as hierarchical modules."""

from __future__ import annotations

from typing import List

from spire import VERILOG_BANNER
from spire.expr import WIRE_LIKE_KINDS, Concat, Const, Expr, Op1, Op2, Resize, Signal, Slice, Ternary, fit_width
from spire.memory import _ArrayIndex
from spire.sharing import expression_scope
from spire.hierarchy import expand, local_copy
from spire.signal_name_inference import is_legal_verilog_identifier
from spire.visitor import ExprVisitor


class _VerilogExprVisitor(ExprVisitor[str]):
    """Render expressions using the signal names assigned for one module emission."""

    def visit_const(self, e: Const) -> str:
        w, val = e.typ.width, int(e.value)
        if e.typ.is_bool and not e.typ.signed:  # A signed one-bit 1 represents -1.
            return "1'b1" if val else "1'b0"
        if w == 0:
            raise ValueError("Cannot emit zero-width constants directly; use them only as placeholders in Concat.")
        if val < 0:
            if val == -(1 << (w - 1)):
                # Negating the most-negative literal can give a positive value in a wider context.
                return f"$signed({w}'d{val & ((1 << w) - 1)})"
            return f"-{w}'sd{abs(val)}"
        base = "sd" if e.typ.signed else "d"
        return f"{w}'{base}{val}"

    def visit_signal(self, e: Signal) -> str:
        return e.name

    def visit_array_index(self, e: _ArrayIndex) -> str:
        return f"{e.mem.name}[{e.addr_wire.name}]"

    def visit_op1(self, e: Op1) -> str:
        return f"({e.op}{self.visit(e.a)})"

    def visit_op2(self, e: Op2) -> str:
        a, b = self.visit(e.a), self.visit(e.b)
        if e.op == "nand":
            return f"~({a} & {b})"
        return f"({a} {e.op} {b})"

    def visit_ternary(self, e: Ternary) -> str:
        a = self.visit(fit_width(e.a, e.typ))
        b = self.visit(fit_width(e.b, e.typ))
        return f"({self.visit(e.sel)} ? {a} : {b})"

    def visit_concat(self, e: Concat) -> str:
        # Structured aggregates retain empty sub-arrays. Only nonempty parts contribute bits.
        parts = [self.visit(p) for p in reversed(e.parts) if p.typ.width > 0]
        if not parts:
            raise ValueError("cannot emit a zero-width aggregate")
        return "{" + ", ".join(parts) + "}"

    def visit_slice(self, e: Slice) -> str:
        if e.typ.width == e.a.typ.width:  # Also avoids indexing a one-bit signal.
            return self.visit(e.a)
        if isinstance(e.a, Const):  # Verilog forbids bit-selects on literals.
            bits = (e.a.value >> e.lsb) & ((1 << e.typ.width) - 1)
            return self.visit_const(Const(bits, e.typ))
        index = str(e.lsb) if e.typ.width == 1 else f"{e.msb}:{e.lsb}"
        return f"{self.visit(e.a)}[{index}]"

    def visit_resize(self, e: Resize) -> str:
        aw, tw = e.a.typ.width, e.to_width
        if aw == tw:
            return self.visit(e.a)
        if isinstance(e.a, Const):
            # Resize the literal directly to avoid a bit-select on a constant.
            bits = e.a.value & ((1 << tw) - 1)
            if e.typ.signed and bits & (1 << (tw - 1)):
                bits -= 1 << tw
            return self.visit_const(Const(bits, e.typ))
        value = self.visit(e.a)
        if aw > tw:
            return f"{value}[{tw - 1}:0]"
        fill = "1'b0"
        if e.a.typ.signed:
            fill = value if aw == 1 else f"{value}[{aw - 1}]"
        return f"{{{{{tw - aw}{{{fill}}}}}, {value}}}"

    def visit_unsupported(self, e: Expr) -> str:
        # Keep the Lean tracer out of the normal emission path.
        from spire.design_db.lean.structured.symbolic import SymLeaf
        if isinstance(e, SymLeaf):
            raise RuntimeError("a symbolic leaf of a traced step reached emission")
        return super().visit_unsupported(e)


def expr_to_verilog(expr: Expr) -> str:
    """Render one expression using its current signal names, without emitting declarations."""
    return _VerilogExprVisitor().visit(expr)


def ir_to_verilog_lines(ir, collect_signals, simplify, cse, balance_mux_trees, balance_mux_min_n, selection_emission,
                        selection_cfg, inline=False) -> List[str]:
    """Emit the top first and each referenced RTL definition once."""
    if collect_signals:
        ir.collect_signals()
    if inline and ir._instances and ir._custom_verilog is None:
        ir = expand(ir, keep_custom=True)
    symbols, used = {}, set()
    for body in ir.definitions(rtl=True):
        symbol = body.name
        n = 0
        while symbol in used:
            n += 1
            symbol = f"{body.name}_{n}"
        symbols[body] = symbol
        used.add(symbol)
    lines = [VERILOG_BANNER]
    for body, symbol in symbols.items():
        with expression_scope():
            module = local_copy(body)
            module.name = symbol
            if not ir.with_reset and module.rst is not None:
                if module._custom_verilog is not None:
                    raise ValueError(f"{body.name} requires reset, emit with with_reset=True")
                module._ports = [p for p in module._ports if p is not module.rst]
                module._signals = [p for p in module._signals if p is not module.rst]
                module.rst = None
            lines.append("")
            lines.extend(_emit_module(module, symbols, collect_signals, simplify, cse, balance_mux_trees,
                                      balance_mux_min_n, selection_emission, selection_cfg))
    return lines


def _emit_module(ir, symbols, collect_signals, simplify, cse, balance_mux_trees, balance_mux_min_n,
                 selection_emission, selection_cfg):
    if ir.needs_clock() and not ir.with_clock:
        raise ValueError(f"Registers/memories present in {ir.name} but module has no clock input"
                         "; emit with with_clock=True")
    if collect_signals and ir._custom_verilog is None:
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

    lines: List[str] = []
    # Ports list
    port_names = [p.name for p in ir._ports]
    ports_csv = ", ".join(port_names)
    lines.append(f"module {ir.name} ({ports_csv});")

    # Declarations
    lines.append("// Ports")
    for p in ir._ports:
        _check_identifier(p)
        dir_ = "input" if p.kind == "input" else "output"
        sign = "signed " if p.typ.signed else ""
        rng = p.typ.range_str()
        lines.append(f"  {dir_} {sign}{rng} {p.name};")

    if ir._custom_verilog is not None:
        return [*lines, "// Custom Verilog", *ir._custom_verilog.splitlines(), "endmodule"]

    for s in ir._signals:
        _check_identifier(s)
        if s.kind == "mem":
            raise ValueError(f"Memory {s.name} requires a custom Verilog implementation")
        if s._driver is None and ir.is_global_io(s, "output"):
            raise ValueError(f"Output '{s.name}' has no driver.")
        if s.kind == "reg" and s._driver is None:
            raise ValueError(f"Register '{s.name}' has no next-state assignment.")

    wires = ir._internals_of(WIRE_LIKE_KINDS)
    regs = ir._internals_of(("reg",))
    lines.append('// Wires')
    for w in wires:
        sign = "signed " if w.typ.signed else ""
        rng = w.typ.range_str()
        lines.append(f"  wire {sign}{rng} {w.name};")
    lines.append('// Registers')
    for r in regs:
        sign = "signed " if r.typ.signed else ""
        rng = r.typ.range_str()
        lines.append(f"  reg {sign}{rng} {r.name};")

    for inst in ir._instances:
        connections = []
        if inst.target.with_clock:
            connections.append(".clk(clk)")
        if inst.target.with_reset and ir.with_reset:
            connections.append(".rst(rst)")
        connections.extend(f".{p.name}({s.name})" for p, s in inst.bindings())
        lines.append(f"  {symbols[inst.target]} {inst.name} ({', '.join(connections)});")

    render = _VerilogExprVisitor().visit
    lines.append("// Combinational assignments")
    for s in [*wires, *ir._ports_of("output")]:
        if s._driver is not None:
            rhs = render(fit_width(s._driver, s.typ))
            lines.append(f"  assign {s.name} = {rhs};")

    # Sequential logic for normal regs. Registers without reset (Register(..., reset=False)) get a clock-only
    # block, and in simulation with SPIRE_RANDOM_INIT defined a random start value.
    lines.append("// Sequential logic")
    if regs:
        if ir.clk is None:
            raise ValueError(f"module '{ir.name}' contains registers but was built with "
                             f"with_clock=False; registers need the global clock")
        reset_regs = [r for r in regs if ir.with_reset and not r._no_reset]
        plain_regs = [r for r in regs if not ir.with_reset or r._no_reset]
        if reset_regs:
            lines.append(f"  always @(posedge {ir.clk.name} or posedge {ir.rst.name}) begin")
            lines.append(f"    if ({ir.rst.name}) begin")
            for r in reset_regs:
                init = render(r._init) if r._init is not None else f"{r.typ.width}'d0"
                lines.append(f"      {r.name} <= {init};")
            lines.append("    end else begin")
            for r in reset_regs:
                lines.append(f"      {r.name} <= {render(fit_width(r._driver, r.typ))};")
            lines.append("    end")
            lines.append("  end")
        if plain_regs:
            lines.append(f"  always @(posedge {ir.clk.name}) begin")
            for r in plain_regs:
                lines.append(f"    {r.name} <= {render(fit_width(r._driver, r.typ))};")
            lines.append("  end")
        random_start = [r for r in regs if r._no_reset]
        if random_start:
            lines += ["`ifdef SPIRE_RANDOM_INIT", "  // verilator lint_off WIDTHTRUNC", "  initial begin"]
            lines += [f"    {r.name} = {{{', '.join(['$urandom'] * ((r.typ.width + 31) // 32))}}};"
                      for r in random_start]
            lines += ["  end", "  // verilator lint_on WIDTHTRUNC", "`endif"]

    lines.append("endmodule")
    return lines


def _check_identifier(s):
    if not is_legal_verilog_identifier(s.name):
        raise ValueError(f"Signal name {s.name!r} ({s.kind}) is not a legal Verilog identifier — rename it "
                         f"(reserved words and non-ASCII characters are not allowed)")
