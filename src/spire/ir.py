"""Spire internal IR.

`Netlist` is the flat, lowered netlist that every backend consumes —
the post-elaboration port+signal list. It is one layer below `Component` (the user-facing
authoring abstraction in component): the dependency is strictly one-way,
`component -> ir -> spire`. Power users may import `Netlist` from here; the docs do not
lead with it. `IOCollector` remains available as a deprecated alias.
"""
from __future__ import annotations

import contextvars
import hashlib
import random
import time
from typing import Any, Dict, List, Optional

from spire import VERILOG_BANNER
from spire.expr import (Bool, Expr, ExprLike, HDLType, Signal, UInt, WIRE_LIKE_KINDS, cat,
                               fit_width, get_shared_wires)
from spire.memory import _MemoryArray
from spire.reset import DEFAULT_RESET, Reset, ResetLike, split_reset

# The Netlist whose Verilog is being emitted, while its custom-Verilog blocks are collected: how a primitive's
# hand-written always block learns the module's clock and reset style (see `emitting_netlist`).
_EMITTING: "contextvars.ContextVar[Optional[Netlist]]" = contextvars.ContextVar("spire_emitting_netlist",
                                                                                 default=None)


def emitting_netlist() -> "Optional[Netlist]":
    """The Netlist currently emitting Verilog, or None outside emission. A ``custom_verilog()`` that writes its
    own clocked block reads its clock name, sensitivity list and reset condition from here, so the block follows
    the module's :class:`~spire.reset.Reset` instead of assuming ``posedge rst``."""
    return _EMITTING.get()


def clocking_of(netlist: "Optional[Netlist]") -> "tuple[str, str, str]":
    """``(clock name, sensitivity list, reset condition)`` for a clocked, reset block in ``netlist``; the
    default style (``posedge clk or posedge rst`` / ``rst``) when there is no netlist or it has no reset."""
    clk = netlist.clk.name if netlist is not None and netlist.clk is not None else "clk"
    style = netlist.reset_style if netlist is not None and netlist.rst is not None else DEFAULT_RESET
    return clk, style.sensitivity(clk), style.condition()
from spire.analyzer import _Analyzer, GraphReport
from spire.signal_name_inference import is_legal_verilog_identifier
from spire.visitor import ExprVisitor, expr_children


class Netlist:
    def __init__(self, name: str, with_clock: bool = True, with_reset: ResetLike = True):
        if not is_legal_verilog_identifier(name):
            raise ValueError(f"Module name {name!r} is not a legal Verilog identifier")
        self.name = name
        self.with_clock = with_clock
        self.with_reset = bool(split_reset(with_reset)[0])
        # How the reset port is named and what it does (spire.reset). A `with_reset=Reset(...)` sets it.
        self.reset_style: Reset = DEFAULT_RESET
        self._signals: List[Signal] = []
        self._ports: List[Signal] = []
        self.clk: Optional[Signal] = None
        self.rst: Optional[Signal] = None
        self._attach_clock_reset(with_clock, with_reset)   # default clock/reset inputs
        self.component : Optional["Component"] = None

    def _attach_clock_reset(self, with_clock: Optional[bool], with_reset: ResetLike) -> None:
        """Create the framework clock and reset inputs ahead of the data ports. ``None`` follows the collected
        design: clock iff registers/clocked memories (or a reset was asked for), reset iff registers and a clock.
        A :class:`Reset` for ``with_reset`` asks for a reset of that style (its port is named by the style)."""
        with_reset, style = split_reset(with_reset)
        if style is not None:
            if self.rst is not None and style != self.reset_style:
                raise ValueError(f"module {self.name!r} already has a {self.reset_style} reset; "
                                 f"cannot re-attach it as {style}")
            self.reset_style = style
        if with_clock is None:
            with_clock = bool(with_reset) or self.needs_clock()
        if with_reset is None:
            with_reset = with_clock and self.needs_clock()

        def framework_input(name: str, pos: int) -> Signal:
            self._check_port_name(name)
            s = Signal(typ=Bool(), kind="input", name=name)
            self._signals.insert(pos, s)
            self._ports.insert(pos, s)
            return s

        if with_clock and self.clk is None:
            self.clk = framework_input("clk", 0)
        if with_reset and self.rst is None:
            self.rst = framework_input(self.reset_style.port_name, 1 if self.clk is not None else 0)
        self.with_clock = self.clk is not None
        self.with_reset = self.rst is not None

    def _clocked_internals(self) -> List[Signal]:
        """Internals needing the global clock: every register, plus memories with a write port or reset arm
        (async ROMs are clockless). Single definition shared by the emitter guard and the auto clock/reset."""
        return [*self._internals_of(("reg",)), *[m for m in self._internals_of(("mem",)) if m.needs_clock()]]

    def needs_clock(self) -> bool:
        """True iff the collected design holds registers or clocked memories (call after ``collect_signals``)."""
        return bool(self._clocked_internals())

    # Signal constructors
    def _check_port_name(self, name: str) -> None:
        if any(p.name == name for p in self._ports):
            raise ValueError(f"Duplicate port name {name!r}")

    def input(self, typ: HDLType, name: str) -> Signal:
        self._check_port_name(name)
        s = Signal(typ=typ, kind="input", name=name)
        self._signals.append(s)
        self._ports.append(s)
        return s

    def add_input(self, signal: Signal) -> None:
        if signal.kind != "input":
            signal.kind = "input"
        if id(signal) in [id(s) for s in self._signals]:
            raise ValueError("Signal already exists in module.")
        self._check_port_name(signal.name)
        self._signals.append(signal)
        self._ports.append(signal)

    def output(self, typ: HDLType, name: str) -> Signal:
        self._check_port_name(name)
        s = Signal(typ=typ, kind="output", name=name)
        self._signals.append(s)
        self._ports.append(s)
        return s

    def add_output(self, signal: Signal) -> None:
        if signal.kind != "output":
            signal.kind = "output"
        if id(signal) in [id(s) for s in self._signals]:
            raise ValueError("Signal already exists in module.")
        self._check_port_name(signal.name)
        self._signals.append(signal)
        self._ports.append(signal)

    def wire(self, typ: HDLType, name: str) -> Signal:
        s = Signal(typ=typ, kind="wire", name=name)
        self._signals.append(s)
        return s

    def reg(self, typ: HDLType, name: str, init: Optional[ExprLike] = None, *,
            reset: bool = True, keep: bool = False) -> Signal:
        from spire.expr import Register
        s = Register(typ, init=init, name=name, reset=reset, keep=keep)
        self._signals.append(s)
        return s

    # Introspection helpers
    def _ports_of(self, kind: str) -> List[Signal]:
        return [s for s in self._ports if s.kind == kind]

    def _is_port(self, s: "Signal") -> bool:
        # Use identity, not equality, so we don't trigger Expr.__eq__.
        return any(s is p for p in self._ports)

    def is_global_io(self, s: "Signal", kind: str | None = None) -> bool:
        """Return whether ``s`` is one of this netlist's top-level IO ports.

        ``kind`` may be ``"input"`` or ``"output"`` to additionally require a
        direction. Sub-component IO leaves keep their original kind, but are not
        global IO unless they are members of ``_ports``.
        """
        if kind is not None and s.kind != kind:
            return False
        return self._is_port(s)

    def _internals_of(self, kinds) -> List[Signal]:
        # Reached signals of the given `kinds` (e.g. ("reg",), WIRE_LIKE_KINDS) that are not the TOP's
        # own ports. Sub-component IO leaves keep their declared input/output kind, but emit as internal wires.
        return [s for s in self._signals if s.kind in kinds and not self.is_global_io(s)]

    def get_spec(self) -> Dict[str, HDLType]:
        spec = {}
        for p in self._ports:
            spec[p.name] = p.typ
        return spec

    def collect_signals(self) -> None:
        """Rebuild ``_signals`` to hold every Signal reachable from any port or user-added internal (anything
        currently in ``_signals`` that wasn't produced by the CSE share-cache). Orphan auto-shared wires drop out
        on each call — that's how simplify/CSE rewrites prune dead `assign` lines.
        """
        port_ids = {id(p) for p in self._ports}
        user_internals = [s for s in self._signals
                          if id(s) not in port_ids
                          and not getattr(s, "_auto_generated", False)]
        seeds = self._ports_of("output") + user_internals
        self._signals = list(self._ports)
        _SignalCollector(self).run(seeds)

    # Verilog generation
    def to_verilog_lines(self, collect_signals=True, simplify=False, cse=True,
                          balance_mux_trees=False, balance_mux_min_n=16,
                          selection_emission=False, selection_cfg=None) -> list[str]:
        """Emit the module as Verilog source lines.

        Caveat: ``simplify=True`` is experimental — its rewrites are not yet verified to preserve node signedness,
        and it mutates drivers in place (the module can differ from what was simulated before the call). Leave it
        off for signed designs and for any emission whose equivalence matters.
        """
        if collect_signals:
            self.collect_signals()
            # Post-construction peephole simplification (opt_expr / opt_muxtree analogue): constant folding, boolean
            # identities, trivial-mux collapse, and mux-tree guard substitution. Runs before CSE so that any newly-
            # exposed shared sub-expressions (e.g. mux(c, x, x) → x exposes x as a sharing target) get collapsed
            # afterward. Re-collect signals so auto-shared wires orphaned by guard substitution drop out of _signals
            # (and don't emit as dead `assign sig_N = …` lines).
            if simplify:
                from spire.simplify import apply_simplify
                if apply_simplify(self):
                    self.collect_signals()
            # Optional mux-tree balance pass: detect linear cascades of the form
            #   mux(sel == Const(0), v_0, mux(sel == Const(1), v_1, ... mux(sel == Const(N-1), v_{N-1}, default)))
            # with full power-of-2 coverage and N >= balance_mux_min_n, and rewrite as a balanced binary mux tree
            # using BITS of sel. Yosys+abc often fails to tree-balance the linear cascade back, leaving a deep AOI/OAI
            # chain on the critical path (see `benchmarks/dr_rtl_spire/router/_debug/DEBUGGING.md` for the analysis).
            if balance_mux_trees:
                from spire.simplify import apply_mux_tree_balance
                if apply_mux_tree_balance(self, min_n=balance_mux_min_n):
                    self.collect_signals()
            # Selection-emission auto-detection (opt-in): rewrite mux cascades
            # above the config thresholds into their best legal log-depth form.
            # Scope-level requests (`with selection_topology(...)` / decorator) are
            # eager at construction and independent of this pass. See
            # spire/selection_emission.py for modes and requirements.
            if selection_emission or selection_cfg is not None:
                from spire.selection_emission import (
                    SelectionEmissionConfig, apply_selection_emission)
                _sel_cfg = selection_cfg or SelectionEmissionConfig(
                    enabled=bool(selection_emission))
                if apply_selection_emission(self, _sel_cfg):
                    self.collect_signals()
            # Post-construction structural CSE (Common Subexpression Elimination): collapse any
            # duplicate subtrees. Then re-collect so the freshly-created shared wires land in self._signals for emission.
            if cse:
                from spire.cse import apply_structural_cse
                if apply_structural_cse(self):
                    self.collect_signals()
            # Width isolation (always on, last — the passes above want the original nesting): wire every remaining
            # inline compound operand so IEEE context re-sizing cannot diverge from node-width semantics.
            from spire.width_isolation import apply_width_isolation
            if apply_width_isolation(self):
                self.collect_signals()

        # Basic checks. Signals tagged `_no_emit_drive` (custom-Verilog replacement) are exempt — the custom block
        # provides their value. Memory stores (`_MemoryArray`) are sim-only and always no-emit, so they and their
        # rdata registers fall through these checks without special-casing.
        for s in self._signals:
            if not is_legal_verilog_identifier(s.name):
                raise ValueError(f"Signal name {s.name!r} ({s.kind}) is not a legal Verilog identifier — rename it "
                                 f"(reserved words and non-ASCII characters are not allowed)")
            if s._driver is not None or s._no_emit_drive:
                continue
            if self.is_global_io(s, "output"):
                raise ValueError(f"Output '{s.name}' has no driver.")
            if s.kind == "reg":
                raise ValueError(f"Register '{s.name}' has no next-state assignment.")

        # Collect custom-Verilog blocks from any Component that owns part of this module's design graph (top-level
        # Component via `module.component`, plus embedded Components reached through `_owning_component` back-edges
        # on IO wires). Called here so port-wire names are already uniquified.
        custom_blocks: list[str] = []
        seen_owners: set = set()
        def _maybe_collect(comp):
            if comp is None or id(comp) in seen_owners:
                return
            if hasattr(comp, "custom_verilog"):
                seen_owners.add(id(comp))
                custom_blocks.append(comp.custom_verilog())
        token = _EMITTING.set(self)     # a custom block reads this module's clock and reset style
        try:
            _maybe_collect(self.component)
            for s in self._signals:
                _maybe_collect(getattr(s, "_owning_component", None))
        finally:
            _EMITTING.reset(token)

        lines: List[str] = [VERILOG_BANNER, ""]
        # Ports list
        port_names = [p.name for p in self._ports]
        ports_csv = ", ".join(port_names)
        lines.append(f"module {self.name} ({ports_csv});")

        # Declarations
        lines.append("// Ports")
        for p in self._ports:
            dir_ = "input" if p.kind == "input" else "output"
            sign = "signed " if p.typ.signed else ""
            rng = p.typ.range_str()
            lines.append(f"  {dir_} {sign}{rng} {p.name};")

        wires = self._internals_of(WIRE_LIKE_KINDS)
        if not collect_signals:
            wires += [s for s in get_shared_wires() if not any(s is w for w in wires)]

        regs_all = self._internals_of(("reg",))
        regs = regs_all

        # Anything sequential needs a clock — also `_no_emit_drive` registers (their always block
        # lives in a primitive's custom Verilog). Async ROMs are clockless (needs_clock is False).
        clocked = self._clocked_internals()
        if clocked and not self.with_clock:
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
        for s in [*wires, *self._ports_of("output")]:
            if s._no_emit_drive:
                continue
            if s._driver is not None:
                rhs = fit_width(s._driver, s.typ).to_verilog()
                lines.append(f"  assign {s.name} = {rhs};")

        # Sequential logic for normal regs.
        lines.append("// Sequential logic")
        emit_regs = [r for r in regs if not r._no_emit_drive]
        if emit_regs:
            if self.clk is None:
                raise ValueError(f"module '{self.name}' contains registers but was built with "
                                 f"with_clock=False; registers need the global clock")
            # Three kinds of block (spire.expr.Register): the registers the reset loads share one, as they always
            # have; those with reset=False share a clock-only one; each keep=True register has a `(* keep *)` block
            # of its own, since Yosys marks every flip-flop a process infers with that process's attributes.
            # A design with neither option emits exactly the one block it did before them.
            def _block(rs, with_reset, attr=""):
                sens = self.reset_style.sensitivity(self.clk.name) if with_reset else f"posedge {self.clk.name}"
                lines.append(f"  {attr}always @({sens}) begin")
                if with_reset:
                    lines.append(f"    if ({self.reset_style.condition()}) begin")
                    for r in rs:
                        init = r._init.to_verilog() if r._init is not None else f"{r.typ.width}'d0"
                        lines.append(f"      {r.name} <= {init};")
                    lines.append("    end else begin")
                    for r in rs:
                        lines.append(f"      {r.name} <= {fit_width(r._driver, r.typ).to_verilog()};")
                    lines.append("    end")
                else:
                    for r in rs:
                        lines.append(f"    {r.name} <= {fit_width(r._driver, r.typ).to_verilog()};")
                lines.append("  end")

            shared = [r for r in emit_regs if not r._keep]
            reset_regs = [r for r in shared if r._reset or not self.with_reset]
            free_regs = [r for r in shared if not r._reset and self.with_reset]
            if reset_regs:
                _block(reset_regs, self.with_reset)
            if free_regs:
                _block(free_regs, False)
            for r in emit_regs:
                if r._keep:
                    _block([r], self.with_reset and r._reset, attr="(* keep *) ")

        # Custom Verilog blocks (one per Component that provides `custom_verilog`).
        if custom_blocks:
            lines.append("// Custom Verilog")
            for block in custom_blocks:
                lines.extend(block.splitlines())

        lines.append("endmodule")
        return lines

    def to_verilog(self, simplify=False, cse=True,
                    balance_mux_trees=False, balance_mux_min_n=16,
                    selection_emission=False, selection_cfg=None) -> str:
        lines = self.to_verilog_lines(
            simplify=simplify, cse=cse,
            balance_mux_trees=balance_mux_trees,
            balance_mux_min_n=balance_mux_min_n,
            selection_emission=selection_emission,
            selection_cfg=selection_cfg,
        ) + [""]  # final newline
        return "\n".join(lines)

    def to_verilog_file(self, filepath: str, simplify=False, cse=True,
                         balance_mux_trees=False, balance_mux_min_n=16,
                         selection_emission=False, selection_cfg=None) -> None:
        verilog_str = self.to_verilog(
            simplify=simplify, cse=cse,
            balance_mux_trees=balance_mux_trees,
            balance_mux_min_n=balance_mux_min_n,
            selection_emission=selection_emission,
            selection_cfg=selection_cfg,
        )
        with open(filepath, "w") as f:
            f.write(verilog_str)

    def analyze(self: "Netlist",
                *,
                include_wiring: bool = False,
                        include_consts: bool = False,
                        include_reg_cones: bool = True) -> GraphReport:
        """
        Analyze combinational cones of this module.
          - include_wiring=False → don't count Concat/Slice/Resize in node counts (still traversed)
          - include_consts=False → don't count Const in node counts
          - include_reg_cones=True → also traverse register driver cones (depth to sequential inputs)
        Depth model:
          - Op1/Op2/Ternary each add 1 level
          - Concat/Slice/Resize add 0 (transparent wiring)
          - Signals: inputs/regs are sources (depth=0); wires/outputs inline their driver
          - Const: depth=0
        """
        return _Analyzer(include_wiring, include_consts, include_reg_cones).run(self)

    def all_exprs(self) -> List[Expr]:
        """Depth-first traversal of every expression in the module."""
        seen = set()
        exprs = []

        def add_expr(e: Expr):
            if id(e) not in seen:
                seen.add(id(e))
                exprs.append(e)

        def visit(e: Expr):

            if id(e) in seen:
                return

            add_expr(e)
            # Recurse through children
            if hasattr(e, "a"):
                visit(e.a)
            if hasattr(e, "b"):
                visit(e.b)
            if hasattr(e, "sel"):
                visit(e.sel)
            if hasattr(e, "parts"):
                for p in e.parts:
                    visit(p)
            if hasattr(e, "_driver"):
                if e._driver is not None:
                    visit(e._driver)

        for s in self._signals:
            # outputs
            if s.kind == "output":
                add_expr(s)
            if s._driver is not None:
                visit(s._driver)

        return exprs


class _SignalCollector(ExprVisitor[None]):
    """Walk a design and rebuild `Netlist._signals`.

    Side-effects only: each visited Signal is uniquified and appended to `_signals` (once). Traversal goes through
    `expr_children`, which knows about Memory port-wires and the port-wire back-edge to its parent.
    """

    def __init__(self, module: "Netlist") -> None:
        super().__init__()
        self.m = module
        self.port_ids = {id(p) for p in module._ports}
        self.in_list = set(self.port_ids)
        self.name_to_sig: Dict[str, "Signal"] = {p.name: p for p in module._ports}
        self._auto_ix = 0  # per-netlist counter for the auto-wire naming scheme
        # Next-free-suffix memo per base name: keeps _uniquify's collision probing O(1) amortized
        # (the 1..k rescan was O(k^2) per base and dominated emission on large structural designs).
        self._suffix_next: Dict[str, int] = {}

    def run(self, seeds: List["Signal"]) -> None:
        for s in seeds:
            self.visit(s)

    def visit_signal(self, s: Signal) -> None:
        sid = id(s)
        if sid not in self.port_ids:
            if getattr(s, "_auto_generated", False) and getattr(s, "_anonymous_name", False):
                # Canonical per-netlist numbering in traversal order: emission output is a pure function of
                # the graph, independent of how many builds preceded it in this process. Suggested names keep
                # their base; _uniquify suffixes any collision per netlist as usual.
                s.name = f"sig_{self._auto_ix}"
                self._auto_ix += 1
            self._uniquify(s)
            if sid not in self.in_list:
                self.m._signals.append(s)
                self.in_list.add(sid)
        # Walk children explicitly. Unlike `expr_children` (which treats regs as comb-depth-zero leaves for
        # analyzer purposes), the collector must traverse reg drivers too — otherwise externally-created
        # Registers/Wires chained to module outputs would be missed.
        if isinstance(s, _MemoryArray):
            for p in s._iter_ports():
                self.visit(p)
        else:
            parent = getattr(s, "_memory_parent", None)
            if parent is not None:
                self.visit(parent)
            if s._driver is not None and not (sid in self.port_ids and s.kind == "input"):
                # Never cross this module's own input ports: their drivers belong to an enclosing design.
                self.visit(s._driver)
        # Blackbox support: visiting any IO wire of a blackbox triggers seeding from the peer IO wires too.
        # Without this, the parent's input-side wiring wouldn't be reached (blackbox outputs have no driver chain
        # back to inputs).
        owner = getattr(s, "_owning_component", None)
        if owner is not None and getattr(owner, "_is_blackbox", False):
            for peer in owner.get_ios().to_list():
                if peer is not s:
                    self.visit(peer)

    # Default-recurse for non-Signal nodes via expr_children.
    def _walk(self, e: Expr) -> None:
        for ch in expr_children(e):
            self.visit(ch)

    visit_const = staticmethod(lambda e: None)
    visit_array_index = staticmethod(lambda e: None)
    visit_op1     = _walk
    visit_op2     = _walk
    visit_ternary = _walk
    visit_concat  = _walk
    visit_slice   = _walk
    visit_resize  = _walk

    def _uniquify(self, sig: Signal) -> None:
        # Memory port wires: name is `{mem.name}__suffix` derived from the current parent name. If the parent is
        # renamed later, ``_propagate_mem_rename`` (below) updates port wire names too — so we don't need to force
        # the parent to be visited first here (that would recurse infinitely because the parent's children include
        # this very port).
        parent = getattr(sig, "_memory_parent", None)
        if parent is not None:
            sig.name = f"{parent.name}__{sig._port_suffix}"
        base = sig.name
        existing = self.name_to_sig.get(base)
        if existing is sig:
            return
        if existing is None:
            self.name_to_sig[base] = sig
            return
        # Collision: suffix until free (next-index memo keeps this O(1) amortized).
        idx = self._suffix_next.get(base, 1)
        while True:
            candidate = f"{base}_{idx}"
            if candidate not in self.name_to_sig:
                self._suffix_next[base] = idx + 1
                sig.name = candidate
                self.name_to_sig[candidate] = sig
                # If we just renamed a Memory, propagate to its port wires that have already been uniquified
                # (we'll see new ports later via traversal, but already-cached ones won't be revisited).
                if isinstance(sig, _MemoryArray):
                    for port in sig._iter_ports():
                        old = port.name
                        new = f"{sig.name}__{port._port_suffix}"
                        port.name = new
                        if old in self.name_to_sig and self.name_to_sig[old] is port:
                            del self.name_to_sig[old]
                        self.name_to_sig[new] = port
                return
            idx += 1


def get_rand_hash() -> str:
    random_string = str(random.random()) + str(time.time())
    hash_object = hashlib.sha256(random_string.encode())
    name = str(hash_object.hexdigest())
    return name


class _PortGrouper:
    """
    Group scattered 1-bit ports like a[0], a[1], ..., a[N-1] into a wide UInt port 'a' of width N.
    Mutates the module in-place:
      - The old bit-ports are converted to internal 'wire's.
      - New aggregated ports are created and connected.
    API:
        IOCollector().group(m, {"a": UInt(16), "b": UInt(16), "y": UInt(16)})
    """

    def group(self, m: Netlist, spec: Dict[str, Any]) -> Dict[str, Any]:
        """
        spec: { base_name -> Spire type (e.g., UInt(16)) }
        Returns a mapping { base_name -> aggregated Signal } for convenience.
        """
        out: Dict[str, Any] = {}
        for base, typ in spec.items():
            width = typ.width
            if width == 1:
                continue  # nothing to do for 1-bit ports
            # Gather all ports that look like base[i]
            bits = self._find_bit_ports(m, base, width)

            if not bits:
                raise ValueError(f"No ports found for base '{base}'")

            k = bits[0].kind
            if any(b.kind != k for b in bits):
                raise ValueError(f"Mixed directions for '{base}[i]': {[b.kind for b in bits]}")

            if k == "input":
                agg = self._create_agg_input_and_wire_bits(m, base, typ, bits)
            elif k == "output":
                agg = self._create_agg_output_from_bits(m, base, typ, bits)
            else:
                raise ValueError(f"Ports for '{base}[i]' are not inputs/outputs (found kind='{k}')")

            out[base] = agg
        return out

    # ---------------- internals ----------------

    def _find_bit_ports(self, m: Netlist, base: str, width: int):
        """Return ports [bit0, bit1, ..., bit{width-1}] by exact bracketed name."""
        # Build precise name map: "a[0]" -> Signal
        name_to_sig = {p.name: p for p in m._ports}
        bits = []
        for i in range(width):
            # Try underscore notation first (abc style: prod_0_),
            # then bracket notation (yosys/cleaned style: prod[0])
            nm = f"{base}_{i}_"
            s = name_to_sig.get(nm)
            if s is None: # try bracket notation, might be able to remove this fallback
                nm = f"{base}[{i}]"
                s = name_to_sig.get(nm)
            if s is None:
                raise ValueError(f"Missing bit-port '{base}_{i}_' or '{base}[{i}]'")
            # sanity: 1-bit?
            if s.typ.width != 1:
                raise ValueError(f"Expected 1-bit for '{nm}', got {s.typ}")
            bits.append(s)
        return bits

    def _demote_port_to_wire(self, m: Netlist, s):
        """Turn an input/output port into an internal wire (keeps drivers/uses intact)."""
        m._ports[:] = [p for p in m._ports if p is not s]
        s.kind = "wire"

    def _create_agg_input_and_wire_bits(self, m: Netlist, base: str, typ: Any, bits: List[Any]):
        """Create 'input <typ> base' and drive each former port-bit (now wire) from base[i]."""
        # Name clash?
        if any(p.name == base for p in m._ports):
            raise ValueError(f"Port '{base}' already exists.")
        agg = m.input(typ, base)
        # Demote and connect LSB..MSB
        for i, b in enumerate(bits):
            self._demote_port_to_wire(m, b)
            b <<= agg[i]  # drive internal bit-wire from wide input
        return agg

    def _create_agg_output_from_bits(self, m: Netlist, base: str, typ: Any, bits: List[Any]):
        """Create 'output <typ> base' as concat of LSB..MSB of the (now internal) bit signals."""
        if any(p.name == base for p in m._ports):
            raise ValueError(f"Port '{base}' already exists.")
        # Demote old bit-ports first (they already have drivers from the existing logic)
        for b in bits:
            self._demote_port_to_wire(m, b)

        agg = m.output(typ, base)
        # Build y = cat(LSB ... MSB)
        parts_lsb_to_msb = [bits[i] for i in range(typ.width)]
        agg <<= cat(*parts_lsb_to_msb)
        return agg


# `_to_composite` / `iter_values` live in spire.composite.record (the layer that owns
# CompositeRecord); IO is read here via `Component.get_ios()` rather than those helpers directly.


# Deprecated aliases (kept for one release; migrate to the new names).
IOCollector = _PortGrouper  # `IOCollector` was renamed to `_PortGrouper`
Netlist.module_analyze = Netlist.analyze  # `module_analyze` was renamed to `analyze`
