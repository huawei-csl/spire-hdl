"""Spire IR, the intermediate representation shared by Spire's backends.

`SpireIR` represents one module definition after elaboration. Its ports and
signals reference the expressions that drive them. A `Component` lowers to
this representation via `to_ir()`.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from graphlib import CycleError
import hashlib
import random
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple

from spire.expr import Bool, Concat, Const, Expr, ExprLike, HDLType, Op1, Op2, Resize, Signal, Slice, Ternary, UInt, cat
from spire.memory import _ArrayIndex, _MemoryArray
from spire.analyzer import _Analyzer, GraphReport
from spire.signal_name_inference import is_legal_verilog_identifier
from spire.visitor import ExprVisitor, expr_children


if TYPE_CHECKING:
    from spire.backends.lean import LeanExportOptions
    from spire.structured.generate import Family


@dataclass(eq=False)
class Instance:
    """One occurrence. Bindings are parent-local nets in formal port order per direction."""
    name: str
    target: SpireIR
    inputs: list[Signal]
    outputs: list[Signal]
    generated: tuple[Family, int] | None = None

    def bindings(self):
        for kind, pins in (("input", self.inputs), ("output", self.outputs)):
            yield from zip(self.target.data_ports(kind), pins, strict=True)

    def validate(self):
        for port, pin in self.bindings():
            if port.typ != pin.typ:
                raise ValueError(f"Type mismatch at {self.name}.{port.name}")
            if port.kind == "input":
                if pin._driver is None:
                    raise ValueError(f"Unbound input {self.name}.{port.name}")
            elif pin._source_instance is not self or pin._driver is not None:
                raise ValueError(f"Invalid driver for instance output {self.name}.{port.name}")


class SpireIR:
    """A module with typed ports, local signals and reachable child instances.

    Treat a definition as read-only once instantiated. All occurrences share its graph.
    """

    # Keep aliases for copied graphs and standalone occurrence views.
    # Each entry gives an optional hierarchical name, original handle and local signal.
    _probes: Sequence[tuple[str | None, Signal, Signal]] = ()

    def _set_name(self, name: str) -> None:
        if not is_legal_verilog_identifier(name):
            raise ValueError(f"Module name {name!r} is not a legal Verilog identifier")
        self.name = name

    def __init__(self, name: str):
        self._set_name(name)
        self._signals: List[Signal] = []
        self._ports: List[Signal] = []
        self._instances: list[Instance] = []
        self._custom_verilog: str | None = None
        self.clk: Optional[Signal] = None
        self.rst: Optional[Signal] = None

    def _clocked_internals(self) -> List[Signal]:
        return [s for s in self._signals if s.kind == "reg" or (s.kind == "mem" and s.needs_clock())]

    def _infer_ports(self, custom=None) -> None:
        """Derive the interface bottom-up. Memory reset arms use their own data inputs."""
        state = self._clocked_internals()
        reset = any(s.kind == "reg" and not s._no_reset for s in state) or any(
            i.target.rst is not None for i in self._instances)
        clock = bool(state) or any(i.target.clk is not None for i in self._instances)
        if custom is not None:
            clock |= custom.requires_clock
            reset |= custom.requires_reset

        def port(pin: Optional[Signal], name: str, required: bool, index: int) -> Optional[Signal]:
            if required == (pin is not None):
                return pin
            if not required:
                self._ports = [p for p in self._ports if p is not pin]
                self._signals = [s for s in self._signals if s is not pin]
                # An obsolete framework input must never become an internal probe.
                self._probes = [entry for entry in self._probes if entry[2] is not pin]
                return None
            self._check_port_name(name)
            pin = Signal(typ=Bool(), kind="input", name=name)
            self._ports.insert(index, pin)
            self._signals.insert(index, pin)
            return pin

        self.clk = port(self.clk, "clk", clock or reset, 0)
        self.rst = port(self.rst, "rst", reset, 1)

    def data_ports(self, kind: str | None = None) -> list[Signal]:
        return [p for p in self._ports if p is not self.clk and p is not self.rst
                and (kind is None or p.kind == kind)]

    @property
    def is_blackbox(self) -> bool:
        return self._custom_verilog is not None and not any(p._driver is not None for p in self._ports_of("output"))

    def definitions(self, *, rtl=False):
        """Root first, once per definition. Custom RTL hides any model-only children."""
        done, active = set(), set()
        def walk(ir):
            if ir in active:
                raise ValueError(f"Recursive definition {ir.name}")
            if ir in done:
                return
            active.add(ir)
            yield ir
            if not rtl or ir._custom_verilog is None:
                for inst in ir._instances:
                    yield from walk(inst.target)
            active.remove(ir)
            done.add(ir)
        yield from walk(self)

    def validate_drivers(self) -> None:
        """Check the body while output ports are still distinguishable from wires."""
        if self.is_blackbox:
            return
        for port in self._ports_of("output"):
            if port._driver is None:
                raise ValueError(f"Output '{port.name}' has no driver in {self.name}.")
        for reg in self._internals_of(("reg",)):
            if reg._driver is None:
                raise ValueError(f"Register '{reg.name}' has no next-state assignment in {self.name}.")

    def flatten(self, *, blackboxes="reject") -> SpireIR:
        """Expand native logic and custom models into independent local graphs."""
        from spire.hierarchy import expand
        self.collect_signals()
        return expand(self, blackboxes=blackboxes, probes=True)

    def _view(self, *, name=None, probes=()) -> SpireIR:
        """Share logic while keeping collection, port inference and probe aliases local."""
        view = copy(self)
        if name is not None:
            view._set_name(name)
        view._ports = self._ports.copy()
        view._signals = self._signals.copy()
        view._instances = self._instances.copy()
        view._probes = probes
        return view

    def for_backend(self, *, blackboxes="reject", probes=False) -> SpireIR:
        view = self._view() if self._probes and not probes else self
        view.collect_signals(probes=probes)
        if view._instances or view.is_blackbox:
            from spire.hierarchy import expand
            return expand(view, blackboxes=blackboxes, probes=probes)
        return view

    # Signal constructors
    def _check_port_name(self, name: str) -> None:
        if any(p.name == name for p in self._ports):
            raise ValueError(f"Duplicate port name {name!r}")

    def _add_port(self, signal: Signal, kind: str | None = None) -> Signal:
        kind = kind or signal.kind
        if kind not in ("input", "output"):
            raise ValueError(f"Signal {signal.name} has unsupported kind '{kind}'")
        if any(signal is s for s in self._signals):
            raise ValueError("Signal already exists in module.")
        self._check_port_name(signal.name)
        signal.kind = kind
        self._signals.append(signal)
        self._ports.append(signal)
        return signal

    def input(self, typ: HDLType, name: str) -> Signal:
        return self._add_port(Signal(typ, "input", name))

    def output(self, typ: HDLType, name: str) -> Signal:
        return self._add_port(Signal(typ, "output", name))

    def add_input(self, signal: Signal) -> None:
        self._add_port(signal, "input")

    def add_output(self, signal: Signal) -> None:
        self._add_port(signal, "output")

    def wire(self, typ: HDLType, name: str) -> Signal:
        s = Signal(typ=typ, kind="wire", name=name)
        self._signals.append(s)
        return s

    def reg(self, typ: HDLType, name: str, init: Optional[ExprLike] = None, *, reset: bool = True) -> Signal:
        s = Signal(typ=typ, kind="reg", name=name)
        s._set_reset(init, reset)
        self._signals.append(s)
        return s

    # Introspection helpers
    def _ports_of(self, kind: str) -> List[Signal]:
        return [s for s in self._ports if s.kind == kind]

    def _is_port(self, s: "Signal") -> bool:
        # Use identity, not equality, so we don't trigger Expr.__eq__.
        return any(s is p for p in self._ports)

    def is_global_io(self, s: "Signal", kind: str | None = None) -> bool:
        """Return whether ``s`` is one of this design's top-level IO ports.

        ``kind`` may be ``"input"`` or ``"output"`` to additionally require a
        direction. Instance pins belong to the local wiring.
        """
        if kind is not None and s.kind != kind:
            return False
        return self._is_port(s)

    def _internals_of(self, kinds) -> List[Signal]:
        port_ids = {id(p) for p in self._ports}
        return [s for s in self._signals if s.kind in kinds and id(s) not in port_ids]

    def get_spec(self) -> Dict[str, HDLType]:
        spec = {}
        for p in self._ports:
            spec[p.name] = p.typ
        return spec

    def collect_signals(self, *, probes=False) -> None:
        """Collect reachable hardware and infer its clock and reset. Custom bodies keep their declared interface."""
        self._collect_signals(probes=probes)
        if self._custom_verilog is None:
            self._infer_ports()

    def _collect_signals(self, *, probes=False, component=None) -> None:
        """Rebuild from output drivers while preserving the interface during lowering."""
        self._signals = list(self._ports)
        self._instances = []
        seeds = self._ports_of("output")
        if probes:
            seeds.extend(s for _, _, s in self._probes)
        collector = _SignalCollector(self)
        for s in seeds:
            collector.visit(s)
        if component is not None:
            component._check_scope(self)
        # Inline IO needs local wire names without renaming the original ports.
        if self._internals_of(("input", "output")) or any(p._driver is not None for p in self._ports_of("input")):
            from spire.hierarchy import localize_ports
            localize_ports(self)
        collector.assign_names()
        if not self._instances:
            return
        from spire.hierarchy import expand, instance_order
        names = {s.name for s in self._signals} | {"clk", "rst"}
        reserved = {i.name for i in self._instances if i.name}
        for index, inst in enumerate(self._instances):
            if not inst.name:
                inst.name = f"u{index}"
                while inst.name in names or inst.name in reserved:
                    inst.name += "_"
            if not is_legal_verilog_identifier(inst.name):
                raise ValueError(f"Invalid instance name {inst.name!r}")
            if inst.name in names:
                raise ValueError(f"Duplicate instance name {inst.name!r}")
            names.add(inst.name)
            inst.validate()
        try:
            instance_order(self)
        except CycleError:
            # Feedback between whole calls can be legal. Check the actual signal
            # cones, which stop at register outputs and independent data paths.
            expand(self, blackboxes="unknown").analyze()

    # Verilog generation
    def to_verilog_lines(self, collect_signals=True, simplify=False, cse=True,
                          balance_mux_trees=False, balance_mux_min_n=16,
                          selection_emission=False, selection_cfg=None, inline=False) -> list[str]:
        """Emit the module as Verilog source lines.

        Caveat: ``simplify=True`` is experimental — its rewrites are not yet verified to preserve node signedness,
        so the emitted result can differ from simulation. All rewrites operate on private copies. Leave it
        off for signed designs and for any emission whose equivalence matters.
        """
        from spire.backends.verilog import ir_to_verilog_lines
        return ir_to_verilog_lines(self, collect_signals, simplify, cse, balance_mux_trees, balance_mux_min_n,
                                   selection_emission, selection_cfg, inline)

    def to_verilog(self, simplify=False, cse=True,
                    balance_mux_trees=False, balance_mux_min_n=16,
                    selection_emission=False, selection_cfg=None, inline=False) -> str:
        lines = self.to_verilog_lines(
            simplify=simplify, cse=cse,
            balance_mux_trees=balance_mux_trees,
            balance_mux_min_n=balance_mux_min_n,
            selection_emission=selection_emission,
            selection_cfg=selection_cfg, inline=inline,
        ) + [""]  # final newline
        return "\n".join(lines)

    def to_verilog_file(self, filepath: str, simplify=False, cse=True,
                         balance_mux_trees=False, balance_mux_min_n=16,
                         selection_emission=False, selection_cfg=None, inline=False) -> None:
        verilog_str = self.to_verilog(
            simplify=simplify, cse=cse,
            balance_mux_trees=balance_mux_trees,
            balance_mux_min_n=balance_mux_min_n,
            selection_emission=selection_emission,
            selection_cfg=selection_cfg, inline=inline,
        )
        with open(filepath, "w") as f:
            f.write(verilog_str)

    def to_lean(self, *, options: LeanExportOptions | None = None) -> str:
        """Emit a Lean circuit module. Use spire.backends.lean.export_project for a complete project."""
        from spire.backends.lean import ir_to_lean
        return ir_to_lean(self, options=options)

    def to_mlir(self, *, inline: bool = False) -> str:
        """Emit CIRCT MLIR with shared modules, or one flat module when inline=True."""
        from spire.backends.mlir import ir_to_mlir
        return ir_to_mlir(self, inline=inline)

    def diff(self, other: "SpireIR") -> "IRDiff":
        """Structurally diff ``self`` (old) against ``other`` (new) using bottom-up IR hashes.

        Returns an :class:`IRDiff` identifying changed/added/removed registers and outputs,
        the minimal dirty combinational cone in ``other``, and the unchanged frontier signals
        feeding that cone. Useful for incremental synthesis / ECO and change-impact analysis.
        """
        self.collect_signals()
        other.collect_signals()
        h_old, h_new = _StructHasher(self), _StructHasher(other)

        def _reg_sig(r: Signal, h: _StructHasher) -> Tuple[str, str, bool]:
            drv = h.visit(r._driver) if r._driver is not None else ""
            ini = h.visit(r._init) if r._init is not None else ""
            return (drv, ini, bool(r._no_reset))

        old_regs = {r.name: r for r in self._internals_of(("reg",))}
        new_regs = {r.name: r for r in other._internals_of(("reg",))}
        added_regs = sorted(new_regs.keys() - old_regs.keys())
        removed_regs = sorted(old_regs.keys() - new_regs.keys())
        changed_regs, unchanged_regs = [], []
        for nm in sorted(old_regs.keys() & new_regs.keys()):
            if _reg_sig(old_regs[nm], h_old) != _reg_sig(new_regs[nm], h_new):
                changed_regs.append(nm)
            else:
                unchanged_regs.append(nm)

        old_outs = {o.name: o for o in self._ports_of("output")}
        new_outs = {o.name: o for o in other._ports_of("output")}
        changed_outputs, unchanged_outputs = [], []
        for nm in sorted(new_outs):
            o_new = new_outs[nm]
            o_old = old_outs.get(nm)
            if o_old is None or (h_old.visit(o_old._driver) if o_old._driver is not None else "") != (
                h_new.visit(o_new._driver) if o_new._driver is not None else ""
            ):
                changed_outputs.append(nm)
            else:
                unchanged_outputs.append(nm)

        old_wire_hashes: Set[str] = {
            h_old.visit(w) for w in self._internals_of(("wire",)) if w._driver is not None
        }
        dirty_wires: Set[str] = set()
        frontier: Set[str] = set()
        visited: Set[int] = set()

        def _walk_dirty(e: Optional[Expr]) -> None:
            if e is None or id(e) in visited:
                return
            visited.add(id(e))
            if isinstance(e, Signal):
                if (
                    other.is_global_io(e, "input")
                    or e.kind == "reg"
                    or isinstance(e, _MemoryArray)
                    or e._source_instance is not None
                ):
                    frontier.add(e.name)
                    return
                if e._driver is not None and h_new.visit(e) in old_wire_hashes:
                    frontier.add(e.name)
                    return
                if not other.is_global_io(e):
                    dirty_wires.add(e.name)
                _walk_dirty(e._driver)
                return
            for ch in expr_children(e):
                _walk_dirty(ch)

        for nm in [*changed_regs, *added_regs]:
            _walk_dirty(new_regs[nm]._driver)
        for nm in changed_outputs:
            _walk_dirty(new_outs[nm]._driver)

        return IRDiff(
            changed_regs=changed_regs,
            added_regs=added_regs,
            removed_regs=removed_regs,
            unchanged_regs=unchanged_regs,
            changed_outputs=changed_outputs,
            unchanged_outputs=unchanged_outputs,
            dirty_wires=sorted(dirty_wires),
            frontier_signals=sorted(frontier),
        )

    def analyze(self: "SpireIR",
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
          - Top-level inputs and registers start at depth zero.
          - Subcomponent ports behave like internal wires and inherit the depth of their drivers.
          - Const: depth=0
        """
        return _Analyzer(include_wiring, include_consts, include_reg_cones).run(self.for_backend(blackboxes="unknown"))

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


_SYMMETRIC_HASH_OPS = frozenset({"&", "|", "^", "==", "!=", "nand"})


@dataclass(frozen=True)
class IRDiff:
    """Structural diff between two :class:`SpireIR` modules (old vs. new)."""
    changed_regs: List[str]
    added_regs: List[str]
    removed_regs: List[str]
    unchanged_regs: List[str]
    changed_outputs: List[str]
    unchanged_outputs: List[str]
    dirty_wires: List[str]
    frontier_signals: List[str]

    @property
    def is_empty(self) -> bool:
        return not (self.changed_regs or self.added_regs or self.removed_regs or self.changed_outputs)


class _StructHasher(ExprVisitor[str]):
    """Bottom-up SHA-256 structural hash of Spire IR expressions (content-addressed, order-independent).

    Named ports, registers, memories, instance outputs, and explicit user wires hash by their stable
    identity; auto-generated intermediate wires hash transparently through their drivers so that
    hashes (and derived wire names) do not shift when unrelated expressions are added or removed.
    """

    def __init__(self, ir: "SpireIR") -> None:
        super().__init__()
        self.port_ids = {id(p) for p in ir._ports}
        self._in_progress: Set[int] = set()

    @staticmethod
    def _h(*parts: Any) -> str:
        return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]

    def visit_const(self, e: Const) -> str:
        return self._h("C", e.value, e.typ.width, int(e.typ.signed))

    def visit_signal(self, s: Signal) -> str:
        sid = id(s)
        if s._source_instance is not None:
            inst = s._source_instance
            pidx = next((i for i, o in enumerate(inst.outputs) if o is s), -1)
            return self._h("IO", inst.name or inst.target.name, pidx, s.typ.width, int(s.typ.signed))
        is_auto = getattr(s, "_auto_generated", False) or getattr(s, "_anonymous_name", False)
        if is_auto and sid not in self.port_ids and s._driver is not None and not getattr(s, "_no_emit_drive", False):
            if sid not in self._in_progress:
                self._in_progress.add(sid)
                try:
                    dh = self.visit(s._driver)
                finally:
                    self._in_progress.discard(sid)
                return self._h("W", s.typ.width, int(s.typ.signed), dh)
        base = getattr(s, "_base_name", s.name)
        return self._h("S", s.kind, base, s.typ.width, int(s.typ.signed))

    def visit_op1(self, e: Op1) -> str:
        return self._h("O1", e.op, e.typ.width, int(e.typ.signed), self.visit(e.a))

    def visit_op2(self, e: Op2) -> str:
        ha, hb = self.visit(e.a), self.visit(e.b)
        if e.op in _SYMMETRIC_HASH_OPS and ha > hb:
            ha, hb = hb, ha
        return self._h("O2", e.op, e.typ.width, int(e.typ.signed), ha, hb)

    def visit_ternary(self, e: Ternary) -> str:
        return self._h("T", e.typ.width, int(e.typ.signed), self.visit(e.sel), self.visit(e.a), self.visit(e.b))

    def visit_concat(self, e: Concat) -> str:
        return self._h("K", *(self.visit(p) for p in e.parts))

    def visit_slice(self, e: Slice) -> str:
        return self._h("SL", e.start, e.msb, self.visit(e.a))

    def visit_resize(self, e: Resize) -> str:
        return self._h("R", e.to_width, int(e.typ.signed), self.visit(e.a))

    def visit_array_index(self, e: _ArrayIndex) -> str:
        return self._h("AI", e.mem.name, self.visit(e.addr_wire), e.typ.width, int(e.typ.signed))


class _SignalCollector(ExprVisitor[None]):
    """Walk a design and rebuild `SpireIR._signals`.

    Side-effects only: each visited Signal is uniquified and appended to `_signals` (once). Traversal goes through
    `expr_children`, which knows about Memory port-wires and the port-wire back-edge to its parent.
    """

    def __init__(self, ir: "SpireIR") -> None:
        super().__init__()
        self.m = ir
        self.port_ids = {id(p) for p in ir._ports}
        self._seen_instances: set[Instance] = set()
        self.name_to_sig: Dict[str, "Signal"] = {p.name: p for p in ir._ports}
        self._hasher = _StructHasher(ir)
        # Next-free-suffix memo per base name: keeps _uniquify's collision probing O(1) amortized
        # (the 1..k rescan was O(k^2) per base and dominated emission on large structural designs).
        self._suffix_next: Dict[str, int] = {}

    def assign_names(self) -> None:
        for s in self.m._signals[len(self.m._ports):]:
            if getattr(s, "_anonymous_name", False):
                # Content-addressed naming: diff-stable across unrelated edits and independent of
                # traversal order or prior builds in this process.
                s.name = f"sig_{self._hasher.visit(s)[:8]}"
            elif getattr(s, "_auto_generated", False):
                if not hasattr(s, "_base_name"):
                    s._base_name = s.name
                s.name = s._base_name
            self._uniquify(s)

    def visit_signal(self, s: Signal) -> None:
        sid = id(s)
        inst = s._source_instance
        peers = ()
        if inst is not None and inst not in self._seen_instances:
            self._seen_instances.add(inst)
            self.m._instances.append(inst)
            peers = (*inst.inputs, *inst.outputs)
        if sid not in self.port_ids:
            self.m._signals.append(s)
        # Collection also follows register drivers and inline inputs before localization.
        if s.kind == "reg" or (s.kind == "input" and sid not in self.port_ids):
            if s._driver is not None:
                self.visit(s._driver)
        else:
            self._walk(s)
        for peer in peers:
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
        if existing is None and base not in ("clk", "rst"):
            self.name_to_sig[base] = sig
            return
        # For colliding auto-generated wires (e.g. inferred `cond`/`t`), prefer a content-addressed
        # suffix so inserting an unrelated branch does not renumber every downstream wire.
        if getattr(sig, "_auto_generated", False) and not getattr(sig, "_anonymous_name", False):
            candidate = f"{base}_{self._hasher.visit(sig)[:6]}"
            if candidate not in self.name_to_sig:
                sig.name = candidate
                self.name_to_sig[candidate] = sig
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
    Mutates the IR in-place:
      - The old bit-ports are converted to internal 'wire's.
      - New aggregated ports are created and connected.
    API:
        IOCollector().group(m, {"a": UInt(16), "b": UInt(16), "y": UInt(16)})
    """

    def group(self, m: SpireIR, spec: Dict[str, Any]) -> Dict[str, Any]:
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

    def _find_bit_ports(self, m: SpireIR, base: str, width: int):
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

    def _demote_port_to_wire(self, m: SpireIR, s):
        """Turn an input/output port into an internal wire (keeps drivers/uses intact)."""
        m._ports[:] = [p for p in m._ports if p is not s]
        s.kind = "wire"

    def _create_agg_input_and_wire_bits(self, m: SpireIR, base: str, typ: Any, bits: List[Any]):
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

    def _create_agg_output_from_bits(self, m: SpireIR, base: str, typ: Any, bits: List[Any]):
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


IOCollector = _PortGrouper  # `IOCollector` was renamed to `_PortGrouper`
