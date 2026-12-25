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
from typing import Any, Dict, List, Optional, Sequence

from spire.expr import Bool, Expr, ExprLike, HDLType, Signal, UInt, cat
from spire.memory import _MemoryArray
from spire.analyzer import _Analyzer, GraphReport
from spire.signal_name_inference import is_legal_verilog_identifier
from spire.visitor import ExprVisitor, expr_children


# Only Component lowering checks construction scopes. None is a valid outer scope.
_UNCHECKED = object()


@dataclass(eq=False)
class Instance:
    """One occurrence. Bindings are parent-local nets in formal port order per direction."""
    name: str
    target: SpireIR
    inputs: list[Signal]
    outputs: list[Signal]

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

    def __init__(self, name: str):
        if not is_legal_verilog_identifier(name):
            raise ValueError(f"Module name {name!r} is not a legal Verilog identifier")
        self.name = name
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

    def data_ports(self, kind: str):
        return [p for p in self._ports if p.kind == kind and p is not self.clk and p is not self.rst]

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

    def for_backend(self, *, blackboxes="reject", probes=False) -> SpireIR:
        # Recollecting only live outputs must not remove state or framework
        # ports from a probeable graph still in use by a simulator.
        view = self
        if self._probes and not probes:
            view = copy(self)
            view._ports = self._ports.copy()
            view._probes = ()
        view.collect_signals(probes=probes)
        if view._instances or view.is_blackbox:
            from spire.hierarchy import expand
            return expand(view, blackboxes=blackboxes, probes=probes)
        return view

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

    def _collect_signals(self, *, probes=False, scope=_UNCHECKED) -> None:
        """Rebuild from output drivers while preserving the interface during lowering."""
        self._signals = list(self._ports)
        self._instances = []
        seeds = self._ports_of("output")
        if probes:
            seeds.extend(s for _, _, s in self._probes)
        _SignalCollector(self, scope).run(seeds)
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

    def to_mlir(self) -> str:
        """Emit the design as MLIR text in CIRCT's hw/comb/seq dialects (see docs/README_mlir_export.md)."""
        from spire.backends.mlir import ir_to_mlir
        return ir_to_mlir(self)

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


class _SignalCollector(ExprVisitor[None]):
    """Walk a design and rebuild `SpireIR._signals`.

    Side-effects only: each visited Signal is uniquified and appended to `_signals` (once). Traversal goes through
    `expr_children`, which knows about Memory port-wires and the port-wire back-edge to its parent.
    """

    def __init__(self, ir: "SpireIR", scope=_UNCHECKED) -> None:
        super().__init__()
        self.m = ir
        self.scope = scope
        self.port_ids = {id(p) for p in ir._ports}
        self._seen_instances: set[Instance] = set()
        self.name_to_sig: Dict[str, "Signal"] = {p.name: p for p in ir._ports}
        self._auto_ix = 0  # per-design counter for the auto-wire naming scheme
        # Next-free-suffix memo per base name: keeps _uniquify's collision probing O(1) amortized
        # (the 1..k rescan was O(k^2) per base and dominated emission on large structural designs).
        self._suffix_next: Dict[str, int] = {}

    def run(self, seeds: List["Signal"]) -> None:
        for s in seeds:
            self.visit(s)
        # Inline components still own their Python IO. Give their ports local
        # wire names without changing the original component or its aliases.
        if self.m._internals_of(("input", "output")) or any(
                p._driver is not None for p in self.m._ports_of("input")):
            from spire.hierarchy import localize_ports
            localize_ports(self.m)
        for s in self.m._signals[len(self.m._ports):]:
            if getattr(s, "_anonymous_name", False):
                s.name = f"sig_{self._auto_ix}"
                self._auto_ix += 1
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
            if self.scope is not _UNCHECKED and s._scope is not self.scope:
                raise ValueError(f"{self.m.name} captured foreign signal '{s.name}', connect through component IO")
            self.m._signals.append(s)
        # Walk children explicitly. Unlike `expr_children` (which treats regs as comb-depth-zero leaves for
        # analyzer purposes), the collector must traverse reg drivers too — otherwise externally-created
        # Registers/Wires chained to design outputs would be missed.
        if isinstance(s, _MemoryArray):
            for p in s._iter_ports():
                self.visit(p)
        else:
            parent = getattr(s, "_memory_parent", None)
            if parent is not None:
                self.visit(parent)
            if s._driver is not None and not (sid in self.port_ids and s.kind == "input"):
                # Never cross this design's own input ports: their drivers belong to an enclosing design.
                self.visit(s._driver)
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
