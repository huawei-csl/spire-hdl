import abc
from copy import copy
from dataclasses import dataclass
import warnings
from typing import Dict, List, Optional

try:  # Python 3.10 compatibility
    from typing import Self  # type: ignore
except ImportError:
    from typing_extensions import Self  # type: ignore

from spire.aig.aig_yosys import verilog_to_aag_lines_via_yosys
from spire.analyzer import GraphReport
from spire.composite.record import CompositeRecord
from spire.control_structures import fresh_condition_scope
from spire.expr import HDLType, Signal, UInt
from spire.sharing import expression_scope, shared_cache

# Re-exported here so existing `from spire.component import IOCollector/...` keep working.
from spire.ir import (Instance, SpireIR, _PortGrouper, IOCollector, _SignalCollector, get_rand_hash)


@dataclass(frozen=True, eq=False)
class Definition:
    """One elaborated module. Calling it allocates only the pins of a new occurrence."""

    ir: SpireIR
    _interface: CompositeRecord

    def __call__(self) -> "ImportedComponent":
        child = ImportedComponent(self._interface.get_wire_clone())
        self._bind(child)
        return child

    def _bind(self, child: "Component") -> None:
        # The IO tree preserves composite types and directions. IR bindings follow
        # formal port order, which can differ from field order for imported designs.
        pins = {pin.name: pin for pin in child.io.signals()}
        inst = Instance(
            "", self.ir,
            [pins[p.name] for p in self.ir.data_ports("input")],
            [pins[p.name] for p in self.ir.data_ports("output")],
        )
        for formal, pin in inst.bindings():
            pin._pin_direction = formal.kind
            if formal.kind == "output":
                pin._source_instance = inst
        child.definition = self
        child._instance = inst


class _ComponentMeta(abc.ABCMeta):
    def _construct(cls, *args, **kwargs):
        # An enclosing conditional gates wiring, never the child's elaboration.
        with fresh_condition_scope():
            obj = super().__call__(*args, **kwargs)
            obj._finalize()
            return obj

    def __call__(cls, *args, **kwargs):
        custom = issubclass(cls, CustomVerilogComponent)
        with expression_scope(module=custom):
            obj = cls._construct(*args, **kwargs)
            if not custom:
                return obj

            # Hand-written RTL always needs a boundary. Snapshot the model and
            # keep the original IO as pins so aliases and constructor wiring survive.
            from spire.hierarchy import localize_ports
            ir = obj.to_ir()
            if not ir._probes:
                localize_ports(ir)
        for pin in obj.get_ios().signals():
            pin._scope = shared_cache().scope
            if pin.kind == "output":
                pin._driver = None
        Definition(ir, obj.get_ios())._bind(obj)
        return obj


class Component(abc.ABC, metaclass=_ComponentMeta):
    io: CompositeRecord

    @classmethod
    def define(cls, *args, **kwargs) -> Definition:
        """Elaborate once in the active build context. Each call creates a distinct definition."""
        with expression_scope(module=True):
            body = cls._construct(*args, **kwargs)
            interface = body.get_ios()
            for port in interface.signals():
                if port.kind == "input" and port._driver is not None:
                    raise ValueError(f"Bind {body.name}.{port.name} on the instance, not the definition")
            ir = body.to_ir()
            ir.validate_drivers()
            # A definition with inline children already owns a localized graph.
            # Keep the IO layout without retaining the original graph a second time.
            if ir._probes:
                interface = interface.get_wire_clone()
                ir._probes = ()
            return Definition(ir, interface)

    def _finalize(self) -> None:
        self._scope = shared_cache().scope
        io = self.get_ios()
        if not isinstance(io, CompositeRecord):
            raise TypeError(
                f"{type(self).__name__}.io must be an IORecord or CompositeRecord, got {type(io).__name__}"
            )

    @property
    def name(self) -> str:
        return self._instance.target.name if hasattr(self, "_instance") else self.__class__.__name__

    @abc.abstractmethod
    def elaborate(self) -> None:
        """Define the component's internal logic (drive outputs, instantiate sub-components).

        Abstract: every concrete Component must implement it. Components whose logic arrives via
        import rather than elaboration subclass :class:`ImportedComponent` (a no-op ``elaborate``).
        """
        ...

    def build(self) -> None:
        """Construct the component's graph — here simply ``elaborate()``. Constructors may call either; ``build()``
        is the hook :class:`VerifiedComponent` overrides to choose between ``elaborate()`` and ``model()``."""
        self.elaborate()

    def get_ios(self) -> CompositeRecord:
        """Return the component's declared port record."""
        return self.io

    # convenience helpers -------------------------------------------------------

    def to_verilog(self, name: Optional[str] = None, **emit_opts) -> str:
        """Lower to Spire IR and emit Verilog."""
        return self.to_ir(name).to_verilog(**emit_opts)

    def to_verilog_file(self, filepath: str, name: Optional[str] = None, **emit_opts) -> None:
        self.to_ir(name).to_verilog_file(filepath, **emit_opts)

    def to_aag(self, name: Optional[str] = None) -> List[str]:
        """Lower to Spire IR and export AIGER (AAG) lines."""
        from spire.aiger import AigerExporter
        return AigerExporter(self.to_ir(name)).get_aag()

    def analyze(self, name: Optional[str] = None, **opts) -> GraphReport:
        """Lower to Spire IR and analyze combinational cones."""
        return self.to_ir(name).analyze(**opts)

    def to_ir(self, name: Optional[str] = None) -> SpireIR:
        """Lower one definition with the framework ports required by its hardware."""
        if hasattr(self, "_instance"):
            ir = copy(self._instance.target)
            ir.name = name or ir.name
            # Direct custom RTL already has aliases for both its pins and model.
            if not isinstance(self, CustomVerilogComponent):
                ir._probes = [(None, pin, formal) for formal, pin in self._instance.bindings()]
            ir._ports = ir._ports.copy()
            ir._signals = ir._signals.copy()
            return ir
        ir = SpireIR(name or self.name)
        for sig in self.get_ios().signals():
            if sig.name in ("clk", "rst"):
                raise ValueError(f"IO leaf '{sig.name}' is reserved for framework clock and reset inputs")
            if sig.kind == "input":
                ir.add_input(sig)
            elif sig.kind == "output":
                ir.add_output(sig)
            else:
                raise ValueError(f"Signal {sig.name} has unsupported kind '{sig.kind}'")
        custom = isinstance(self, CustomVerilogComponent)
        # VerifiedComponent may request IR during build(), before _finalize().
        ir._collect_signals(scope=getattr(self, "_scope", shared_cache().scope))
        ir._infer_ports(self if custom else None)
        if custom:
            ir._custom_verilog = self.custom_verilog()
            missing = [p.name for p in ir._ports_of("output") if p._driver is None]
            if missing and not ir.is_blackbox:
                raise ValueError(f"Partial custom model {ir.name}: missing outputs {missing}")
        return ir

    def load_ir(self, ir: SpireIR, group=False) -> Self:
        """Map IR ports by name to top-level IO fields, optionally regrouping bit ports.

        Nested records and channels stay flat. Use Component.from_ir(ir) to
        create a new component whose IO fields match the flattened ports.
        """
        if group:
            IOCollector().group(ir, self.get_spec())

        # Map the IR ports onto this component's IO fields, from _ports (final grouped names
        # after group()), not _signals (which may contain renamed duplicates).
        for sig in ir._ports:
            # Component IO reserves these names (to_ir injects them); an rst data input is usually a folded reset.
            if sig.name in ("clk", "rst"):
                raise ValueError(
                    f"imported design has a data port named {sig.name!r}, reserved for the framework-injected "
                    f"clock/reset; rename it in the source (an imported reset can appear as a data input)")
            if sig.kind in ('input', 'output'):
                setattr(self.io, sig.name, sig)
            else:
                raise ValueError(f"Signal {sig.name} has unsupported kind '{sig.kind}'")
        # Re-running a real elaborate() would re-drive outputs over the imported logic; only no-op
        # ImportedComponent shells re-elaborate (harmlessly).
        if type(self).elaborate is ImportedComponent.elaborate:
            self.elaborate()
        else:
            warnings.warn("load_ir: skipping elaborate() — the imported IR already drives the IO",
                          RuntimeWarning, stacklevel=2)
        self._finalize()
        ir.collect_signals()
        definition = Definition(ir, self.io)
        self.io = self.io.get_wire_clone()
        definition._bind(self)
        return self

    def from_verilog(self, verilog_str: str, top=None, group=True) -> Self:
        """Import a design from Verilog SOURCE TEXT — the counterpart of ``to_verilog()``.
        """
        import os
        import tempfile

        fd, path = tempfile.mkstemp(suffix=".v")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(verilog_str)
            return self.from_verilog_file(path, top=top, group=group)
        finally:
            os.remove(path)

    def from_verilog_file(self, verilog_path: str, top=None, group=True) -> Self:
        """Import a design from a Verilog file — the counterpart of ``to_verilog_file()``.

        Sequential designs use the global clock. AIGER latches with unspecified startup have no reset.
        """
        aag_lines = verilog_to_aag_lines_via_yosys(verilog_path, top=top, embed_symbols=True,
                                                   no_startoffset=True)
        return self.from_aag_lines(aag_lines, group=group)

    def from_aig_file(self, aig_path: str, map_file: str|None = None, group=True) -> Self:
        from spire.aig.aig_yosys import aig_file_to_aag_lines_via_yosys

        aag_lines = aig_file_to_aag_lines_via_yosys(aig_path, map_file=map_file)
        self.from_aag_lines(aag_lines, group=group)
        return self

    def from_aag_lines(self, aag_lines: List[str], group=True) -> Self:
        from spire.aiger import AigerImporter

        ir = AigerImporter(aag_lines).get_spire_ir()
        return self.load_ir(ir, group=group)

    @classmethod
    def from_ir(cls, ir: SpireIR) -> "Component":
        """Wrap a finished IR definition with fresh component pins.

        Use this for spec-free reinsertion of an optimized AIG. Returns
        an ``ImportedComponent``. Non-identifier ports (a[0]) get sanitized field names; the Signal keeps ``.name``.
        """
        ir.collect_signals()
        port_signals = [p for p in ir._ports if p is not ir.clk and p is not ir.rst]

        def sanitize(n: str) -> str:
            s = ''.join(c if (c.isalnum() or c == '_') else '_' for c in n)
            if not s or s[0].isdigit():
                s = f"p_{s}"
            return s

        used: Dict[str, int] = {}
        values: Dict[str, Signal] = {}
        for sig in port_signals:
            base = sanitize(sig.name)
            idx = used.get(base, 0)
            used[base] = idx + 1
            field_name = base if idx == 0 else f"{base}_{idx}"
            values[field_name] = sig

        return Definition(ir, CompositeRecord(**values))()

    def get_spec(self) -> Dict[str, HDLType]:
        return {s.name: s.typ for s in self.get_ios().signals()}


class ImportedComponent(Component):
    """An IO shell for a previously elaborated or imported module definition."""

    def __init__(self, io: CompositeRecord) -> None:
        self.io = io

    def elaborate(self) -> None:
        pass


class CustomVerilogComponent(Component):
    """Base for components whose emitted implementation is supplied by ``custom_verilog()``."""

    requires_clock = False
    requires_reset = False

    @abc.abstractmethod
    def custom_verilog(self) -> str:
        ...
