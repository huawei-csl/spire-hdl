import abc
import inspect
from copy import copy
from dataclasses import fields, is_dataclass
from enum import Enum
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
from spire.sharing import _opportunistic, definition_scope, expression_scope, shared_cache

# Re-exported here so existing `from spire.component import IOCollector/...` keep working.
from spire.ir import (Instance, SpireIR, _PortGrouper, IOCollector, _SignalCollector, get_rand_hash)


def _key(value):
    """Snapshot supported configuration values without invoking HDL equality."""
    if value is None or type(value) in (bool, int, str, bytes) or isinstance(value, (type, Enum, HDLType)):
        return type(value), value
    if type(value) in (tuple, list):
        return type(value), tuple(map(_key, value))
    if type(value) is dict:
        return dict, tuple((_key(k), _key(v)) for k, v in value.items())
    if is_dataclass(value) and value.__dataclass_params__.frozen:
        return type(value), tuple(_key(getattr(value, f.name)) for f in fields(value))
    raise TypeError("unsupported configuration")


def _definition_key(cls, args, kwargs):
    from spire.component_verified import active_build_policy
    if not cls.shareable:
        return None
    try:
        bound = inspect.signature(cls.__init__).bind(None, *args, **kwargs)
        bound.apply_defaults()
        return cls, _key(bound.arguments), _key(active_build_policy()), _opportunistic.get()
    except (TypeError, ValueError, RecursionError):
        return None


class _ComponentMeta(abc.ABCMeta):
    def __call__(cls, *args, **kwargs):
        with definition_scope() as (definitions, root):
            key = None if root else _definition_key(cls, args, kwargs)
            if key in definitions:
                obj, target = definitions[key]
                return obj._occurrence(target)

            with expression_scope(module=True) as local, fresh_condition_scope():
                obj = super().__call__(*args, **kwargs)
                obj._finalize()
                if root and not isinstance(obj, CustomVerilogComponent):
                    return obj
                if isinstance(obj, ImportedComponent):
                    # Shells can receive their graph later through load_ir().
                    return obj
                target = obj.to_ir()
                for s in target._signals:
                    # Formal IO can be supplied by the caller. Only a reference that
                    # bypasses that interface captures an enclosing signal.
                    if s._scope is not local.scope and not target._is_port(s):
                        raise ValueError(f"{cls.__name__} captured foreign signal '{s.name}', use an input port")
                if any(p._driver is not None for p in target.data_ports("input")):
                    local.shareable = False

            child = obj._occurrence(target)
            if not root:
                if key is None or not local.shareable:
                    shared_cache().shareable = False
                else:
                    definitions[key] = obj, target
            else:
                for pin in child.io.signals():
                    pin.kind = pin._pin_direction
            return child


class Component(abc.ABC, metaclass=_ComponentMeta):
    io: CompositeRecord
    shareable = True

    def __init_subclass__(cls, *, shareable=None, **kwargs):
        super().__init_subclass__(**kwargs)
        if shareable is not None:
            cls.shareable = shareable

    def _finalize(self) -> None:
        io = self.get_ios()
        if not isinstance(io, CompositeRecord):
            raise TypeError(
                f"{type(self).__name__}.io must be an IORecord or CompositeRecord, got {type(io).__name__}"
            )

    def _occurrence(self, target: SpireIR):
        """Keep component methods and configuration, giving each call its own IO bindings."""
        # A user-defined __new__ may require arguments or have construction side effects.
        # Reuse the finished configuration without invoking it, even for the first occurrence.
        child = object.__new__(type(self))
        state = object.__getstate__(self)
        attrs, slots = state if isinstance(state, tuple) else (state, {})
        child.__dict__.update(attrs or {})
        for name, value in slots.items():
            object.__setattr__(child, name, value)
        child.io = self.get_ios().get_wire_clone()
        inst = Instance("", target, [], [])
        pins = {}
        for formal, pin in zip(self.get_ios().signals(), child.io.signals(), strict=True):
            pins[id(formal)] = pin
            pin._pin_direction = formal.kind
            if formal.kind == "input" and formal._driver is not None:
                # Legacy constructors may connect an input during __init__.
                pin._driver, formal._driver = formal._driver, None
            if formal.kind == "output":
                pin._source_instance = inst
        for name, value in vars(child).items():
            if id(value) in pins:  # aliases such as self.result = self.io.result
                setattr(child, name, pins[id(value)])
        inst.inputs = [pins[id(p)] for p in target.data_ports("input")]
        inst.outputs = [pins[id(p)] for p in target.data_ports("output")]
        child._instance = inst
        return child

    @property
    def name(self) -> str:
        return self.__class__.__name__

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

    def to_verilog(self, name: Optional[str] = None, *, with_clock: Optional[bool] = None,
                   with_reset: Optional[bool] = None, **emit_opts) -> str:
        """Lower to Spire IR and emit Verilog. Users never touch the IR directly."""
        return self.to_ir(name, with_clock=with_clock, with_reset=with_reset).to_verilog(**emit_opts)

    def to_verilog_file(self, filepath: str, name: Optional[str] = None, *, with_clock: Optional[bool] = None,
                        with_reset: Optional[bool] = None, **emit_opts) -> None:
        self.to_ir(name, with_clock=with_clock, with_reset=with_reset).to_verilog_file(filepath, **emit_opts)

    def to_aag(self, name: Optional[str] = None, *, with_clock: Optional[bool] = None,
               with_reset: Optional[bool] = None) -> List[str]:
        """Lower to Spire IR and export AIGER (AAG) lines."""
        from spire.aiger import AigerExporter
        return AigerExporter(self.to_ir(name, with_clock=with_clock, with_reset=with_reset)).get_aag()

    def analyze(self, name: Optional[str] = None, *, with_clock: Optional[bool] = None,
                with_reset: Optional[bool] = None, **opts) -> GraphReport:
        """Lower to Spire IR and run combinational-cone analysis."""
        return self.to_ir(name, with_clock=with_clock, with_reset=with_reset).analyze(**opts)

    def to_ir(self, name: Optional[str] = None, with_clock: Optional[bool] = None,
              with_reset: Optional[bool] = None) -> SpireIR:
        """Lower to Spire IR. Infer framework ports unless overridden. Custom RTL keeps required pins."""
        if hasattr(self, "_instance"):
            ir = copy(self._instance.target)
            ir.name = name or ir.name
            ir._probes = [(None, pin, formal) for formal, pin in self._instance.bindings()]
            if ir._custom_verilog is not None:
                if ir.with_clock and with_clock is False:
                    raise ValueError(f"{ir.name} requires a clock, emit with with_clock=True")
                if ir.with_reset and with_reset is False:
                    raise ValueError(f"{ir.name} requires reset, emit with with_reset=True")
                with_clock = ir.with_clock or with_clock
                with_reset = ir.with_reset or bool(with_reset)
            ir._ports = [p for p in ir._ports if p is not ir.clk and p is not ir.rst]
            ir._signals = [s for s in ir._signals if s is not ir.clk and s is not ir.rst]
            ir.clk = ir.rst = None
            ir._attach_clock_reset(with_clock, with_reset)
            return ir
        # Deterministic default name: the component's class name. Clock/reset are attached after signal
        # collection, once the auto mode can see the registers.
        ir = SpireIR(name or self.name, with_clock=False, with_reset=False)

        for sig in self.get_ios().signals():
            # Clock and reset are framework-provided, never IO leaves: added automatically for registered designs,
            # or requested via with_clock/with_reset.
            if sig.name in ("clk", "rst"):
                raise ValueError(f"IO leaf '{sig.name}': clock/reset are not declared in a component's IO — "
                                 f"they are added automatically when the design has registers (or pass "
                                 f"with_clock=True / with_reset=True to to_ir()/to_verilog())")

            if sig.kind == "input":
                ir.add_input(sig)
            elif sig.kind == "output":
                ir.add_output(sig)
            else:
                raise ValueError(f"Signal {sig.name} has unsupported kind '{sig.kind}'")
        ir.collect_signals()
        if isinstance(self, CustomVerilogComponent):
            with_clock = self.requires_clock or with_clock
            with_reset = self.requires_reset or bool(with_reset)
            ir._custom_verilog = self.custom_verilog()
            missing = [p.name for p in ir._ports_of("output") if p._driver is None]
            if missing and not ir.is_blackbox:
                raise ValueError(f"Partial custom model {ir.name}: missing outputs {missing}")
        ir._attach_clock_reset(with_clock, with_reset)   # None resolves against the collected design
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
                    f"clock/reset; rename it in the source (a with_reset export folds its reset into an input)")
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
        occurrence = self._occurrence(ir)
        self.io, self._instance = occurrence.io, occurrence._instance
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

        Sequential designs work too: registers arrive as 1-bit AIGER latches on the global clock and start at 0.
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

        shell = ImportedComponent(CompositeRecord(**values))
        return shell._occurrence(ir)

    def get_spec(self) -> Dict[str, HDLType]:
        return {s.name: s.typ for s in self.get_ios().signals()}


class ImportedComponent(Component):
    """A Component whose logic arrives via import (``from_ir`` / ``from_aag_lines`` /
    ``from_verilog``) rather than ``elaborate()``. Satisfies the (now abstract) ``elaborate()``
    with a no-op — its logic is reinjected by ``load_ir`` at import time, not built here."""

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
